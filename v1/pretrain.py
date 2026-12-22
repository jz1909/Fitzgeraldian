from pathlib import Path
from config import PretrainConfig, GPTConfig
from corpus import Corpus
from model import GPT
import torch
import torch.nn as nn
import math
import json
import typer
import subprocess
import time
from dataclasses import asdict

RUNS = Path(__file__).parent.parent / "runs"
LOG_EVERY = 10  


def train_GPT(model, corpus, preconfig: PretrainConfig, modelconfig: GPTConfig, device="cuda", resume=False):
    optimizer = make_optimizer(model, preconfig, device)


    #Create eval set

    eval_corpus = Corpus(seed=1234)
    eval_set = [
        eval_corpus.get_batch("validation", preconfig.block_size, preconfig.batch_size, device)
        for _ in range(preconfig.eval_batches)
    ]


    run_dir = setup_run(model, modelconfig, preconfig, resume)
    first_step, elapsed = 0, 0.0
    if resume:
        first_step, elapsed = load_checkpoint(run_dir, model, optimizer, corpus)
        print(f"resumed from step {first_step - 1}, {elapsed / 3600:.2f} h already trained")
    n_params = sum(p.numel() for p in model.parameters())
    fpt = flops_per_token(modelconfig, n_params, preconfig.block_size)
    peak_flops = measure_peak_flops()
    torch.cuda.reset_peak_memory_stats()
    print(f"{n_params:,} params | {preconfig.max_steps} steps | {preconfig.tokens_per_step:,} tokens/step | "
          f"matmul peak {peak_flops / 1e12:.1f} TFLOPS")
    start = time.time() - elapsed  # so elapsed_s keeps counting across restarts
    t0 = time.time()

    for training_iter in range(first_step, preconfig.max_steps):
        lr = get_lr(training_iter, preconfig.max_steps, preconfig.lr, preconfig.min_lr, preconfig.warmup_steps)

        for group in optimizer.param_groups:
            group["lr"] = lr

        step_loss = 0.0

        for micro in range(preconfig.grad_accum):

            xb, yb = corpus.get_batch("train", preconfig.block_size, preconfig.batch_size, device)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(xb, yb)
            step_loss += loss.detach()
            (loss/preconfig.grad_accum).backward()

        step_loss = step_loss.item() / preconfig.grad_accum

        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        tokens_per_sec = preconfig.tokens_per_step / dt
        mfu = tokens_per_sec * fpt / peak_flops

        if training_iter % LOG_EVERY == 0:
            print(f"step {training_iter:5d} | loss {step_loss:.4f} | lr {lr:.2e} | norm {norm.item():.2f} | "
                  f"{dt * 1000:.0f} ms | {tokens_per_sec:,.0f} tok/s | mfu {mfu:.1%}")

        if training_iter % preconfig.eval_every == 0 or training_iter == preconfig.max_steps - 1:
            val_loss = estimate_val_loss(model, eval_set, device)

            record = {
                "step": training_iter,
                "tokens_seen": (training_iter+1) * preconfig.tokens_per_step,
                "train_loss": step_loss,
                "val_loss": val_loss,
                "lr":lr,
                "grad_norm": norm.item(),
                "tokens_per_sec": tokens_per_sec,
                "mfu": mfu,
                "elapsed_s": time.time() - start,
                "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            }
            print(f"  eval step {training_iter} | val loss {val_loss:.4f} | {record['elapsed_s'] / 60:.1f} min")

            with open(run_dir / "log.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")

            save_checkpoint(run_dir, model, optimizer, corpus, training_iter, time.time() - start, modelconfig, preconfig)
            t0 = time.time()  

    write_summary(run_dir, start, preconfig, n_params)





def get_lr(steps, total_steps, peak_lr, min_lr, warmup_steps) -> float:

    if steps < warmup_steps:
        lr = peak_lr * (steps + 1) / warmup_steps

    else:
        progress = (steps - warmup_steps) / (total_steps - warmup_steps)

        lr = min_lr + 0.5 * (peak_lr - min_lr) * (1 + math.cos(math.pi * progress))

    return lr


def make_optimizer(model, preconfig, device):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.dim() >= 2 and "embedding" not in name:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": preconfig.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=preconfig.lr, betas=(0.9, 0.95), fused=(device == "cuda"))


@torch.no_grad
def estimate_val_loss(model, eval_set, device):

    model.eval()
    total = 0.0
    for x,y in eval_set:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _logits, loss = model(x, y)
        total += loss.item()
    model.train()
    return total/len(eval_set)


#logging helpers 


def setup_run(model, modelconfig, preconfig, resume=False):
    run_dir = RUNS / preconfig.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if resume:
        return run_dir  # keep the log and config from the first start
    (run_dir / "log.jsonl").unlink(missing_ok=True)  # a rerun starts a fresh log

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    info = {
        "GPTConfig": asdict(modelconfig),
        "PretrainConfig": asdict(preconfig),
        "tokens_per_step": preconfig.tokens_per_step,
        "max_steps": preconfig.max_steps,
        "warmup_steps": preconfig.warmup_steps,
        "n_params": sum(p.numel() for p in model.parameters()),
        "git_commit": commit,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
    }
    with open(run_dir / "config.json", "w") as f:
        json.dump(info, f, indent=2)
    return run_dir


def flops_per_token(modelconfig, n_params, block_size):
    attention = 12 * modelconfig.n_layers * modelconfig.dim * block_size
    return 6 * n_params + attention


def measure_peak_flops(n=8192, reps=20):

    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        a @ b
    torch.cuda.synchronize()
    return 2 * n ** 3 * reps / (time.time() - t)


def save_checkpoint(run_dir, model, optimizer, corpus, step, elapsed, modelconfig, preconfig):
    state = {
        "model": getattr(model, "_orig_mod", model).state_dict(),  # plain key names even if compiled
        "optimizer": optimizer.state_dict(),
        "step": step,
        "elapsed_s": elapsed,
        "corpus_rng": corpus.rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
        "GPTConfig": asdict(modelconfig),
        "PretrainConfig": asdict(preconfig),
    }
    tmp = run_dir / "ckpt.pt.tmp"
    torch.save(state, tmp)
    tmp.replace(run_dir / "ckpt.pt")


def load_checkpoint(run_dir, model, optimizer, corpus):
    state = torch.load(run_dir / "ckpt.pt", map_location="cpu", weights_only=False)
    getattr(model, "_orig_mod", model).load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    corpus.rng.bit_generator.state = state["corpus_rng"]
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])

    log = run_dir / "log.jsonl"
    with open(log) as f:
        records = [json.loads(line) for line in f]
    with open(log, "w") as f:
        for r in records:
            if r["step"] <= state["step"]:
                f.write(json.dumps(r) + "\n")

    return state["step"] + 1, state["elapsed_s"]


def write_summary(run_dir, start, preconfig, n_params):
    with open(run_dir / "log.jsonl") as f:
        records = [json.loads(line) for line in f]
    last = records[-1]
    total_s = time.time() - start
    summary = {
        "run_name": preconfig.run_name,
        "n_params": n_params,
        "tokens_seen": last["tokens_seen"],
        "final_train_loss": last["train_loss"],
        "final_val_loss": last["val_loss"],
        "best_val_loss": min(r["val_loss"] for r in records),
        "total_time_min": total_s / 60,
        "avg_tokens_per_sec": last["tokens_seen"] / total_s,
        "avg_mfu": sum(r["mfu"] for r in records) / len(records),
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
    }
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def main(run_name: str = "m1_full", total_tokens: int = 5_000_000_000, proxy: bool = False, resume: bool = False):

    torch.set_float32_matmul_precision("high")
    preconfig = PretrainConfig(run_name=run_name, total_tokens=total_tokens)
    if proxy:
        modelconfig = GPTConfig(dim=512, n_layers=10, n_heads=8, max_len=preconfig.block_size)
    else:
        modelconfig = GPTConfig(max_len=preconfig.block_size)

    torch.manual_seed(preconfig.seed)
    model = GPT(modelconfig).to("cuda")
    model = torch.compile(model)
    corpus = Corpus(seed=preconfig.seed)
    train_GPT(model, corpus, preconfig, modelconfig, "cuda", resume)


if __name__ == "__main__":
    typer.run(main)
