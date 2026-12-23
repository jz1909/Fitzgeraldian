from pathlib import Path

import torch
import typer
from model import GPT
from config import GPTConfig
from tokenizer import BPETokenizer

def main(prompt: str, ckpt: str = "../runs/hf_model/ckpt.pt", max_new_tokens:int = 50, temp: float = 1.0, top_k:int = 50, seed: int = 0):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(seed)

    configs = torch.load(ckpt, map_location="cpu", weights_only = False)

    model = GPT(GPTConfig(**configs["GPTConfig"]))

    model.load_state_dict(configs["model"])
    model.to(device).eval()
    del configs

    tokenizer = BPETokenizer.load(Path("../data/tokenizer/pg19_32k.json"))

    eot = tokenizer.encode_special("<|endoftext|>")
    feed_prompt = [eot]
    feed_prompt.extend(tokenizer.encode(prompt))

    with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        out = model.generate(feed_prompt, max_new_tokens, temp, top_k)

    if eot in out:
        out = out[:out.index(eot)]

    reply = tokenizer.decode(out)

    print(reply)

if __name__ == "__main__":
    typer.run(main)
