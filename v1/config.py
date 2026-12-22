from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 32768
    dim:int = 1024
    n_layers:int = 14
    n_heads:int = 16  
    # 244,218,624 params 
    max_len: int = 1024

@dataclass
class PretrainConfig:
    run_name: str
    batch_size: int = 32  
    block_size: int = 1024
    grad_accum: int = 16 
    total_tokens: int = 5_000_000_000  # ~2 epochs of PG-19
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_frac: float = 0.02
    weight_decay: float = 0.1
    eval_every: int = 100
    eval_batches: int = 20
    seed: int = 0

    @property
    def tokens_per_step(self):
        return self.batch_size * self.block_size * self.grad_accum

    @property
    def max_steps(self):
        return self.total_tokens // self.tokens_per_step

    @property
    def warmup_steps(self):
        return max(1, int(self.warmup_frac * self.max_steps))
