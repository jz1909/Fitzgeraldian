import numpy as np
import torch
from pathlib import Path

TOKENS = Path(__file__).parent.parent / "data" / "pg19_data" / "tokens"

class Corpus:

    def __init__(self, tokens_dir: Path = TOKENS, seed: int = 0):
        self.tokens_dir = tokens_dir
        self.shards: dict[str, list[np.memmap]] = {} 
        self.weights: dict[str, list[float]] = {} 
        self.rng = np.random.default_rng(seed)
        self._populate_shards()

    def _populate_shards(self):
        for split in ("train", "validation", "test"):
            paths = sorted(self.tokens_dir.glob(f"{split}-*.bin"))

            self.shards[split] = []
            for path in paths:
                self.shards[split].append(np.memmap(path, dtype=np.uint16, mode="r"))

            lengths = []
            for shard in self.shards[split]:
                lengths.append(len(shard))

            lengths = np.array(lengths, dtype=np.uint64)
            self.weights[split] = lengths / lengths.sum()



    def get_batch(self, split: str, block_size: int, batch_size: int, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:

        batches = []

        for _ in range(batch_size):
            #First pick a file to read from
            file_c = self.rng.choice(len(self.shards[split]), p=self.weights[split])

            shard = self.shards[split][file_c]

            start_pos = self.rng.integers(0, len(shard) - block_size - 1)

            chunk = shard[start_pos: start_pos+block_size+1].astype(np.int64)

            batches.append(chunk)

        #Turned into 2d array of [batch, block]
        batches = np.stack(batches)
        batches = torch.from_numpy(batches)

        x = batches[:, :-1]
        y = batches[:, 1:]

        if device == "cuda":
            x=x.pin_memory().to(device, non_blocking=True)
            y=y.pin_memory().to(device, non_blocking=True)

        return (x, y)
        


        


