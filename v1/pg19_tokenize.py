from multiprocessing import Pool
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from pyarrow import parquet
from tokenizer import BPETokenizer

ROOT = Path(__file__).parent.parent
CLEAN = ROOT / "data" / "pg19_data" / "clean"
TOKENS = ROOT / "data" / "pg19_data" / "tokens"
TOKENIZER = ROOT / "data" / "tokenizer" / "pg19_32k.json"


def tokenize_file(path: Path) -> tuple[str, int, int]:
    """
    Encode one parquet file and return (name, num_books, num_tokens)
    """

    name = path.stem
    out_path = TOKENS / f"{name}.bin"
    books = 0
    tokens = 0

    if out_path.exists():
        return name, 0, out_path.stat().st_size // 2

    tmp = out_path.with_suffix(".tmp")

    tokenizer = BPETokenizer.load(TOKENIZER)
    eot_id = tokenizer.encode_special("<|endoftext|>")

    with open(tmp, "wb") as file:
        parquet_file = parquet.ParquetFile(path)
        for batch in parquet_file.iter_batches(batch_size=32, columns=["text"]):
            for text in batch.column("text").to_pylist():
                ids = tokenizer.encode(text) + [eot_id]
                np.array(ids, dtype=np.uint16).tofile(file)
                books += 1
                tokens += len(ids)

    tmp.rename(out_path)
    return name, books, tokens


def main(splits: Annotated[list[str] | None, typer.Option()] = None, workers: int = 8):

    if splits is None:
        splits = ["validation", "test", "train"]
    TOKENS.mkdir(parents=True, exist_ok=True)

    files = []
    for split in splits:
        files += sorted(CLEAN.glob(f"{split}-*.parquet"))

    totals = {}
    with Pool(workers) as pool:
        for name, books, tokens in pool.imap_unordered(tokenize_file, files):
            if books == 0:
                print(f"skip {name}")
            else:
                print(f"{name}: {books:,} books, {tokens:,} tokens")

            if name.split("-")[0] not in totals:
                totals[name.split("-")[0]] = 0

            totals[name.split("-")[0]] += tokens
    for split, n in totals.items():
        print(f"{split}: {n:,} tokens")


if __name__ == "__main__":
    typer.run(main)
