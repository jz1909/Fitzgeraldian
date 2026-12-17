import random
from pathlib import Path

import pyarrow.parquet as pq

DATA = Path(__file__).parent / "data"


def split_files(split: str, root: Path = DATA) -> list[Path]:
    return sorted(root.glob(f"{split}-*.parquet"))


def iter_books(split: str, columns: list[str], root: Path = DATA):

    for path in split_files(split, root):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=columns):
            yield from batch.to_pylist()


def sample_books(
    split: str,
    n: int,
    root: Path = DATA,
    seed: int = 0,
    columns: list[str] | None = None,
) -> list[dict]:

    if columns is None:
        columns = ["short_book_title", "publication_date", "text"]
    files = split_files(split, root)
    counts = [pq.ParquetFile(p).metadata.num_rows for p in files]
    picks = sorted(random.Random(seed).sample(range(sum(counts)), n))

    books = []
    start = 0
    for path, count in zip(files, counts):
        local = [i - start for i in picks if start <= i < start + count]
        if local:
            books += pq.read_table(path, columns=columns).take(local).to_pylist()
        start += count

    return books
