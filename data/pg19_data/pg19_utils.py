import random
from pathlib import Path
import pyarrow.parquet as pq

DATA = Path(__file__).parent / "data"


def split_files(split: str) -> list[Path]:
    return sorted(DATA.glob(f"{split}-*.parquet"))


def iter_books(split: str, columns: list[str]):

    for path in split_files(split):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=columns):
            yield from batch.to_pylist()


def sample_books(split: str, n: int, seed: int = 0,
                 columns: list[str] = ["short_book_title", "publication_date", "text"]) -> list[dict]:

    files = split_files(split)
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
