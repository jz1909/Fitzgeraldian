from pathlib import Path
from typing import Annotated

import pyarrow.parquet as pq
import typer
from huggingface_hub import HfApi, hf_hub_download


def list_files(repo_id: str) -> dict[str, list[str]]:

    out = {}

    for parquet in HfApi().list_repo_files(repo_id, repo_type="dataset"):
        if parquet.startswith("data/") and parquet.endswith(".parquet"):
            split = parquet.split("/")[-1].split("-")[0]
            if split in out:
                out[split].append(parquet)
            else:
                out[split] = [parquet]

    return out


def download_split(repo_id: str, files: list[str], out_dir: str) -> None:
    for file in files:
        print(f"Downloading {file} from {repo_id} to {out_dir}")

        hf_hub_download(
            repo_id=repo_id, filename=file, repo_type="dataset", local_dir=out_dir
        )


def file_summary(path: Path) -> dict:

    parquet_file = pq.ParquetFile(path)
    row_count = pq.ParquetFile(path).metadata.num_rows
    text_len = []
    pub_dates = []

    for batch in parquet_file.iter_batches(
        batch_size=64, columns=["text", "publication_date"]
    ):
        text_len += [len(t) for t in batch.column("text").to_pylist()]
        pub_dates += batch.column("publication_date").to_pylist()

    char_count = sum(text_len)
    median_len = sorted(text_len)[len(text_len) // 2]
    median_pub_date = sorted(pub_dates)[len(pub_dates) // 2]

    return {
        "book_count": row_count,
        "char_count": char_count,
        "median_len": median_len,
        "median_pub_date": median_pub_date,
    }


def main(splits: Annotated[list[str] | None, typer.Option()] = None):

    if splits is None:
        splits = ["validation", "test", "train"]
    repo_id = "emozilla/pg19"
    out_dir = Path(__file__).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    files = list_files(repo_id)
    print(files)

    for split in splits:
        download_files = files[split]
        download_split(repo_id, download_files, out_dir)

        for file in download_files:
            path = out_dir / file
            summary = file_summary(path)
            print(f"Summary for {file}: {summary}")


if __name__ == "__main__":
    typer.run(main)
