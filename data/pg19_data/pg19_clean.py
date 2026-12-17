import re
from multiprocessing import Pool
from pathlib import Path
from typing import Annotated

import pyarrow as pa
import pyarrow.parquet as pq
import typer

RAW = Path(__file__).parent / "data"
CLEAN = Path(__file__).parent / "clean"

CREDITS_RE = re.compile(
    r"^(Produced by|E-?text prepared by|This [Ee]-?text|Transcribed from)"
)
TRANSCRIBER_RE = re.compile(r"Transcriber'?s? [Nn]ote")
END_RE = re.compile(r"End of (the |this )?Project Gutenberg")
ILLUSTRATION_RE = re.compile(r"\[Illustration[^\]]*\]")
SPEAKER_RE = re.compile(r"^[A-Z][A-Z .']{1,29}\.?$")

CHAR_MAP = {
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "_": "",
    " ": " ",
    "\t": " ",
    "\r": "",
}


def strip_boilerplate(text: str) -> str:

    end = END_RE.search(text, max(0, len(text) - 5000))
    if end:
        text = text[: end.start()]

    notes = [
        m.start()
        for m in TRANSCRIBER_RE.finditer(text)
        if m.start() > max(len(text) - 5000, len(text) // 2)
    ]
    if notes:
        text = text[: notes[0]]

    paragraphs = re.split(r"\n\s*\n", text.strip())
    head = paragraphs[:5]
    head = [
        p
        for p in head
        if not CREDITS_RE.match(p.strip())
        and not TRANSCRIBER_RE.search(p)
        and "typographical" not in p
    ]

    return "\n\n".join(head + paragraphs[5:])


def wrap_width(text: str) -> int:

    lengths = sorted(len(l.strip()) for l in text.split("\n") if l.strip())
    if not lengths:
        return 0
    return lengths[int(0.95 * (len(lengths) - 1))]


def unwrap(paragraph: str, width: int) -> str:

    lines = [l.strip() for l in paragraph.split("\n") if l.strip()]

    if not lines:
        return ""
    if all(set(l) <= {"*", " "} for l in lines):
        return "* * *"

    speaker = []
    if len(lines) > 1 and SPEAKER_RE.match(lines[0]):
        speaker, lines = [lines[0]], lines[1:]

    capitals = sum(l[0].isupper() for l in lines[1:])
    is_verse = len(lines) >= 3 and capitals > 0.5 * (len(lines) - 1)

    if not is_verse and all(len(l) >= width - 15 for l in lines[:-1]):
        lines = [" ".join(lines)]

    return re.sub(r" {2,}", " ", "\n".join(speaker + lines))


def normalize_pg19(text: str) -> str:

    text = strip_boilerplate(text)
    text = ILLUSTRATION_RE.sub("", text)
    for a, b in CHAR_MAP.items():
        text = text.replace(a, b)
    text = re.sub(r"(?<!-)--(?!-)", "—", text)

    width = wrap_width(text)
    paragraphs = [unwrap(p, width) for p in re.split(r"\n\s*\n", text)]

    return "\n\n".join(p for p in paragraphs if p)


def clean_file(path: Path) -> tuple[str, int, int, int]:

    out = CLEAN / path.name
    if out.exists():
        return path.name, 0, 0, 0

    tmp = out.with_suffix(".tmp")
    raw_chars, clean_chars, books = 0, 0, 0
    writer = None

    for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
        rows = batch.to_pylist()
        for row in rows:
            raw_chars += len(row["text"])
            row["text"] = normalize_pg19(row["text"])
            clean_chars += len(row["text"])
        rows = [r for r in rows if len(r["text"]) >= 1000]
        books += len(rows)

        table = pa.Table.from_pylist(rows, schema=batch.schema)
        if writer is None:
            writer = pq.ParquetWriter(tmp, batch.schema)
        writer.write_table(table)

    writer.close()
    tmp.rename(out)
    return path.name, books, raw_chars, clean_chars


def main(splits: Annotated[list[str] | None, typer.Option()] = None, workers: int = 8):

    if splits is None:
        splits = ["validation", "test", "train"]
    CLEAN.mkdir(exist_ok=True)
    files = [p for split in splits for p in sorted(RAW.glob(f"{split}-*.parquet"))]

    with Pool(workers) as pool:
        for name, books, raw_chars, clean_chars in pool.imap_unordered(
            clean_file, files
        ):
            if books == 0:
                print(f"skip {name} (already cleaned)")
            else:
                print(
                    f"{name}: {books} books, {raw_chars / 1e6:.1f}M -> {clean_chars / 1e6:.1f}M chars"
                )


if __name__ == "__main__":
    typer.run(main)
