import random
from pathlib import Path

import typer
from pg19_clean import CLEAN
from pg19_utils import sample_books


def build_sample(target_chars: int = 1_000_000, seed=1) -> str:
    """
    Build sample of dataset with a certain amount of characters for training the toeknizer.
    """
    chars_remaining = target_chars
    books = sample_books("train", 400, seed=seed, columns=["text"], root=CLEAN)

    text_list = []

    random.Random(seed).shuffle(books)

    for book in books:
        text_list.append(book["text"])
        chars_remaining -= len(book["text"])
        if chars_remaining <= 0:
            break

    return "\n\n".join(text_list)


def main(target_chars: int = 1_000_000, name: str = "mini_tok_sample.txt"):

    text_chunk = build_sample(target_chars)
    out = Path(__file__).parent / name
    out.write_text(text_chunk, encoding="utf-8")
    print(f"{out.name}: {len(text_chunk):,} chars")


if __name__ == "__main__":
    typer.run(main)
