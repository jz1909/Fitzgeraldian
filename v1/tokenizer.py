import heapq
import itertools
import json
import time
from pathlib import Path

import regex as re
import tiktoken
import typer

SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|pad|>",
]


def get_chunks(text: str) -> dict[tuple[int, ...], int]:

    chunk_dict = {}

    chunks = re.findall(SPLIT_PATTERN, text)
    for chunk in chunks:
        curr_tuple = tuple(chunk.encode("utf-8"))

        if curr_tuple not in chunk_dict:
            chunk_dict[curr_tuple] = 1
        else:
            chunk_dict[curr_tuple] += 1

    return chunk_dict


def count_pairs(chunks: dict[tuple[int, ...], int]) -> dict[tuple[int, int], int]:

    pair_dict = {}

    for chunk in chunks:
        for i in range(len(chunk) - 1):
            pair = (chunk[i], chunk[i + 1])
            if pair not in pair_dict:
                pair_dict[pair] = chunks[chunk]
            else:
                pair_dict[pair] += chunks[chunk]

    return pair_dict


def merge(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:

    new_tuple = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_tuple.append(new_id)
            i += 2
        else:
            new_tuple.append(ids[i])
            i += 1

    return tuple(new_tuple)


class BPETokenizer:
    def __init__(self, merges: dict[tuple[int, int], int] | None = None):

        self.merges = merges or {}
        self.vocab = self._build_vocab()
        self.enc = self._to_tiktoken() if self.merges else None

    def train(self, text: str, vocab_size: int) -> None:
        self.merges = {}
        self.vocab = self._build_vocab()

        chunks = get_chunks(text)
        words = list(chunks.keys())
        freqs = list(chunks.values())
        pair_counts = count_pairs(chunks)

        where = {}
        for idx, word in enumerate(words):
            for p1, p2 in itertools.pairwise(word):
                pair = (p1, p2)
                if pair not in where:
                    where[pair] = set()

                where[pair].add(idx)

        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)

        num_merges = vocab_size - 256 - len(SPECIAL_TOKENS)

        for i in range(num_merges):
            new_id = 256 + i

            while heap:
                neg_count, best_pair = heapq.heappop(heap)
                if pair_counts.get(best_pair, 0) == -neg_count:
                    break
            else:
                break

            curr_best_list = list(where[best_pair])
            changed = set()

            for idx in curr_best_list:
                word = words[idx]
                freq = freqs[idx]
                if best_pair not in itertools.pairwise(word):
                    continue

                for pair in itertools.pairwise(word):
                    pair_counts[pair] -= freq
                    changed.add(pair)

                word = merge(word, best_pair, new_id)
                words[idx] = word
                for p in itertools.pairwise(word):
                    pair_counts[p] = pair_counts.get(p, 0) + freq
                    changed.add(p)
                    where.setdefault(p, set()).add(idx)

            for p in changed:
                if pair_counts[p] > 0:
                    heapq.heappush(heap, (-pair_counts[p], p))

            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

        self.vocab = self._build_vocab()
        self.enc = self._to_tiktoken()

    def _build_vocab(self) -> dict[int, bytes]:
        vocab = {i: bytes([i]) for i in range(256)}

        for (a, b), idx in self.merges.items():
            vocab[idx] = vocab[a] + vocab[b]

        for i, token in enumerate(SPECIAL_TOKENS):
            vocab[256 + len(self.merges) + i] = token.encode("utf-8")

        return vocab

    def _to_tiktoken(self) -> tiktoken.Encoding:

        merge_ranks = {}
        for i in range(256 + len(self.merges)):
            merge_ranks[self.vocab[i]] = i

        specials = {}
        for j, tok in enumerate(SPECIAL_TOKENS):
            specials[tok] = 256 + len(self.merges) + j

        return tiktoken.Encoding(
            name="pg19",
            pat_str=SPLIT_PATTERN,
            mergeable_ranks=merge_ranks,
            special_tokens=specials,
        )

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str, allowed_special: bool = False) -> list[int]:

        if self.enc is None:
            raise ValueError("Tokenizer has not been trained yet.")

        if allowed_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode_ordinary(text)

    def encode_special(self, token: str) -> int:

        if token not in SPECIAL_TOKENS:
            raise KeyError("Special Token does not exist")

        return self.enc.encode_single_token(token)

    def decode(self, ids: list[int]) -> str:

        if self.enc is None:
            raise ValueError("Tokenizer has not been trained yet.")

        return self.enc.decode(ids)

    def save(self, path: str) -> None:
        data = [[a, b, idx] for (a, b), idx in self.merges.items()]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text())
        merges = {(a, b): idx for a, b, idx in data}
        return cls(merges)


def main(
    input: Path,
    vocab_size: int = 1024,
    out: Path = Path(__file__).parent.parent / "data" / "tokenizer" / "mini_1024.json",
):

    text = input.read_text(encoding="utf-8")
    new_tokenizer = BPETokenizer()
    start_time = time.time()
    new_tokenizer.train(text, vocab_size)
    elapsed = time.time() - start_time
    print(f"Training Finished: {elapsed} elapsed.")
    new_tokenizer.save(out)


if __name__ == "__main__":
    typer.run(main)
