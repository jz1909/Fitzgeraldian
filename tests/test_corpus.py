from pathlib import Path

import pytest
import torch

from corpus import Corpus
from tokenizer import BPETokenizer

TOKENIZER = Path(__file__).parent.parent / "data" / "tokenizer" / "pg19_32k.json"
SPLITS = ("train", "validation", "test")


@pytest.fixture(scope="module")
def corpus():
    return Corpus(seed=0)


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer.load(TOKENIZER)


def test_shards_found(corpus):
    assert len(corpus.shards["train"]) == 23
    assert len(corpus.shards["validation"]) == 1
    assert len(corpus.shards["test"]) == 1
    assert sum(len(s) for s in corpus.shards["train"]) == 2_591_184_938


@pytest.mark.parametrize("split", SPLITS)
def test_shapes_and_shift(corpus, split):
    x, y = corpus.get_batch(split, block_size=128, batch_size=8)
    assert x.shape == y.shape == (8, 128)
    assert x.dtype == y.dtype == torch.int64
    assert torch.equal(x[:, 1:], y[:, :-1])  # y is x shifted by one
    assert x.min() >= 0 and x.max() < 32768


def test_decodes_to_real_text(corpus, tok):
    x, _ = corpus.get_batch("validation", block_size=256, batch_size=4)
    for row in x:
        text = tok.decode(row.tolist())
        letters = sum(c.isalpha() or c.isspace() for c in text)
        assert letters / len(text) > 0.8, text
        assert text.count(" ") > 20, text  # words, not one giant token soup


def test_seeded(corpus):
    a = Corpus(seed=123).get_batch("train", 64, 4)[0]
    b = Corpus(seed=123).get_batch("train", 64, 4)[0]
    c = Corpus(seed=124).get_batch("train", 64, 4)[0]
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_samples_many_shards():
    c = Corpus(seed=0)
    picked = set()
    for _ in range(200):
        x, _ = c.get_batch("train", 16, 1)
        picked.add(x[0, 0].item())
    assert len(picked) > 100  # windows are spread out, not stuck in one place


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_cuda(corpus):
    x, y = corpus.get_batch("train", 1024, 16, device="cuda")
    assert x.is_cuda and y.is_cuda
    assert torch.equal(x[:, 1:], y[:, :-1])
