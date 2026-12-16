<p align="center">
    <img src="misc/fitzgerald.jpg" alt="A picture of Fitzgerald" width="200">
</p>

# Fitzgeraldian

A GPT trained from scratch on old books and post-trained so you can talk to it. It started as a tiny character-level model trained on the collected works of F. Scott Fitzgerald (hence the name), and I'm now rebuilding it as a ~200M parameter model trained on a much bigger library, built three times over, with each version adding a newer idea from the last few years of language model research.

Here's the original Fitzgerald version:

```
you: Who is she?
fitz: She's a big bomb. He will forget you to-night.
you: Do you love her, old sport?
fitz: I can't leave him over town and have him forgotten one.
you: I think I shall go to New York.
fitz: And toke me to her into the house before they were too late.
```

It is definitely not a great conversationalist. It has only about 12M parameters, and it has read around seven books and nothing else, spelling out one character at a time. However, this is simply something I'm tinkering with for pedagogical purposes, and the plan below is how I'm going to try to make it a lot better.

## Why this exists

I've had experience with transformer architecture before by messing around on notebooks but never set out to actually do something with it. Given that I have an interest for literature and that I wanted to reinforce my understanding of attention, this seemed like a perfectly scaled project for me to play with. I also wanted to experience what it was like doing the dirty work of scraping a pretraining corpus alongside processing it for SFT.

Now that the small version works end to end, I want to use it to learn how models have actually changed since GPT-2: not just read about mixture of experts or the newest residual tricks, but build them, train them on the same data, and see for myself whether they help.

The rules I set for myself:

- **No excessive library calls for the interesting parts.** Attention (including flash attention), normalization, rotary embeddings, the tokenizer, the experts and their router, the chat template, the loss masking, and the training loops are all written out by hand.
- **Experiment small, train big once.** Every idea gets tried on a small test model on my RTX 5070 Ti first. Only the versions that work get the full ~200M run on a rented cloud GPU, so I'm not paying to find bugs.

## The plan: a timeline in three models

The idea is to train three ~200M parameter models on exactly the same books, with the same tokenizer and roughly the same amount of compute. The only thing that changes between them is the architecture, and each one builds on the one before it, a bit like walking forward through the last few years of research. If one comes out better than another, the architecture is the reason.

**The starting point (what's in the repo now).** A GPT-2 style model: learned position tables, LayerNorm, a plain feedforward layer, and characters as tokens. This is what everything after it gets compared to.

**Model 1: the modern baseline.** The handful of small changes that nearly every model since Llama has picked up. RMSNorm instead of LayerNorm, rotary embeddings instead of a position table, a gated feedforward layer (SwiGLU), and normalizing the queries and keys inside attention so training doesn't blow up. None of these are exciting on their own, but together they're the standard starting point now, and the next two models are built on top of this one.

I'm also writing my own flash attention for this one. Plain attention builds a giant table of scores between every pair of tokens, which eats memory and gets slow as the context grows. Flash attention works through that table in small tiles and keeps a running softmax as it goes, so the full table never has to exist. It gives exactly the same answer, just faster. I'll write it in plain PyTorch first to understand the trick, then as a real GPU kernel, and check it against PyTorch's built-in version.

**Model 2: mixture of experts.** Instead of one big feedforward layer in each block, there are several smaller "experts", and a little router decides which two of them each token goes through. The model ends up with far more parameters in total but only uses a fraction of them for any given token, which is how a lot of the big recent models (Mixtral, DeepSeek, Kimi) get so large without getting proportionally slower. The catch is that the router tends to fall in love with a few experts and ignore the rest, so there's an extra term in the loss (the auxiliary loss) that nudges it to spread tokens out evenly. I also want to try DeepSeek's trick of balancing the experts without that extra loss at all and compare the two.

**Model 3: attention residuals.** Normally each layer just adds its output onto a running total that gets passed up the stack. Attention residuals, from a 2026 paper by the Kimi team, let each layer look back at what every earlier layer produced and choose which ones to pull from, basically attention, but across the layers instead of across the sentence. It's the newest idea here and was designed for much deeper models than mine, so it might not make much of a difference at this size, but that's part of what I want to find out.

### The data

Seven books isn't nearly enough for a model this size, so pretraining moves to [PG-19](https://huggingface.co/datasets/emozilla/pg19), about 28,000 Project Gutenberg books published before 1919, or roughly 2.5 billion tokens. The funny part is that Fitzgerald's first novel came out in 1920, so none of his books are in it. Rather than bolt him back on at the end, I'm letting him go: the new models are general old-literature models that learn from the writers who came just before him. The name stays because that's where the project started.

I'm also getting off the character level. I'll write my own BPE tokenizer and train it on PG-19, which fits roughly four times as much text into the same context and stops the model from spending most of its capacity on spelling.

### Fair comparisons

Small differences in loss can just be luck, so I can't train three big models once each and call it. Each change gets tested first on a ~50M parameter version on my own GPU, compared against the version before it at the same amount of compute, and run more than once when the gap is small. The full ~200M runs come last.

### Then SFT

Each model then goes through the same post-training I already have: chat formatting, loss masking on just the replies, and a bit of replay from pretraining so it doesn't forget how to write. What changes is the data. Instead of conversations pulled from seven Fitzgerald books, the same dialogue miner gets pointed at PG-19, which has a lot of plays (where every line is labeled with its speaker) plus thousands of novels full of quoted dialogue. That should be tens of thousands of conversations instead of a couple thousand.

My guess is the replies will be much more fluent, but they still won't always answer what you said, since dialogue pulled from novels doesn't always follow on from the line before it. Cleaning that up is probably worth more than any architecture change, so it's on the list too.

## Running it

This is for the original small character-level version, which now lives in `v0/`. You'll need ideally a CUDA GPU. The cleaned corpus and the SFT data are already in the repo. The checkpoints are not, so you train your own.

```bash
uv sync
cd v0

# pretrain from scratch 
uv run python attention.py

# fine-tune for chat 
uv run python sft_training.py

# talk to it
uv run python chat.py
```

To rebuild the data yourself instead:

```bash
cd data && uv run python corpus_collect.py && cd ..   # download and normalize the books
uv run python data/build_sft_data.py                  # mine the chat conversations
```

## Layout

```
v1/                     the new ~200M models (in progress)
  tokenizer.py            byte-level BPE trainer, wrapped in tiktoken for fast encoding
v0/                     the original character-level Fitzgerald model, kept as a reference
  attention.py            the transformer and the pretraining loop
  corpus.py               character tokenizer (+ chat special tokens) and batching
  sft_utils.py            chat template rendering, loss masks, growing the vocab
  sft_training.py         the SFT loop: batching, replay, LR schedule, eval, saving
  chat.py                 loading the SFT model, sampling, and the chat REPL
  bigram.py               the original bigram model, kept for posterity
data/corpus_collect.py  downloads and cleans Fitzgerald's books from Gutenberg (v0)
data/build_sft_data.py  mines conversations out of the books (to be pointed at PG-19)
data/corpus_data.ipynb  corpus analysis (paragraph lengths and so on)
data/fitzgerald_data/   the cleaned Fitzgerald corpus and SFT conversations, used by v0
```

The new code for the 200M models goes in `v1/` as it gets written.

## Further down the line

**Preference tuning and RL.** The rest of the standard post-training pipeline.
- **DPO:** sample pairs of replies from the SFT model, label the better one (by a scoring function or by hand), and tune against a frozen copy of the SFT model.
- **GRPO:** programmatic rewards, like actually stopping, staying within the vocabulary of the books it learned from, and hitting a target length or including a given word, with group-normalized advantages and a KL penalty back to the SFT model. Small models are very good at reward hacking, so the vocabulary reward is there to stop it from inventing words to game the others.

**Looped transformers.** Running the same layers more than once instead of stacking more of them. It would make a fun fourth entry in the timeline.
