<p align="center">
    <img src="misc/fitzgerald.jpg" alt="A picture of Fitzgerald" width="200">
</p>

# Fitzgeraldian

## About

This is mostly a pedagogical attempt at learning the largest concepts in modern LLMs by doing, and by that, I mean creating multiple iterations of a transformer based architecture where I handwrite key concepts for most of them. I think this is a really cool way to not only understand what's going on under the hood, but also get to benchmark different versions of models that have different architecture. Thus, I'm sort of fitting a ton of concepts into one singular project as a mega-gpt. 

## Iterations

**v0: character-level Fitzgerald** (done, in `v0/`)
- A ~12M parameter GPT trained on 7 of Fitzgerald's books, then fine-tuned to chat
- From scratch: attention heads, layer norm, a character tokenizer with chat tokens, the chat template, loss masking, mining conversations out of the novels and his one play, the pretraining and SFT loops, and the chat REPL

**v1: ~244M parameters on PG-19** (in progress, in `v1/`)
- Shared by all three models below: [PG-19](https://huggingface.co/datasets/emozilla/pg19), 28,541 pre-1919 books, about 2.6B tokens, trained for about 2 passes (5B tokens)
- Each model is about 244M parameters (1024 wide, 14 layers, 16 heads), trained with the same tokenizer, data and compute budget so they can be compared
- From scratch: cleaning the books (stripping Gutenberg boilerplate, unwrapping prose without flattening poetry), a byte-level BPE tokenizer trainer with a 32k vocabulary (tiktoken only does the fast encoding), and a loader that streams token windows straight from disk

**v1, Model 1: the modern baseline** (writing it now)
- From scratch: RMSNorm, rotary position embeddings, SwiGLU, QK-norm, and flash attention, first in plain PyTorch and then as a GPU kernel

**v1, Model 2: mixture of experts** (planned)
- From scratch: the router, top-2 experts, and the auxiliary load-balancing loss, compared against DeepSeek's balancing trick that drops that loss

**v1, Model 3: attention residuals** (planned)
- From scratch: letting each layer attend over the outputs of earlier layers instead of just adding to a running total (Kimi, 2026)

**v1, post-training** (planned)
- From scratch: SFT on conversations mined from PG-19's plays and novels, then maybe DPO and GRPO
