import torch
import torch.nn as nn
import math
from torch.nn import functional as F
from config import GPTConfig


dropout = 0.0


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):

        super().__init__()
        self.eps = eps
        #fp32
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # x is (B,T,C)

        #Find RMS first
        squared = x.pow(2)
        # Mean into (B, T, 1)
        mean = torch.mean(squared, -1, keepdim=True)
        mean += self.eps
        rms = torch.sqrt(mean)
        out = (x/rms * self.gamma).type_as(x)

        return out


class RoPE(nn.Module):
    def __init__(self, head_dim, max_len, base=10000):
        super().__init__()
        self.precompute_rope(head_dim, max_len, base)
        

    def precompute_rope(self, head_dim, max_len, base):

        #(B, T, H, D)
        #Each attention head splits C into H x D, so we're rotating across D dims
        #We rotate a pair (x1, x2), RoPE splits it into D/2 pairs and rotate independently
        # We need to build a table of m x D/2 (i), such that each value is a combo of the unique m and the dim for rotation
        # We have D/2 pairs, and since i runs from 0 to (D/2) - 1, to distribute things evenly, the fractional gap shall be (2i)/D

        #Creates 0, 2/D, 4/D...
        steps = torch.arange(0, head_dim, 2).float()/head_dim
        inv_freq = 1/(base ** steps) 
        pos = torch.arange(max_len).float()
        #creates a (m x d/2) table that holds the angle for rotation
        table = torch.outer(pos, inv_freq)
        cos = table.cos()
        sin = table.sin()
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x):
        """
        Returns the post rotation embeddings of a specific head, assuming already split
        """

        #X is (B, T, H, D)
        #cos, sin are (T, D/2)

        T = x.shape[1]

        #cos, sin are now (1, T, 1, D/2) for proper broadcasting
        cos = self.cos[:T][None, :, None, :]
        sin = self.sin[:T][None, :, None, :]

        D = x.shape[-1]
        x1 = x[...,: D//2]
        x2 = x[...,D//2:]

        out1 = (x1 * cos - x2*sin).type_as(x)
        out2 = (x1 * sin + x2 * cos).type_as(x)

        return torch.cat((out1, out2), dim=-1)


class Silu(nn.Module):

    def __init__(self):
        super().__init__()
        self.sig = nn.Sigmoid()    

    def forward(self, x):
        #x * sig(x)
        sig = self.sig(x)
        return x * sig

class SwiGLU(nn.Module):

    def __init__(self, dim, hidden=None):
        super().__init__()

        if hidden is None:
            hidden = 64 * ((8 * dim // 3 + 63) // 64)

        self.gated_linear = nn.Linear(dim, hidden, bias=False)
        self.value = nn.Linear(dim, hidden, bias=False)
        self.silu = Silu()
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):

        output = self.gated_linear(x)
        swish = self.silu(output)
        value = self.value(x) 

        return self.down(swish * value)

class multiheadAttention(nn.Module):

    def __init__(self, dim, n_heads, max_len):
        super().__init__()

        self.head_size = dim//n_heads
        self.n_heads = n_heads
        self.dim = dim
        self.key = nn.Linear(dim, dim, bias=False)
        self.query = nn.Linear(dim, dim, bias=False) 
        self.value = nn.Linear(dim, dim, bias=False) 
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.RoPE = RoPE(self.head_size, max_len)
        self.q_norm = RMSNorm(self.head_size)
        self.k_norm = RMSNorm(self.head_size)
    
    def forward(self, x):
        B = x.shape[0]
        T = x.shape[1]
        H = self.n_heads
        D = self.head_size
        C = self.dim

        #Note that this bypasses the single head design that is then stacked 

        #In v0, we took q, k, v as (C, D) size and created H independent heads then stacked to get (B, T, H * D) = (B,T,C)

        #In v1, we directly take q to be (B, T, C) the split it into independent heads (B, H, T, D), that way, we're keeping heads separate computations while keeping everything in one large matrix

        #(B, T, C) @ (C, C)
        q = self.query(x)
        #(B, T, H, D) -> (B, H, T, D)
        q = q.view(B, T, H, D)
        #qk norm to prevent qk normed values blowing up, creating one hot
        q = self.q_norm(q)
        q = self.RoPE(q)
        q = q.transpose(1, 2)


        k = self.key(x)
        k = k.view(B, T, H, D)
        k = self.k_norm(k)
        k = self.RoPE(k)
        k = k.transpose(1, 2)

        v = self.value(x)
        v = v.view(B, T, H, D).transpose(1, 2)

        #Apply RoPE

        
        # ---- handwirtten naive attention  ----
        # #-> (B, H, T, T)
        # wei = q@k.transpose(2,3)
        #
        # wei = wei.masked_fill(torch.tril(torch.ones(T, T, device = x.device)) == 0, float("-inf"))
        #
        # wei = wei / D**0.5
        #
        # wei = F.softmax(wei,dim=3).type_as(v)
        # #(B, H, T, T) @ (B, H, T, D) -> (B, H, T, D)
        # out = wei @ v

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # -> (B, T, H, D) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        out = self.proj(out)
        out = self.dropout(out)

        return out

class block(nn.Module):

    def __init__(self, dim, n_heads, max_len):
        super().__init__()
        self.attention = multiheadAttention(dim, n_heads, max_len)
        self.preNorm = RMSNorm(dim)
        self.ffnNorm = RMSNorm(dim)
        self.ffn = SwiGLU(dim)


    def forward(self,x):

        #prenorm
        prenormed = self.preNorm(x)
        #attention
        out = self.attention(prenormed)
        #add residual
        h = x + out

        #second norm
        #second residual
        return h + self.ffn(self.ffnNorm(h))  

class GPT(nn.Module):

    def __init__(self, config:GPTConfig):
        super().__init__()
        self.vocab_size = config.vocab_size
        self.dim = config.dim
        self.n_layers = config.n_layers
        self.n_heads = config.n_heads
        self.max_len = config.max_len
        self.token_embedding_table = nn.Embedding(self.vocab_size, self.dim)
        self.norm = RMSNorm(self.dim)
        self.lm_head = nn.Linear(self.dim, self.vocab_size, bias=False)

        self.blocks = nn.ModuleList([block(self.dim, self.n_heads, self.max_len) for _ in range(self.n_layers)])

        self.apply(self._init_weights)

        stdout = 0.02/math.sqrt(2 * config.n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.attention.proj.weight, std = stdout) 
            nn.init.normal_(blk.ffn.down.weight, std = stdout)

    def _init_weights(self, m):

        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):

        #Embedding
        token_embeddings = self.token_embedding_table(idx)
        x = token_embeddings

        #Blocks
        for blk in self.blocks:
            x = blk(x)
        #RMSNorm
        x = self.norm(x)
        #logits
        logits = self.lm_head(x)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.reshape(B*T)
            loss = F.cross_entropy(logits.float(), targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):

        if len(idx) > self.max_len:
            idx = idx[-self.max_len:]

        idx = torch.tensor([idx], dtype=torch.long, device=self.lm_head.weight.device)

        reply = []

        for _ in range(max_new_tokens):
            logits, _ = self.forward(idx[:, -self.max_len:])

            logits = logits[:,-1,:]
            logits = logits/temperature

            if top_k is not None:
                k_highest, _ = torch.topk(logits, min(top_k, logits.size(-1)))

                logits[logits<k_highest[:, [-1]]] = -float('inf')
                

            probs = F.softmax(logits.float(), dim=-1)
            next_id = torch.multinomial(probs, 1)

            reply.append(next_id.item())
            idx = torch.cat([idx, next_id], dim = 1)

        return reply







        

        

        












        
        











