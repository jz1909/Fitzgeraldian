import torch
import torch.nn as nn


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








        
        











