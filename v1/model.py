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










