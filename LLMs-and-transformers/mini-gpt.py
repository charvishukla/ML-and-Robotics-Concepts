import torch 
import torch.nn as nn
import torch.nn.functional as F
import math

class GPT(nn.Module):
    def __init__(self, vocab_size, d_model, h, n_layers, max_len):
        super().__init__()
        # token embedding, position embedding, nn.ModuleList of Blocks,
        # final LayerNorm, lm_head: d_model -> vocab_size

    def forward(self, idx, targets=None):
        # idx, targets: (B, T) integers
        # return logits (B, T, vocab_size), loss (or None)
        raise NotImplementedError




    torch.manual_seed(0)
V = 65
model = GPT(V, d_model=64, h=4, n_layers=2, max_len=32)
data = torch.randint(0, V, (4, 17))
x, y = data[:, :-1], data[:, 1:]        # shifted by one

logits, loss = model(x, y)
print(logits.shape)                     # (4, 16, 65)
print(loss.item(), math.log(V))         # should be roughly similar

opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
for step in range(300):
    _, loss = model(x, y)
    opt.zero_grad()
    loss.backward()
    opt.step()
print(loss.item())                      # should be close to 0