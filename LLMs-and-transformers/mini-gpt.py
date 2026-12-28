import torch 
import torch.nn as nn
import torch.nn.functional as F
import math

from attention import MultiHeadAttention, Block

class GPT(nn.Module):
    def __init__(self, vocab_size, d_model, h, n_layers, max_len):
        super().__init__()
        # token embedding, position embedding, nn.ModuleList of Blocks,
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.h = h 
        self.n_layers = n_layers
        self.max_len = max_len

        self.token_embeddings = nn.Embedding(vocab_size, embedding_dim=d_model)
        self.positional_embeddings = nn.Embedding(max_len, embedding_dim=d_model)
        self.blocks = nn.ModuleList([Block(self.d_model, self.h, pre_norm=True) for i in range(n_layers)])
        
        # final LayerNorm, lm_head: d_model -> vocab_size
        self.layer_norm_final = nn.LayerNorm(d_model)
        self.final_linear_layer = nn.Linear(d_model, vocab_size)

       

    def forward(self, idx, targets=None):
        # idx, targets: (B, T) integers
        B, T = idx.shape
        # tokenize the input and get positional embeddings
        token_embeds = self.token_embeddings(idx)
        # make a list of positions first and then pass them into pos_embeds
        positions = torch.arange(T, device=idx.device)
        pos_embeds = self.positional_embeddings(positions)

        X = token_embeds + pos_embeds
        #print("Embedding shape should be (B, T, max_len)", X.shape)

        for block in self.blocks:
            X = block(X)

        X = self.layer_norm_final(X)
        X = self.final_linear_layer(X)


        if targets is not None:
            reshaped_X = X.reshape(B * T, self.vocab_size)
            loss = F.cross_entropy(reshaped_X, targets.reshape(B * T))
        else:
            loss = None
        # return logits (B, T, vocab_size), loss (or None)
        return X, loss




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