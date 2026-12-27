'''
Following are the hyperparams:

B = batch
T = sequence length
d_model = embedding dimension 
num_heads = heads 
d_k = d_model // h 



X --> (B, T, d_model)
Q --> (B, T, d_model)
K --> (B, T, d_model)
V -->  (B, T, d_model)

Three parts. Implementing:
1. attention
2. MultiHeadAttention
3. Block
'''

import torch 
import math 
import torch.nn as nn # import neural network
import torch.nn.functional as F


# NOTE: for multi-head attention, we just have d_k = d_model // h
# For single head attention, d_k = d_model // 
# d_model is the embedding dimension
def attention(Q, K , V, mask=None):
    """
    A = softmax((Q K_transpose)/ sqrt(d_k)) times V
    """
    d_k = Q.size(-1)                        # last embedding dimension
    attn_scores = Q @ K.transpose(-2, -1)        #c dont transpose on the batching dimension
    
    if mask == None:
        softmaxed_scores = F.softmax((attn_scores / math.sqrt(d_k)), dim=-1)
        return  softmaxed_scores @ V,  softmaxed_scores

    else:
        masked_scores = attn_scores.masked_fill(~mask, float("-inf"))
        softmaxed_scores = F.softmax((masked_scores / math.sqrt(d_k)), dim=-1)
        return  softmaxed_scores @ V , softmaxed_scores

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h):                   # initialize with the embedding dimension and number of heads
        super().__init__()
        assert d_model % h == 0                       # embedding dimension should be divisible by 
        self.h = h
        self.d_k = d_model // h

        # these matrices are of size (d_model x d_model) because theyre applied BEFORE the split
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def split_heads(self, x):
        B, sequence_length, _ = x.shape
        return x.view(B, sequence_length, self.h, self.d_k).transpose(1, 2)

    def forward(self, X, pad_mask=None):
        # Get the sizes
        B, T, d_model = X.shape	
        # Project x
        Q = self.q_proj(X)
        K = self.k_proj(X)
        V = self.v_proj(X)

        # Split heads (B, h, T, d_k)
        Q_h = self.split_heads(Q)
        K_h = self.split_heads(K)
        V_h = self.split_heads(V)

        # Build the causal mask
        mask = torch.ones(T, T, 
                          dtype=torch.bool,                 # torch.ones gives floats by default, but we want bools
                          device=X.device).tril()           # puts the mask on the same device as the input
        
        # Add padding, if given
        # pad_mask                      (B, T)
        # pad_mask[:, None, None, :]    (B, 1, 1, T)
        # scores                        (B, h, T, T)
        #                                      ↑  ↑
        #                                 query  key
        if pad_mask is not None:
            mask = mask & pad_mask[:, None, None, :]    
        
        
        # Call your attention
        attn, weights = attention(Q=Q_h,
                         K=K_h, 
                         V=V_h, 
                         mask=mask)
        
        # Merge heads
        scores = attn.transpose(1, 2).reshape(B, T, d_model)

        # Output projection
        out = self.out_proj(scores)	
        # Return the output and the weights

        return out, weights


# A transformer block
class Block(nn.Module):
    def __init__(self, d_model, h, pre_norm=True):
        super().__init__()
        # attention, 2 LayerNorms, MLP: C -> 4C -> GELU -> C
        self.d_model = d_model
        self.h = h
        self.MHA = MultiHeadAttention(d_model=d_model, h=h)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)

        self.MLP = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), 
            nn.GELU(), 
            nn.Linear(4 * d_model, d_model)
        )
        self.pre_norm = pre_norm


    def forward(self, x, pad_mask=None):
        X, _ = self.MHA(x, pad_mask)

        if self.pre_norm:
            # pre-norm:  x = x + f(norm(x))
            # FIRST NORM THEN ADD 
            ln1 = self.layer_norm1(x)
            attention_output, _ = self.MHA(ln1, pad_mask)
            x = x + attention_output
            ln2 = self.layer_norm2(x)
            x = x + self.MLP(ln2)
            
        else:
            # post-norm: x = norm(x + f(x))
            attention_output, _ = self.MHA(x, pad_mask) 
            x = x + attention_output
            ln1 = self.layer_norm1(x)
            mlp_out = self.MLP(ln1)
            x = x + mlp_out
            x = self.layer_norm2(x)
        return x






#######################################
######### TESTING 1. ##################
#######################################

torch.manual_seed(0)
B, T, d_model, num_heads = 2, 5, 32, 4

X = torch.randn(B, T, d_model) # input matrix, for which we wanna compute the attention
Q = torch.randn(B, T, d_model)
K = torch.randn(B, T, d_model)
V = torch.randn(B, T, d_model)

print("Single Head Attention")
print(attention(Q=Q, K=K, V=V))        


print("MASKED Single Head Attention")
print(attention(Q=Q, K=K, V=V))        



#######################################
######### TESTING 2. ##################
#######################################

torch.manual_seed(0)
B, T, C, h = 2, 5, 32, 4
x = torch.randn(B, T, C)
mha = MultiHeadAttention(C, h)
out, w = mha(x)

# 1. Shapes
print(out.shape, w.shape)       # (2, 5, 32) and (2, 4, 5, 5)

# 2. Weights: lower triangular, each row sums to 1
print(w[0, 0])
assert torch.allclose(w.sum(-1), torch.ones(B, h, T))
assert (w.triu(1) == 0).all()

# 3. Causality: changing the last token must not affect earlier outputs
x2 = x.clone()
x2[:, -1] = torch.randn(B, C)
assert torch.allclose(out[:, :-1],
                        mha(x2)[0][:, :-1], 
                        atol=1e-5)

# 4. Padding: no attention to padded keys
pad = torch.tensor([[1, 1, 1, 1, 1], 
                    [1, 1, 1, 0, 0]], 
                    dtype=torch.bool)
_, wp = mha(x, pad)
assert (wp[1, :, :, 3:] == 0).all()



#######################################
######### TESTING 3. ##################
#######################################
# 6. Both block variants
for pre in (True, False):
    assert Block(C, h, pre)(x).shape == x.shape

# 7. Why we scale by sqrt(d)
for d in (4, 64, 512):
    q, k = torch.randn(10000, 1, d), torch.randn(10000, 10, d)
    s = (q * k).sum(-1)
    print(d, s.var().item(),
          s.softmax(-1).max(-1).values.mean().item(),
          (s / math.sqrt(d)).softmax(-1).max(-1).values.mean().item())
print("all passed")