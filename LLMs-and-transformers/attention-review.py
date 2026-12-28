# implementing attention from memory 
import torch 
import torch.nn as nn
import torch.nn.functional as F
import math

# assume implementation is for a single head
def attention(Q, K, V, mask=None):
    d_model = Q.size(-1)
    scores = Q @ K.transpose(-2, -1)
    # since single head, d_k = d_model // 1
    
   
    # basic attention
    if mask == None:
        scaled_scores = scores / math.sqrt(d_model)
        softmaxed_scores = F.softmax(scaled_scores, dim=-1)                # squish everything between 0 and 1 
        attention_matrix = softmaxed_scores @ V 
        return attention_matrix, softmaxed_scores
    # apply mask 
    else:
        scaled_scores = scores / math.sqrt(d_model)

        # !! APPLY the mask to SCALED SCORES
        # apply the mask using masked_fill
        # set the masked values to negative infinity
        masked_scores = scaled_scores.masked_fill(~mask, float("-inf"))
        softmaxed_scores = F.softmax(masked_scores, dim=-1)                 # squish everything between 0 and 1 
        attention_matrix = softmaxed_scores @ V 

        return attention_matrix, softmaxed_scores



class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h):
        super().__init__()
        self.d_model = d_model
        assert d_model % h == 0
        self.h = h

        self.Q = nn.Linear(d_model, d_model, bias=False)
        self.K = nn.Linear(d_model, d_model, bias=False)
        self.V = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.d_k = self.d_model // h

    def split_into_heads(self, X):
        B, sequence_length, d_model = X.shape
        return X.view(B, sequence_length, self.h, self.d_k).transpose(1, 2)

    def forward(self, X, padding=None):
        B, T, d_model = X.shape

        # Get predictioons 
        Q_pred = self.Q(X)
        K_pred = self.K(X)
        V_pred = self.V(X)

        # Multiply Q, K and V by X
        Q_h = self.split_into_heads(Q_pred)
        K_h = self.split_into_heads(K_pred)
        V_h = self.split_into_heads(V_pred)

        autoregressive_mask = torch.ones(T, T, dtype=torch.bool, device=X.device).tril()
        if padding is not  None:
            autoregressive_mask = autoregressive_mask & padding[:, None, None, :] 

        attention_matrix, weights =  attention(Q_h, 
                                         K_h, 
                                         V_h, 
                                         mask=autoregressive_mask)

        # merge heads
        scores = attention_matrix.transpose(1, 2).reshape(B, T, d_model)

        res = self.out(scores)
        return res, weights




class TransformerBlock(nn.Module):
    def __init__(self, d_model, h, pre_norm=False):
        super().__init__()

        self.d_model = d_model
        self.h = h 
        assert d_model % h == 0
        self.pre_norm = pre_norm
        self.d_k = self.d_model / h

        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)

        self.FFN = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), 
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

        self.multi_head_attn = MultiHeadAttention(self.d_model, 
                                                       self.h)

    def forward(self, X, pad_mask=None):
        B, T, d_model = X.shape

        
        if self.pre_norm:
            # apply layer norm before passing into MHA
            ln1 = self.layer_norm1(X)
            attention_matrix, _ = self.multi_head_attn(ln1, pad_mask)
            X = X + attention_matrix

            ln2 = self.layer_norm2(X)
            ffn_out = self.FFN(ln2)
            X = X + ffn_out
        else:
            attention_matrix, _ = self.multi_head_attn(X, pad_mask)
            X = X + attention_matrix
            X = self.layer_norm1(X)

            ffn_output = self.FFN(X)
            X = X + ffn_out
            X = self.layer_norm2(X)

        return X









block = TransformerBlock(32, 4, pre_norm=True)
block(torch.randn(2, 5, 32)).pow(2).mean().backward()
for name, p in block.named_parameters():
    assert p.grad is not None, f"{name} was never used"
