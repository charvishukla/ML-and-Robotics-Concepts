import torch 
import torch.nn as nn
import torch.nn.functional as F
import math

def filter_logits(logits, top_k=None, top_p=None):
    # logits: (B, vocab_size); set removed tokens to -inf
    raise NotImplementedError

@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
    # loop: last-position logits -> temperature -> filter -> softmax
    #       -> torch.multinomial -> append to idx
    raise NotImplementedError




logits = torch.log(torch.tensor([[0.15, 0.5, 0.05, 0.3]]))
print(filter_logits(logits, top_k=2).softmax(-1))      # [0, 0.625, 0, 0.375]
print(filter_logits(logits, top_p=0.7).softmax(-1))    # same