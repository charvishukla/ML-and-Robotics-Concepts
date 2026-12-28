"""
Let attention accept a cache of past (K, V) and return the updated one. Concatenate along the T dimension after splitting heads.

Two things to watch:

Positions: the new token's position is T_past, not 0.
Mask: its shape becomes (T_new, T_past + T_new).

Test: feed a sequence one token at a time with the cache, and check that the logits match a full forward pass using torch.allclose(..., atol=1e-5).

"""