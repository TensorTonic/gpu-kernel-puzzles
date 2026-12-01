import numpy as np

from checker import Case, Out, randn

TITLE = "FlashAttention forward"
SITE = "https://www.tensortonic.com/problems/triton-flash-attention-fwd"


def attention(q, k, v):
    q, k, v = (t.astype(np.float64) for t in (q, k, v))
    scores = q @ k.T / np.sqrt(q.shape[1])
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ v


def cases():
    shapes = (
        (1, 4, 1.0, "one query and one key"),
        (37, 5, 1.0, "n and d are not powers of two"),
        (64, 16, 1.0, "n is a multiple of the block"),
        (130, 32, 1.5, "many key blocks plus a tail"),
        (100, 24, 8.0, "scores above 100, where a plain exp overflows"),
    )
    for n, d, scale, note in shapes:
        q, k, v = randn(n, d, scale=scale), randn(n, d, scale=scale), randn(n, d)
        yield Case(f"n = {n}, d = {d} ({note})", [q, k, v, Out(n, d)], [attention(q, k, v)], atol=1e-3, rtol=1e-3)
