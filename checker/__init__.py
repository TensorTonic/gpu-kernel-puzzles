import numpy as np

_rng = np.random.default_rng(20261201)


class Out:
    def __init__(self, *shape, dtype=np.float32):
        if len(shape) == 1 and not isinstance(shape[0], int):
            shape = tuple(shape[0])
        self.shape = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)


class Case:
    def __init__(self, name, args, expected, atol=1e-4, rtol=1e-4):
        self.name = name
        self.args = list(args)
        self.expected = [np.asarray(e) for e in expected]
        self.atol = atol
        self.rtol = rtol


def rand(*shape, low=-2.0, high=2.0):
    return _rng.uniform(low, high, size=shape).astype(np.float32)


def randn(*shape, scale=1.0):
    return (_rng.standard_normal(size=shape) * scale).astype(np.float32)
