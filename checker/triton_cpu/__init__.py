import inspect
import itertools
import sys

import numpy as np

from . import language
from .language import KernelError, Pointer, STATE

__version__ = "cpu-checker"


def cdiv(a, b):
    return -(-a // b)


def next_power_of_2(n):
    n = int(n)
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


class Config:
    def __init__(self, kwargs=None, **_ignored):
        self.kwargs = dict(kwargs or {})


def _to_pointer(value, name):
    array = None
    if type(value).__module__.split(".")[0] == "torch" and hasattr(value, "numpy"):
        if not value.is_contiguous():
            raise KernelError(f"'{name}' is not contiguous; call .contiguous() before passing it to a kernel")
        array = value.detach().numpy()
    elif isinstance(value, np.ndarray):
        array = value
    if array is None:
        return value
    return Pointer(array.reshape(-1), 0, name)


class JITFunction:
    def __init__(self, fn, defaults=None):
        self.fn = fn
        self.defaults = dict(defaults or {})
        self.__name__ = fn.__name__
        self.names = list(inspect.signature(fn).parameters)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            merged = dict(self.defaults)
            merged.update(kwargs)
            merged.pop("num_warps", None)
            merged.pop("num_stages", None)
            shape = grid(merged) if callable(grid) else grid
            if isinstance(shape, int):
                shape = (shape,)
            shape = tuple(int(g) for g in shape) + (1,) * (3 - len(shape))
            if len(shape) != 3 or any(g < 0 for g in shape):
                raise KernelError(f"the launch grid must have one to three non-negative sizes, got {grid}")
            call_args = [_to_pointer(v, self.names[i] if i < len(self.names) else f"arg{i}") for i, v in enumerate(args)]
            call_kwargs = {k: _to_pointer(v, k) for k, v in merged.items()}
            STATE.grid = shape
            with np.errstate(all="ignore"):
                for pid in itertools.product(*(range(g) for g in shape)):
                    STATE.pid = pid
                    STATE.programs += 1
                    try:
                        self.fn(*call_args, **call_kwargs)
                    except KernelError as error:
                        raise KernelError(f"{self.__name__}, program {pid[:sum(1 for g in shape if g > 1) or 1]}: {error}") from None
        return launch

    def __call__(self, *args, **kwargs):
        raise KernelError(f"launch a kernel with a grid, for example {self.__name__}[(num_programs,)](...)")


def jit(fn=None, **_ignored):
    if fn is None:
        return lambda f: JITFunction(f)
    return JITFunction(fn)


def autotune(configs, key=None, **_ignored):
    def decorate(kernel):
        if not isinstance(kernel, JITFunction):
            kernel = JITFunction(kernel)
        return JITFunction(kernel.fn, configs[0].kwargs if configs else {})
    return decorate


def install():
    module = sys.modules[__name__]
    sys.modules["triton"] = module
    sys.modules["triton.language"] = language
