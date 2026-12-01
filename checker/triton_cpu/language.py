import builtins as _builtins
import math as _math

import numpy as np


class KernelError(Exception):
    pass


class _State:
    pid = (0, 0, 0)
    grid = (1, 1, 1)
    programs = 0
    loaded = 0
    stored = 0


STATE = _State()


class DType:
    def __init__(self, name, np_dtype):
        self.name = name
        self.np = np.dtype(np_dtype)

    def __repr__(self):
        return "tl." + self.name


float16 = DType("float16", np.float16)
float32 = DType("float32", np.float32)
float64 = DType("float64", np.float64)
int1 = DType("int1", np.bool_)
int8 = DType("int8", np.int8)
int16 = DType("int16", np.int16)
int32 = DType("int32", np.int32)
int64 = DType("int64", np.int64)
uint8 = DType("uint8", np.uint8)
uint16 = DType("uint16", np.uint16)
uint32 = DType("uint32", np.uint32)
uint64 = DType("uint64", np.uint64)


class constexpr:
    def __init__(self, value):
        self.value = value


def _np_dtype(dtype):
    if isinstance(dtype, DType):
        return dtype.np
    return np.dtype(dtype)


class Tensor(np.ndarray):
    def to(self, dtype, bitcast=False):
        return _wrap(np.asarray(self).astype(_np_dtype(dtype)))

    def __array_wrap__(self, obj, context=None, return_scalar=False):
        return np.asarray(obj).view(Tensor)


def _wrap(value):
    return np.asarray(value).view(Tensor)


def _is_power_of_two(n):
    return n > 0 and (n & (n - 1)) == 0


def _check_shape(shape, what):
    dims = (shape,) if isinstance(shape, int) else tuple(shape)
    for d in dims:
        if not _is_power_of_two(int(d)):
            raise KernelError(
                f"{what}: block shapes must be powers of two in Triton, got {dims}"
            )
    return tuple(int(d) for d in dims)


class Pointer:
    __array_priority__ = 1000
    __array_ufunc__ = None

    def __init__(self, buffer, offset=0, name="tensor"):
        self.buffer = buffer
        self.offset = offset
        self.name = name

    def __add__(self, other):
        if isinstance(other, Pointer):
            raise KernelError("two pointers cannot be added together")
        return Pointer(self.buffer, self.offset + np.asarray(other, dtype=np.int64), self.name)

    __radd__ = __add__

    def __sub__(self, other):
        return Pointer(self.buffer, self.offset - np.asarray(other, dtype=np.int64), self.name)


def _resolve(ptr, mask, kind):
    if not isinstance(ptr, Pointer):
        raise KernelError(f"tl.{kind} needs a pointer as its first argument, got {type(ptr).__name__}")
    index = np.asarray(ptr.offset, dtype=np.int64)
    if mask is None:
        active = np.ones(index.shape, dtype=bool)
    else:
        index, active = np.broadcast_arrays(index, np.asarray(mask, dtype=bool))
    size = ptr.buffer.shape[0]
    bad = active & ((index < 0) | (index >= size))
    if bad.any():
        first = int(index[bad].flat[0])
        hint = "Pass mask= so the lanes past the end are skipped." if mask is None else "The mask still lets this lane through."
        raise KernelError(
            f"out-of-bounds {kind} on '{ptr.name}': index {first}, but it has {size} elements. {hint}"
        )
    return index, active


def load(pointer, mask=None, other=None, **_ignored):
    index, active = _resolve(pointer, mask, "load")
    out = np.zeros(index.shape, dtype=pointer.buffer.dtype)
    if other is not None:
        out[...] = other
    elif out.dtype.kind == "f":
        out[...] = np.nan
    out[active] = pointer.buffer[index[active]]
    STATE.loaded += int(active.sum())
    return _wrap(out)


def store(pointer, value, mask=None, **_ignored):
    index, active = _resolve(pointer, mask, "store")
    try:
        value = np.broadcast_to(np.asarray(value), index.shape)
    except ValueError:
        raise KernelError(
            f"tl.store on '{pointer.name}': value of shape {np.shape(value)} does not fit pointer block of shape {index.shape}"
        )
    pointer.buffer[index[active]] = value[active].astype(pointer.buffer.dtype)
    STATE.stored += int(active.sum())


def program_id(axis):
    return int(STATE.pid[axis])


def num_programs(axis):
    return int(STATE.grid[axis])


def arange(start, end):
    start, end = int(start), int(end)
    if not _is_power_of_two(end - start):
        raise KernelError(
            f"tl.arange({start}, {end}): the length must be a power of two in Triton. Round the block size up and mask the extra lanes."
        )
    return _wrap(np.arange(start, end, dtype=np.int32))


def zeros(shape, dtype=float32):
    return _wrap(np.zeros(_check_shape(shape, "tl.zeros"), dtype=_np_dtype(dtype)))


def full(shape, value, dtype=float32):
    return _wrap(np.full(_check_shape(shape, "tl.full"), value, dtype=_np_dtype(dtype)))


def zeros_like(x):
    return _wrap(np.zeros_like(np.asarray(x)))


def full_like(x, value):
    return _wrap(np.full_like(np.asarray(x), value))


def _reduce(fn, x, axis, keep_dims):
    return _wrap(fn(np.asarray(x), axis=axis, keepdims=keep_dims))


def sum(x, axis=None, keep_dims=False):
    return _reduce(np.sum, x, axis, keep_dims)


def max(x, axis=None, return_indices=False, keep_dims=False):
    values = _reduce(np.max, x, axis, keep_dims)
    if return_indices:
        return values, argmax(x, axis)
    return values


def min(x, axis=None, return_indices=False, keep_dims=False):
    values = _reduce(np.min, x, axis, keep_dims)
    if return_indices:
        return values, argmin(x, axis)
    return values


def argmax(x, axis=None, keep_dims=False):
    return _wrap(np.argmax(np.asarray(x), axis=axis).astype(np.int32))


def argmin(x, axis=None, keep_dims=False):
    return _wrap(np.argmin(np.asarray(x), axis=axis).astype(np.int32))


def cumsum(x, axis=0):
    return _wrap(np.cumsum(np.asarray(x), axis=axis, dtype=np.asarray(x).dtype))


def dot(a, b, acc=None, **_ignored):
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 2 or b.ndim != 2:
        raise KernelError(f"tl.dot needs two 2D blocks, got shapes {a.shape} and {b.shape}")
    if a.shape[1] != b.shape[0]:
        raise KernelError(f"tl.dot shapes do not line up: {a.shape} and {b.shape}")
    out = np.matmul(a.astype(np.float32), b.astype(np.float32))
    if acc is not None:
        out = out + np.asarray(acc)
    return _wrap(out)


def trans(x, *dims):
    x = np.asarray(x)
    if dims:
        return _wrap(np.transpose(x, dims))
    return _wrap(np.swapaxes(x, -1, -2))


def _unary(fn):
    def wrapped(x):
        return _wrap(fn(np.asarray(x)))
    return wrapped


exp = _unary(np.exp)
exp2 = _unary(np.exp2)
log = _unary(np.log)
log2 = _unary(np.log2)
sqrt = _unary(np.sqrt)
abs = _unary(np.abs)
sin = _unary(np.sin)
cos = _unary(np.cos)
floor = _unary(np.floor)
ceil = _unary(np.ceil)
_erf = np.vectorize(_math.erf, otypes=[np.float32])


def erf(x):
    return _wrap(_erf(np.asarray(x)).astype(np.asarray(x).dtype))


def rsqrt(x):
    x = np.asarray(x)
    return _wrap((1.0 / np.sqrt(x)).astype(x.dtype))


def sigmoid(x):
    x = np.asarray(x)
    return _wrap((1.0 / (1.0 + np.exp(-x))).astype(x.dtype))


def maximum(a, b):
    return _wrap(np.maximum(a, b))


def minimum(a, b):
    return _wrap(np.minimum(a, b))


def where(condition, a, b):
    return _wrap(np.where(condition, a, b))


def clamp(x, min, max):
    return _wrap(np.clip(x, min, max))


def fma(x, y, z):
    return _wrap(np.asarray(x) * y + z)


def cdiv(a, b):
    return -(-a // b)


def expand_dims(x, axis):
    return _wrap(np.expand_dims(np.asarray(x), axis))


def reshape(x, *shape):
    if len(shape) == 1 and not isinstance(shape[0], int):
        shape = tuple(shape[0])
    return _wrap(np.reshape(np.asarray(x), shape))


def broadcast_to(x, *shape):
    if len(shape) == 1 and not isinstance(shape[0], int):
        shape = tuple(shape[0])
    return _wrap(np.broadcast_to(np.asarray(x), shape).copy())


def cast(x, dtype, bitcast=False):
    return _wrap(np.asarray(x).astype(_np_dtype(dtype)))


def static_range(*args):
    return _builtins.range(*args)


range = static_range


def static_assert(condition, message=""):
    if not condition:
        raise KernelError(f"static_assert failed: {message}")


def static_print(*args, **kwargs):
    print(*args, **kwargs)


def device_print(*args, **kwargs):
    print(*args, **kwargs)


class _Math:
    pass


math = _Math()
for _name in ("exp", "exp2", "log", "log2", "sqrt", "rsqrt", "abs", "sin", "cos", "floor", "ceil", "erf", "fma", "maximum", "minimum", "clamp"):
    setattr(math, _name, globals()[_name])
