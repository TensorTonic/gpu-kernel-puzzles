# Triton cheat sheet for the puzzles

This page covers the Triton API the puzzles use. The guide on [how to learn Triton](https://www.tensortonic.com/guides/how-to-learn-triton?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) explains the ideas behind it.

## The shape of a solution

```python
import triton
import triton.language as tl


@triton.jit
def my_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x * 2.0, mask=mask)


def solve(x, out):
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    my_kernel[grid](x, out, n, BLOCK=1024)
```

The checker calls `solve` with PyTorch tensors. One program handles one block of elements, where a CUDA thread handles one element.

## Launching

| Call | Meaning |
| --- | --- |
| `triton.cdiv(a, b)` | Division rounded up, for grid sizes |
| `triton.next_power_of_2(n)` | Smallest power of two that is at least `n` |
| `kernel[(g0,)](...)`, `kernel[(g0, g1)](...)` | Launch a 1D or 2D grid of programs |
| `tl.program_id(axis)`, `tl.num_programs(axis)` | Which program this is and how many there are |
| `BLOCK: tl.constexpr` | A value fixed at compile time, passed as a keyword argument |

## Memory

| Call | Meaning |
| --- | --- |
| `tl.arange(0, BLOCK)` | A block of indices. The length must be a power of two |
| `ptr + offsets` | A block of addresses |
| `tl.load(ptr + offsets, mask=mask, other=0.0)` | Read a block. Masked lanes get `other` |
| `tl.store(ptr + offsets, value, mask=mask)` | Write a block. Masked lanes are skipped |
| `rows[:, None] * stride + cols[None, :]` | A 2D block of addresses |

## Building values

| Call | Meaning |
| --- | --- |
| `tl.zeros((M, N), dtype=tl.float32)`, `tl.full((N,), value, tl.float32)` | New blocks |
| `tl.sum`, `tl.max`, `tl.min`, `tl.argmax`, `tl.argmin` | Reductions, with `axis=` |
| `tl.exp`, `tl.log`, `tl.sqrt`, `tl.rsqrt`, `tl.abs`, `tl.erf`, `tl.sigmoid` | Elementwise math |
| `tl.maximum`, `tl.minimum`, `tl.where`, `tl.clamp` | Elementwise selection |
| `tl.dot(a, b)` | Matrix product of two 2D blocks |
| `tl.trans(x)` | Transpose of a 2D block |
| `x.to(tl.float32)` | Cast |
| `tl.static_range`, `range` | Loops inside a kernel |

## Rules that the test cases enforce

| Rule | Why |
| --- | --- |
| Mask every load and store that can run past the end | Sizes are rarely a multiple of the block |
| Pass `other=` when masked lanes feed a reduction | Masked lanes are undefined without it, and the checker fills them with NaN. Zero is right for a sum, and negative infinity is right for a max |
| Subtract the row max before `tl.exp` | Logits near 1000 overflow otherwise |
| Write every output element | Outputs start as a sentinel, and untouched elements fail |

More practice in a set order is in the [Triton Kernels study plan](https://www.tensortonic.com/study-plans/triton-basics?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles).
