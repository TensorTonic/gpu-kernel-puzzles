import triton
import triton.language as tl


@triton.jit
def max_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    best = tl.full((BLOCK,), -float("inf"), dtype=tl.float32)
    # TODO: walk over x one block at a time, keep the running max and store it at out_ptr


def solve(x, out):
    n = x.numel()
    # TODO: pick a block size and a grid, then launch max_kernel
