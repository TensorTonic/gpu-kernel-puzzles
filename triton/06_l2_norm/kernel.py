import triton
import triton.language as tl


@triton.jit
def l2_norm_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    # TODO: accumulate the squares of x block by block and store the square root of the total


def solve(x, out):
    n = x.numel()
    # TODO: pick a block size and a grid, then launch l2_norm_kernel
