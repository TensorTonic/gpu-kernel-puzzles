import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # TODO: load the whole row in one block, compute a stable softmax and store it


def solve(x, out):
    rows, cols = x.shape
    # TODO: pick a block size that covers one row, build the grid and launch softmax_kernel
