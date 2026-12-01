import triton
import triton.language as tl


@triton.jit
def online_softmax_kernel(x_ptr, out_ptr, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    running_max = tl.full((1,), -float("inf"), dtype=tl.float32)
    running_sum = tl.zeros((1,), dtype=tl.float32)
    # TODO: first pass, scan the row in blocks and update running_max and running_sum
    # TODO: second pass, scan the row again and store the normalized values


def solve(x, out):
    rows, cols = x.shape
    # TODO: pick a block size smaller than a long row, build the grid and launch online_softmax_kernel
