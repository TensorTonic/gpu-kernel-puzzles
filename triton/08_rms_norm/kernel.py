import triton
import triton.language as tl


@triton.jit
def rms_norm_kernel(x_ptr, weight_ptr, out_ptr, cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # TODO: load the row and the weight, divide by the root mean square and store the scaled row


def solve(x, weight, out, eps):
    rows, cols = x.shape
    # TODO: pick a block size that covers one row, build the grid and launch rms_norm_kernel
