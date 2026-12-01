import triton
import triton.language as tl


@triton.jit
def linear_relu_kernel(x_ptr, w_ptr, bias_ptr, out_ptr, M, K, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # TODO: accumulate x @ w for this tile, add the bias, apply ReLU and store once


def solve(x, w, bias, out):
    M, K = x.shape
    N = w.shape[1]
    # TODO: pick the three block sizes, build a 2D grid and launch linear_relu_kernel
