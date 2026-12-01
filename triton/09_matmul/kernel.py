import triton
import triton.language as tl


@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, K, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # TODO: find this program's tile of c, loop over K in blocks with tl.dot and store the tile


def solve(a, b, c):
    M, K = a.shape
    N = b.shape[1]
    # TODO: pick the three block sizes, build a 2D grid and launch matmul_kernel
