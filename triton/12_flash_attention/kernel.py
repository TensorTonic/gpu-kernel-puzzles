import math

import triton
import triton.language as tl


@triton.jit
def flash_attention_kernel(q_ptr, k_ptr, v_ptr, out_ptr, n, d, scale, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    running_max = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    running_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    # TODO: load this program's block of queries
    # TODO: scan the keys and values in blocks, updating running_max, running_sum and acc
    # TODO: divide acc by running_sum and store the block of outputs


def solve(q, k, v, out):
    n, d = q.shape
    scale = 1.0 / math.sqrt(d)
    # TODO: pick BLOCK_M, BLOCK_N and BLOCK_D, build the grid and launch flash_attention_kernel
