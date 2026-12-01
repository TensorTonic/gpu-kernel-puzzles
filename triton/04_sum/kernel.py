import torch
import triton
import triton.language as tl


@triton.jit
def partial_sum_kernel(x_ptr, partial_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # TODO: sum this program's block of x and store it at partial_ptr + pid


@triton.jit
def combine_kernel(partial_ptr, out_ptr, count, BLOCK: tl.constexpr):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    # TODO: add up all count partial sums and store the total at out_ptr


def solve(x, out):
    n = x.numel()
    # TODO: pick a block size, allocate the partial sums and launch both kernels
