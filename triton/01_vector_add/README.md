# 01. Vector addition

The kernel adds two vectors element by element and writes the result to a third vector. Elementwise addition is the smallest useful Triton kernel, and the same pattern of offsets, a mask, loads and a store sits inside every residual connection and bias add in a network.

## Task
```python
def solve(a, b, out)
```

`a`, `b` and `out` are contiguous float32 tensors with the same number of elements `n`. After `solve` returns, `out[i]` must equal `a[i] + b[i]` for every `i`.

The starter already computes the offsets and launches one program per block of 1024 elements. Its loads and its store touch all 1024 lanes even when the vector ends earlier, and fixing that is the puzzle. Every lane past the end of the vector has to be skipped on both the loads and the store.

## What the checker runs
| Case | Why it exists |
| --- | --- |
| n = 1 | A single element, so 1023 lanes of the only block are past the end. |
| n = 1000 | Shorter than one block, so the block has a tail to mask. |
| n = 4096 | Four full blocks, which pass even without a mask. |
| n = 5000 | Four full blocks and a fifth block that is only partly used. |

## Ideas you need
- A Triton program handles a whole block of elements at once, and `tl.program_id(0)` tells it which block it owns.
- `tl.arange(0, BLOCK)` builds the lane indices, and its length must be a power of two.
- A mask is a block of booleans that says which lanes hold real data.
- `tl.load` and `tl.store` both accept `mask=`, and a masked lane is neither read nor written.
- The grid comes from `triton.cdiv(n, BLOCK)` so that the last partial block still gets a program.

<details><summary>Hint</summary>

The starter computes `mask` and then never uses it. Check which three calls need it.

</details>

## Check it
`python3 check.py triton 01`

## Next
The same kernel is on TensorTonic as [Vector Addition in Triton](https://www.tensortonic.com/problems/triton-vector-addition?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where it is timed on real GPUs. [How to Learn Triton](https://www.tensortonic.com/guides/how-to-learn-triton?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) walks through this kernel line by line.
