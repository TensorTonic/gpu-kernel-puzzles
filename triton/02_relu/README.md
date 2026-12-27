# 02. ReLU

The kernel applies ReLU to every element, so negative values become zero and everything else passes through unchanged. ReLU follows most linear and convolution layers, which makes it one of the most frequently launched kernels in a network.

## Task
```python
def solve(x, out)
```

`x` and `out` are contiguous float32 tensors with `n` elements each. After `solve` returns, `out[i]` must equal `max(x[i], 0)`.

The launch code and the offsets are given. You write the rest of the kernel body. Each program owns one block of `BLOCK` elements, and lanes past the end of the vector must be masked on the load and on the store.

## What the checker runs
| Case | Why it exists |
| --- | --- |
| n = 1 | A single negative element, which must come out as zero. |
| n = 7 | Zeros, negative zero and values right next to zero. |
| n = 1000 | Shorter than one block, so the tail must be masked. |
| n = 4096 | Four full blocks. |
| n = 5000 | Full blocks followed by a partly used block. |

## Ideas you need
- Each program computes its own offsets from `tl.program_id(0)` and the block size.
- The mask `offsets < n` protects both the load and the store.
- Elementwise math in Triton works on the whole block at once, so there is no loop over lanes.
- `tl.maximum` and `tl.where` both select between two blocks lane by lane.

<details><summary>Hint</summary>

The body needs four lines after the offsets. They build the mask, load the block, take the maximum with zero and store with the same mask.

</details>

## Check it
`python3 check.py triton 02`

## Next
The same kernel is on TensorTonic as [ReLU in Triton](https://www.tensortonic.com/problems/triton-relu?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles), where it is timed on real GPUs. [How to Learn Triton](https://www.tensortonic.com/guides/how-to-learn-triton?utm_source=github&utm_medium=official&utm_campaign=gpu-kernel-puzzles) covers the elementwise pattern used here.
