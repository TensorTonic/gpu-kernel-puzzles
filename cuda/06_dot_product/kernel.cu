#include <cuda_runtime.h>

#define THREADS 256

__global__ void block_dot(const float* a, const float* b, float* partial, int n) {
  __shared__ float cache[THREADS];
  int t = threadIdx.x;
  // TODO: put this thread's product a[i] * b[i] into cache[t], using 0 past the end of the arrays
  // TODO: reduce the cache in shared memory until cache[0] holds the block total
  // TODO: let one thread store the block total in partial[blockIdx.x]
}

extern "C" void solve(const float* a, const float* b, float* out, int n) {
  // TODO: choose the grid, allocate one partial per block and launch block_dot
  // TODO: add the partials together and write the result to out[0]
}
