#include <cuda_runtime.h>

#define TILE 16

__global__ void tiled_matmul_kernel(const float* a, const float* b, float* c, int m, int k, int n) {
  __shared__ float tile_a[TILE][TILE];
  __shared__ float tile_b[TILE][TILE];
  // TODO: find the row and column of c that this thread owns
  // TODO: walk over k one tile at a time, and have each thread load one element of a and one of b into the shared tiles
  // TODO: wait for the whole block before reading the tiles, and again before the next load overwrites them
  // TODO: add the tile's partial dot product to a running total, then store the total in c
}

extern "C" void solve(const float* a, const float* b, float* c, int m, int k, int n) {
  // TODO: build a TILE by TILE block and a 2D grid that cover the m by n output, then launch tiled_matmul_kernel
}
