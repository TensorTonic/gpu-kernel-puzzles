#pragma once
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

struct dim3 {
  unsigned int x, y, z;
  dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1) : x(x_), y(y_), z(z_) {}
};
typedef dim3 uint3;

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __shared__ static

inline thread_local dim3 threadIdx;
inline thread_local dim3 blockIdx;
inline dim3 blockDim;
inline dim3 gridDim;

using std::max;
using std::min;

inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }

namespace tt {

inline char error[512] = "";
inline long launches = 0;
inline long threads_run = 0;
inline std::mutex atomic_mutex;

inline void fail(const char* message) {
  if (error[0] == 0) snprintf(error, sizeof(error), "%s", message);
}

class Barrier {
  std::mutex m;
  std::condition_variable cv;
  int parties;
  int waiting = 0;
  unsigned long generation = 0;

 public:
  explicit Barrier(int n) : parties(n) {}
  void wait() {
    std::unique_lock<std::mutex> lock(m);
    unsigned long g = generation;
    if (++waiting >= parties) {
      waiting = 0;
      ++generation;
      cv.notify_all();
    } else {
      cv.wait(lock, [&] { return g != generation; });
    }
  }
  void drop() {
    std::unique_lock<std::mutex> lock(m);
    --parties;
    if (parties > 0 && waiting >= parties) {
      waiting = 0;
      ++generation;
      cv.notify_all();
    }
  }
};

inline Barrier* barrier = nullptr;

template <typename F>
struct Launch {
  F kernel;
  dim3 grid, block;

  template <typename... Args>
  void operator()(Args... args) {
    size_t per_block = (size_t)block.x * block.y * block.z;
    if (per_block == 0 || grid.x == 0 || grid.y == 0 || grid.z == 0) {
      fail("a kernel was launched with a grid or block size of zero");
      return;
    }
    if (per_block > 1024 || block.x > 1024 || block.y > 1024 || block.z > 64) {
      fail("a block can hold at most 1024 threads (x and y up to 1024, z up to 64)");
      return;
    }
    gridDim = grid;
    blockDim = block;
    ++launches;
    threads_run += (long)(per_block * grid.x * grid.y * grid.z);
    for (unsigned bz = 0; bz < grid.z; ++bz)
      for (unsigned by = 0; by < grid.y; ++by)
        for (unsigned bx = 0; bx < grid.x; ++bx) {
#ifdef TT_THREADED
          Barrier local((int)per_block);
          barrier = &local;
          std::vector<std::thread> pool;
          pool.reserve(per_block);
          for (unsigned tz = 0; tz < block.z; ++tz)
            for (unsigned ty = 0; ty < block.y; ++ty)
              for (unsigned tx = 0; tx < block.x; ++tx)
                pool.emplace_back([=, &local] {
                  blockIdx = dim3(bx, by, bz);
                  threadIdx = dim3(tx, ty, tz);
                  kernel(args...);
                  local.drop();
                });
          for (auto& t : pool) t.join();
          barrier = nullptr;
#else
          blockIdx = dim3(bx, by, bz);
          for (unsigned tz = 0; tz < block.z; ++tz)
            for (unsigned ty = 0; ty < block.y; ++ty)
              for (unsigned tx = 0; tx < block.x; ++tx) {
                threadIdx = dim3(tx, ty, tz);
                kernel(args...);
              }
#endif
        }
  }
};

template <typename F>
Launch<F> launch(F kernel, dim3 grid, dim3 block) {
  return Launch<F>{kernel, grid, block};
}

}

inline void __syncthreads() {
  if (tt::barrier) tt::barrier->wait();
}

#define TT_ATOMIC(T)                                   \
  inline T atomicAdd(T* p, T v) {                      \
    std::lock_guard<std::mutex> l(tt::atomic_mutex);   \
    T old = *p;                                        \
    *p = old + v;                                      \
    return old;                                        \
  }                                                    \
  inline T atomicMax(T* p, T v) {                      \
    std::lock_guard<std::mutex> l(tt::atomic_mutex);   \
    T old = *p;                                        \
    if (v > old) *p = v;                               \
    return old;                                        \
  }                                                    \
  inline T atomicMin(T* p, T v) {                      \
    std::lock_guard<std::mutex> l(tt::atomic_mutex);   \
    T old = *p;                                        \
    if (v < old) *p = v;                               \
    return old;                                        \
  }                                                    \
  inline T atomicExch(T* p, T v) {                     \
    std::lock_guard<std::mutex> l(tt::atomic_mutex);   \
    T old = *p;                                        \
    *p = v;                                            \
    return old;                                        \
  }
TT_ATOMIC(int)
TT_ATOMIC(unsigned int)
TT_ATOMIC(float)
TT_ATOMIC(double)
#undef TT_ATOMIC

typedef int cudaError_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind {
  cudaMemcpyHostToHost,
  cudaMemcpyHostToDevice,
  cudaMemcpyDeviceToHost,
  cudaMemcpyDeviceToDevice
};

template <typename T>
inline cudaError_t cudaMalloc(T** p, size_t bytes) {
  *p = (T*)calloc(1, bytes ? bytes : 1);
  return cudaSuccess;
}
inline cudaError_t cudaFree(void* p) {
  free(p);
  return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind) {
  memcpy(dst, src, bytes);
  return cudaSuccess;
}
inline cudaError_t cudaMemset(void* p, int value, size_t bytes) {
  memset(p, value, bytes);
  return cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }

extern "C" {
const char* tt_last_error() { return tt::error; }
long tt_launches() { return tt::launches; }
long tt_threads() { return tt::threads_run; }
void tt_reset() {
  tt::error[0] = 0;
  tt::launches = 0;
  tt::threads_run = 0;
}
}
