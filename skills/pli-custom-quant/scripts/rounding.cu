// SPDX-License-Identifier: Apache-2.0
// The inner loop of rounding.py on a card: each thread rounds one block of weights at every scale that can win, weight after weight, each one told what the errors before it
// have done. `in_torch` in rounding.py is its twin and the reference of the test.
//
//   nvcc -O3 -std=c++17 --shared -Xcompiler -fPIC -arch=all-major rounding.cu -o rounding.so
#include <cstdint>

namespace {

__device__ __forceinline__ float value_of(int code) {
  const int e = code >> 1 & 3, m = code & 1;
  const float size = e ? ldexpf(1.f + 0.5f * m, e - 1) : 0.5f * m;
  return code & 8 ? -size : size;
}

// The nearest code, ties to the even one.
__device__ __forceinline__ int nearest(float units) {
  const float a = fabsf(units);
  const int code = int(a > 0.25f) + int(a >= 0.75f) + int(a > 1.25f) + int(a >= 1.75f) + int(a > 2.5f) + int(a >= 3.5f) + int(a > 5.f);
  return units < 0 && code ? code + 8 : code;
}

template <int Group>
__global__ void blocks(int n, const float* target, const int* which, const float* lower, const float* weight, const float* table, int scales, const int* first, int steps,
                       float scale, uint8_t* codes, int* places, float* values) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float *want = target + size_t(i) * Group, *l = lower + size_t(which[i]) * Group * Group, *d = weight + size_t(which[i]) * Group;
  float best = INFINITY;
  int place = -1, before = -1;
  uint8_t kept[Group], code[Group];
  for (int step = 0; step < steps; ++step) {
    const int at = min(max(first[i] + step, 0), scales - 1);
    if (at == before) continue;
    before = at;
    const float unit = table[at] * scale;
    float felt[Group] = {}, cost = 0;
    for (int k = Group - 1; k >= 0; --k) {
      const float wanted = want[k] + felt[k];
      code[k] = uint8_t(nearest(wanted / unit));
      const float value = value_of(code[k]) * unit, off = wanted - value, error = want[k] - value;
      cost += d[k] * off * off;
      for (int j = 0; j < k; ++j) felt[j] += error * l[k * Group + j];
    }
    if (cost < best) {
      best = cost, place = at;
      for (int k = 0; k < Group; ++k) kept[k] = code[k];
    }
  }
  places[i] = place;  // -1 if no cost was a number: the caller's values are then not numbers either
  for (int k = 0; k < Group; ++k) {
    codes[size_t(i) * Group + k] = kept[k];
    values[size_t(i) * Group + k] = place < 0 ? NAN : value_of(kept[k]) * table[place] * scale;
  }
}

}  // namespace

// Returns the runtime's error number. The work is put on the card's default stream, after what PyTorch has put there.
extern "C" int round_blocks(int card, int group, int n, const float* target, const int* which, const float* lower, const float* weight, const float* table, int scales,
                            const int* first, int steps, float scale, uint8_t* codes, int* places, float* values) {
  if (const cudaError_t e = cudaSetDevice(card)) return e;
  if (group == 16) blocks<16><<<(n + 127) / 128, 128>>>(n, target, which, lower, weight, table, scales, first, steps, scale, codes, places, values);
  else if (group == 32) blocks<32><<<(n + 127) / 128, 128>>>(n, target, which, lower, weight, table, scales, first, steps, scale, codes, places, values);
  else return cudaErrorInvalidValue;
  return cudaGetLastError();
}
