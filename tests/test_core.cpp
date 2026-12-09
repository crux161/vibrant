// SPDX-License-Identifier: Apache-2.0
// Copyright Contributors to the Vibrant Project
// Dependency-free unit tests for vibrant::core (no Vulkan, no GPU required).
#include <cmath>
#include <cstdio>

#include "vibrant/core/codec.hpp"
#include "vibrant/core/frame_header.hpp"
#include "vibrant/core/half.hpp"
#include "vibrant/core/haar.hpp"
#include "vibrant/core/quantize.hpp"

using namespace vibrant::core;

static int g_failures = 0;
#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);         \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)

static void fillSmooth(float* v) {
  for (int z = 0; z < 8; ++z)
    for (int y = 0; y < 8; ++y)
      for (int x = 0; x < 8; ++x) {
        const float fx = x / 7.0f, fy = y / 7.0f, fz = z / 7.0f;
        v[x + 8 * (y + 8 * z)] = 0.2f + 0.8f * std::exp(-3.0f * ((fx - 0.5f) * (fx - 0.5f) +
                                                               (fy - 0.5f) * (fy - 0.5f) +
                                                               (fz - 0.5f) * (fz - 0.5f)));
      }
}

int main() {
  CHECK(sizeof(FrameHeader) == 128);
  CHECK(sizeof(LeafDesc) == 48);

  float orig[512];
  fillSmooth(orig);

  // Haar forward/inverse is an exact round trip.
  float v[512];
  for (int i = 0; i < 512; ++i) v[i] = orig[i];
  haarForward8(v);
  haarInverse8(v);
  for (int i = 0; i < 512; ++i) CHECK(std::fabs(v[i] - orig[i]) < 1e-3f);

  // Q8 quantize/dequantize stays within half a quantization step.
  const auto p = computeQuantParams(orig, 512, 256);
  uint8_t q8[512];
  float dq[512];
  quantizeQ8(orig, q8, 512, p);
  dequantizeQ8(q8, dq, 512, p);
  for (int i = 0; i < 512; ++i) CHECK(std::fabs(dq[i] - orig[i]) <= p.scale * 0.5f + 1e-4f);

  // FP16 pack/unpack matches the source within half precision.
  const auto packed = packBrickFp16(orig);
  CHECK(packed.size() == 256);
  for (int i = 0; i < 256; ++i) {
    const float a = halfToFloat(static_cast<uint16_t>(packed[i] & 0xffffu));
    const float b = halfToFloat(static_cast<uint16_t>(packed[i] >> 16));
    CHECK(std::fabs(a - orig[2 * i]) < 2e-3f);
    CHECK(std::fabs(b - orig[2 * i + 1]) < 2e-3f);
  }

  // HAAR_Q8 full-budget round trip (error dominated by Q8 quantization).
  const auto full = encodeHaarQ8(orig, 4 + 4 * 512);
  float dec[512];
  decodeHaarQ8(full, dec);
  for (int i = 0; i < 512; ++i) CHECK(std::fabs(dec[i] - orig[i]) <= p.scale * 0.5f + 1e-3f);

  // Fixed-rate truncation produces the requested payload size.
  const auto trunc = encodeHaarQ8(orig, 128);
  CHECK(trunc.payload.size() == 128);
  float decT[512];
  decodeHaarQ8(trunc, decT);  // must not crash; quality measured at M3

  if (g_failures) {
    std::printf("%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("all core tests passed\n");
  return 0;
}
