// SPDX-License-Identifier: Apache-2.0
// Copyright Contributors to the Vibrant Project
//
// HAAR_Q8 benchmark (DESIGN.md §4.5). Per frame it reports:
//   active leaf count + sparsity %, compression ratio vs dense FP32 / sparse FP32 VDB /
//   sparse FP16 NanoVDB, reconstruction PSNR/RMSE/max-abs at 64 B and 128 B fixed-rate
//   bricks, and GPU decode time (ms/frame, bricks/ms) via timestamp queries.
//
// Usage: vibrant_benchmark <file.vdb | dir_of_vdb> [csvOut] [--frames N] [--no-gpu]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include <openvdb/openvdb.h>
#include <nanovdb/NanoVDB.h>
#include <nanovdb/tools/CreateNanoGrid.h>

#include "vibrant/core/codec.hpp"
#include "vibrant/core/frame_header.hpp"
#include "vibrant/core/half.hpp"
#include "vibrant/vk/atlas.hpp"
#include "vibrant/vk/context.hpp"
#include "vibrant/vk/haar_decoder.hpp"

namespace core = vibrant::core;
namespace vk = vibrant::vk;
namespace fs = std::filesystem;

namespace {

struct Row {
  std::string frame;
  uint64_t activeVoxels = 0, domainVoxels = 0, activeLeaves = 0;
  double sparsity = 0;
  uint64_t denseFp32 = 0, sparseVdb = 0, sparseFp16 = 0;
  uint64_t comp64 = 0, comp128 = 0;
  double psnr64 = 0, rmse64 = 0, max64 = 0;
  double psnr128 = 0, rmse128 = 0, max128 = 0;
  double gpuMs64 = -1, gpuMs128 = -1;
};

openvdb::FloatGrid::Ptr loadDensity(const std::string& path) {
  openvdb::io::File file(path);
  file.open();
  openvdb::GridBase::Ptr chosen;
  openvdb::GridBase::Ptr firstFloat;
  for (auto it = file.beginName(); it != file.endName(); ++it) {
    auto g = file.readGrid(*it);
    if (!g || !g->isType<openvdb::FloatGrid>()) continue;
    if (!firstFloat) firstFloat = g;
    if (*it == "density") { chosen = g; break; }
  }
  file.close();
  if (!chosen) chosen = firstFloat;
  if (!chosen) throw std::runtime_error("no FloatGrid in " + path);
  return openvdb::gridPtrCast<openvdb::FloatGrid>(chosen);
}

// Extract every active leaf as a full 8^3 brick (inactive voxels = background).
std::vector<float> extractBricks(const openvdb::FloatGrid& g, uint64_t& activeLeaves) {
  std::vector<float> values;
  activeLeaves = 0;
  for (auto it = g.tree().cbeginLeaf(); it; ++it) {
    if (it->onVoxelCount() == 0) continue;
    ++activeLeaves;
    for (int i = 0; i < core::kBrickVoxels; ++i) values.push_back(it->getValueUnsafe(i));
  }
  return values;
}

uint64_t sparseVdbBytes(const openvdb::FloatGrid::Ptr& grid) {
  const auto tmp = (fs::temp_directory_path() / "vibrant_bench_density.vdb").string();
  openvdb::GridCPtrVec vec;
  vec.push_back(grid);
  openvdb::io::File(tmp).write(vec);
  const auto sz = fs::file_size(tmp);
  fs::remove(tmp);
  return sz;
}

struct Err { double psnr, rmse, max; };

Err reconstructionError(const std::vector<float>& values, uint64_t n,
                        const std::vector<core::EncodedBrick>& encs, float peak) {
  double sumSq = 0, maxErr = 0;
  uint64_t count = 0;
  float dec[core::kBrickVoxels];
  for (uint64_t b = 0; b < n; ++b) {
    core::decodeHaarQ8(encs[b], dec);
    const float* orig = values.data() + b * core::kBrickVoxels;
    for (int i = 0; i < core::kBrickVoxels; ++i) {
      const double e = std::fabs(static_cast<double>(dec[i]) - orig[i]);
      sumSq += e * e;
      maxErr = std::max(maxErr, e);
      ++count;
    }
  }
  const double mse = count ? sumSq / static_cast<double>(count) : 0.0;
  const double rmse = std::sqrt(mse);
  const double psnr = (mse > 0 && peak > 0) ? 20.0 * std::log10(peak / rmse) : 999.0;
  return {psnr, rmse, maxErr};
}

double gpuDecodeMs(vk::Context& ctx, float timestampPeriod,
                   const std::vector<core::EncodedBrick>& encs, uint32_t budget) {
  const uint32_t n = static_cast<uint32_t>(encs.size());
  if (n == 0) return 0.0;
  const uint32_t wordsPerBrick = budget / 4;

  std::vector<uint32_t> words;
  words.reserve(static_cast<size_t>(n) * wordsPerBrick);
  std::vector<uint32_t> offsets(n), requests(n);
  std::vector<float> quant(static_cast<size_t>(n) * 2);
  for (uint32_t b = 0; b < n; ++b) {
    offsets[b] = b * wordsPerBrick;
    requests[b] = b;
    quant[2 * b] = encs[b].quant.min;
    quant[2 * b + 1] = encs[b].quant.scale;
    const auto* pw = reinterpret_cast<const uint32_t*>(encs[b].payload.data());
    words.insert(words.end(), pw, pw + wordsPerBrick);
  }

  vk::Atlas atlas;
  if (!atlas.init(ctx, n)) return -1;
  const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  auto compBuf = ctx.createBuffer(words.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host);
  auto offBuf = ctx.createBuffer(offsets.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host);
  auto quantBuf = ctx.createBuffer(quant.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host);
  auto reqBuf = ctx.createBuffer(requests.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host);
  std::memcpy(compBuf.mapped, words.data(), words.size() * 4);
  std::memcpy(offBuf.mapped, offsets.data(), offsets.size() * 4);
  std::memcpy(quantBuf.mapped, quant.data(), quant.size() * 4);
  std::memcpy(reqBuf.mapped, requests.data(), requests.size() * 4);

  vk::HaarDecoder dec;
  if (!dec.init(ctx, atlas)) return -1;

  // MoltenVK timestamp queries read 0 on this device, so time submit+wait (GPU execution
  // + sync) with a wall clock and take the min over K repeated full-frame decodes.
  (void)timestampPeriod;
  constexpr int K = 5;
  double bestMs = 1e30;
  for (int k = 0; k < K; ++k) {
    auto cmd = ctx.beginOneTimeCommands();
    if (k == 0)
      ctx.recordImageBarrier(cmd, atlas.image(), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                             0, VK_ACCESS_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    dec.recordDecode(cmd, compBuf, offBuf, quantBuf, reqBuf, n);
    const auto t0 = std::chrono::steady_clock::now();
    ctx.endOneTimeCommands(cmd);
    const auto t1 = std::chrono::steady_clock::now();
    bestMs = std::min(bestMs, std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  const double ms = bestMs;

  dec.destroy();
  ctx.destroyBuffer(compBuf);
  ctx.destroyBuffer(offBuf);
  ctx.destroyBuffer(quantBuf);
  ctx.destroyBuffer(reqBuf);
  atlas.destroy();
  return ms;
}

// One-time correctness check: GPU HAAR decode of a single brick must match CPU decode.
bool verifyGpuHaar(vk::Context& ctx) {
  float brick[core::kBrickVoxels];
  for (int z = 0; z < 8; ++z)
    for (int y = 0; y < 8; ++y)
      for (int x = 0; x < 8; ++x) {
        const float fx = x / 7.0f, fy = y / 7.0f, fz = z / 7.0f;
        brick[x + 8 * (y + 8 * z)] = 0.2f + 0.8f * std::exp(-3.0f * ((fx - .5f) * (fx - .5f) +
                                                                   (fy - .5f) * (fy - .5f) +
                                                                   (fz - .5f) * (fz - .5f)));
      }
  const auto enc = core::encodeHaarQ8(brick, 128);
  float cpuDec[core::kBrickVoxels];
  core::decodeHaarQ8(enc, cpuDec);

  std::vector<uint32_t> words(32);
  std::memcpy(words.data(), enc.payload.data(), 128);
  const uint32_t off = 0, req = 0;
  const float quant[2] = {enc.quant.min, enc.quant.scale};

  vk::Atlas atlas;
  if (!atlas.init(ctx, 1)) return false;
  const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  auto compBuf = ctx.createBuffer(128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host);
  auto offBuf = ctx.createBuffer(4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host);
  auto quantBuf = ctx.createBuffer(8, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host);
  auto reqBuf = ctx.createBuffer(4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host);
  auto readback = ctx.createBuffer(core::kBrickVoxels * 2, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host);
  std::memcpy(compBuf.mapped, words.data(), 128);
  std::memcpy(offBuf.mapped, &off, 4);
  std::memcpy(quantBuf.mapped, quant, 8);
  std::memcpy(reqBuf.mapped, &req, 4);

  vk::HaarDecoder dec;
  if (!dec.init(ctx, atlas)) return false;
  auto cmd = ctx.beginOneTimeCommands();
  ctx.recordImageBarrier(cmd, atlas.image(), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         0, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  dec.recordDecode(cmd, compBuf, offBuf, quantBuf, reqBuf, 1);
  ctx.recordImageBarrier(cmd, atlas.image(), VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
  VkBufferImageCopy region{};
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.imageExtent = {8, 8, 8};
  region.bufferRowLength = 8;
  region.bufferImageHeight = 8;
  vkCmdCopyImageToBuffer(cmd, atlas.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         readback.handle, 1, &region);
  VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                       0, 1, &mb, 0, nullptr, 0, nullptr);
  ctx.endOneTimeCommands(cmd);

  // GPU and CPU inverse Haar differ only by FP32 rounding/FMA, which can flip a half
  // rounding at a boundary. Compare within ~1 half-ULP rather than exact bit equality.
  int matches = 0;
  double maxDiff = 0;
  const auto* got = static_cast<const uint16_t*>(readback.mapped);
  for (int i = 0; i < core::kBrickVoxels; ++i) {
    const double d = std::fabs(static_cast<double>(core::halfToFloat(got[i])) - cpuDec[i]);
    maxDiff = std::max(maxDiff, d);
    if (d <= 2e-3) ++matches;
  }

  dec.destroy();
  ctx.destroyBuffer(compBuf);
  ctx.destroyBuffer(offBuf);
  ctx.destroyBuffer(quantBuf);
  ctx.destroyBuffer(reqBuf);
  ctx.destroyBuffer(readback);
  atlas.destroy();
  std::printf("[gpu] HAAR decode verify: %d/%d within 2e-3 (maxDiff=%.2e)\n",
              matches, core::kBrickVoxels, maxDiff);
  return matches == core::kBrickVoxels;
}

Row benchmarkFrame(vk::Context* ctx, float timestampPeriod, const std::string& path, bool gpu) {
  Row r;
  r.frame = fs::path(path).filename().string();
  auto grid = loadDensity(path);

  r.activeVoxels = grid->activeVoxelCount();
  const auto bbox = grid->evalActiveVoxelBoundingBox();
  r.domainVoxels = bbox.volume();
  r.sparsity = r.domainVoxels ? 100.0 * (1.0 - static_cast<double>(r.activeVoxels) / r.domainVoxels) : 0.0;

  uint64_t n = 0;
  const auto values = extractBricks(*grid, n);
  r.activeLeaves = n;

  float peak = 0;
  for (float v : values) peak = std::max(peak, v);

  r.denseFp32 = r.domainVoxels * 4;
  r.sparseVdb = sparseVdbBytes(grid);
  auto handle = nanovdb::tools::createNanoGrid<openvdb::FloatGrid, nanovdb::Fp16>(*grid);
  r.sparseFp16 = handle.buffer().size();

  for (uint32_t budget : {64u, 128u}) {
    std::vector<core::EncodedBrick> encs(n);
    for (uint64_t b = 0; b < n; ++b)
      encs[b] = core::encodeHaarQ8(values.data() + b * core::kBrickVoxels, static_cast<int>(budget));
    const Err e = reconstructionError(values, n, encs, peak);
    const uint64_t comp = n * (budget + 8);  // payload + per-leaf min/scale (8 B)
    double ms = -1;
    if (gpu && ctx) ms = gpuDecodeMs(*ctx, timestampPeriod, encs, budget);
    if (budget == 64) {
      r.comp64 = comp; r.psnr64 = e.psnr; r.rmse64 = e.rmse; r.max64 = e.max; r.gpuMs64 = ms;
    } else {
      r.comp128 = comp; r.psnr128 = e.psnr; r.rmse128 = e.rmse; r.max128 = e.max; r.gpuMs128 = ms;
    }
  }
  return r;
}

double ratio(uint64_t base, uint64_t comp) { return comp ? static_cast<double>(base) / comp : 0.0; }

void printRow(const Row& r) {
  std::printf("%-28s leaves=%7llu sparsity=%6.2f%% | xDense %6.1f/%6.1f  xVDB %5.1f/%5.1f  xFP16 %5.1f/%5.1f | "
              "PSNR %5.1f/%5.1f dB  GPU %6.3f/%6.3f ms\n",
              r.frame.c_str(), (unsigned long long)r.activeLeaves, r.sparsity,
              ratio(r.denseFp32, r.comp64), ratio(r.denseFp32, r.comp128),
              ratio(r.sparseVdb, r.comp64), ratio(r.sparseVdb, r.comp128),
              ratio(r.sparseFp16, r.comp64), ratio(r.sparseFp16, r.comp128),
              r.psnr64, r.psnr128, r.gpuMs64, r.gpuMs128);
}

void writeCsv(const std::string& path, const std::vector<Row>& rows) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return;
  std::fprintf(f, "frame,activeVoxels,domainVoxels,activeLeaves,sparsityPct,denseFp32B,sparseVdbB,"
                  "sparseFp16B,comp64B,comp128B,ratioDense64,ratioDense128,ratioVdb64,ratioVdb128,"
                  "ratioFp16_64,ratioFp16_128,psnr64,rmse64,maxErr64,psnr128,rmse128,maxErr128,"
                  "gpuMs64,gpuMs128,bricksPerMs64,bricksPerMs128\n");
  for (const auto& r : rows) {
    std::fprintf(f, "%s,%llu,%llu,%llu,%.4f,%llu,%llu,%llu,%llu,%llu,"
                    "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.6f,%.6f,%.3f,%.6f,%.6f,%.4f,%.4f,%.2f,%.2f\n",
                 r.frame.c_str(), (unsigned long long)r.activeVoxels, (unsigned long long)r.domainVoxels,
                 (unsigned long long)r.activeLeaves, r.sparsity,
                 (unsigned long long)r.denseFp32, (unsigned long long)r.sparseVdb, (unsigned long long)r.sparseFp16,
                 (unsigned long long)r.comp64, (unsigned long long)r.comp128,
                 ratio(r.denseFp32, r.comp64), ratio(r.denseFp32, r.comp128),
                 ratio(r.sparseVdb, r.comp64), ratio(r.sparseVdb, r.comp128),
                 ratio(r.sparseFp16, r.comp64), ratio(r.sparseFp16, r.comp128),
                 r.psnr64, r.rmse64, r.max64, r.psnr128, r.rmse128, r.max128,
                 r.gpuMs64, r.gpuMs128,
                 r.gpuMs64 > 0 ? r.activeLeaves / r.gpuMs64 : 0.0,
                 r.gpuMs128 > 0 ? r.activeLeaves / r.gpuMs128 : 0.0);
  }
  std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: vibrant_benchmark <file.vdb|dir> [csvOut] [--frames N] [--no-gpu]\n");
    return 2;
  }
  std::string input = argv[1];
  std::string csvOut = "benchmark.csv";
  int maxFrames = -1;
  bool gpu = true;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--frames" && i + 1 < argc) maxFrames = std::atoi(argv[++i]);
    else if (a == "--no-gpu") gpu = false;
    else if (a.rfind("--", 0) != 0) csvOut = a;
  }

  std::vector<std::string> paths;
  if (fs::is_directory(input)) {
    for (const auto& e : fs::directory_iterator(input))
      if (e.path().extension() == ".vdb") paths.push_back(e.path().string());
    std::sort(paths.begin(), paths.end());
  } else {
    paths.push_back(input);
  }
  if (maxFrames > 0 && static_cast<int>(paths.size()) > maxFrames) paths.resize(maxFrames);

  openvdb::initialize();

  vk::Context ctx;
  float timestampPeriod = 0;
  bool haveGpu = false;
  if (gpu && ctx.init()) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(ctx.physical(), &props);
    timestampPeriod = props.limits.timestampPeriod;
    haveGpu = true;
    std::printf("[gpu] device=%s timestampPeriod=%.3f ns\n", props.deviceName, timestampPeriod);
    if (!verifyGpuHaar(ctx)) {
      std::fprintf(stderr, "[gpu] HAAR decode verification FAILED; aborting\n");
      return 1;
    }
  } else {
    std::printf("[gpu] disabled/unavailable; CPU metrics only\n");
  }

  std::vector<Row> rows;
  rows.reserve(paths.size());
  for (size_t i = 0; i < paths.size(); ++i) {
    try {
      Row r = benchmarkFrame(haveGpu ? &ctx : nullptr, timestampPeriod, paths[i], haveGpu);
      printRow(r);
      rows.push_back(std::move(r));
    } catch (const std::exception& e) {
      std::fprintf(stderr, "skip %s: %s\n", paths[i].c_str(), e.what());
    }
  }

  writeCsv(csvOut, rows);
  std::printf("\n[csv] %zu frames -> %s\n", rows.size(), csvOut.c_str());

  if (!rows.empty()) {
    auto mean = [&](auto member) {
      double s = 0; for (const auto& r : rows) s += r.*member; return s / rows.size();
    };
    std::printf("\n=== SUMMARY (%zu frames) ===\n", rows.size());
    std::printf("activeLeaves mean=%.0f  sparsity mean=%.2f%%\n", mean(&Row::activeLeaves), mean(&Row::sparsity));
    std::printf("ratio vs denseFP32  64B=%.1fx 128B=%.1fx\n",
                mean(&Row::denseFp32) / mean(&Row::comp64), mean(&Row::denseFp32) / mean(&Row::comp128));
    std::printf("ratio vs sparseVDB  64B=%.1fx 128B=%.1fx\n",
                mean(&Row::sparseVdb) / mean(&Row::comp64), mean(&Row::sparseVdb) / mean(&Row::comp128));
    std::printf("ratio vs sparseFP16 64B=%.1fx 128B=%.1fx\n",
                mean(&Row::sparseFp16) / mean(&Row::comp64), mean(&Row::sparseFp16) / mean(&Row::comp128));
    std::printf("PSNR 64B=%.1f dB 128B=%.1f dB | RMSE 64B=%.4f 128B=%.4f\n",
                mean(&Row::psnr64), mean(&Row::psnr128), mean(&Row::rmse64), mean(&Row::rmse128));
    if (haveGpu) {
      const double m64 = mean(&Row::gpuMs64), m128 = mean(&Row::gpuMs128);
      std::printf("GPU decode 64B=%.3f ms/frame (%.0f bricks/ms)  128B=%.3f ms/frame (%.0f bricks/ms)\n",
                  m64, mean(&Row::activeLeaves) / m64, m128, mean(&Row::activeLeaves) / m128);
    }
  }
  return 0;
}
