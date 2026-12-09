// SPDX-License-Identifier: Apache-2.0
// Copyright Contributors to the Vibrant Project
//
// M1 bring-up: exercises vibrant::core (codec + optional OpenVDB ingest) and vibrant::vk
// (RAW_FP16 brick decode via imageStore into an R16F atlas), then reads the atlas back to
// verify the decode path end-to-end. Headless; no window/swapchain required.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "vibrant/core/codec.hpp"
#include "vibrant/core/frame_header.hpp"
#include "vibrant/core/half.hpp"
#ifdef VIBRANT_HAVE_OPENVDB
#include "vibrant/core/vdb_ingest.hpp"
#endif
#include "vibrant/vk/atlas.hpp"
#include "vibrant/vk/context.hpp"
#include "vibrant/vk/decoder.hpp"

namespace core = vibrant::core;
namespace vk = vibrant::vk;

static void fillSmooth(float* v) {
  for (int z = 0; z < 8; ++z)
    for (int y = 0; y < 8; ++y)
      for (int x = 0; x < 8; ++x) {
        const float fx = x / 7.0f, fy = y / 7.0f, fz = z / 7.0f;
        v[x + 8 * (y + 8 * z)] =
            0.2f + 0.8f * std::exp(-3.0f * ((fx - 0.5f) * (fx - 0.5f) +
                                           (fy - 0.5f) * (fy - 0.5f) +
                                           (fz - 0.5f) * (fz - 0.5f)));
      }
}

int main(int argc, char** argv) {
  float brick[core::kBrickVoxels];
  fillSmooth(brick);

  // --- CPU: deterministic codec ratio (M3 will benchmark vs real .vdb content) ---
  const auto enc = core::encodeHaarQ8(brick, 128);
  std::printf("[core] HAAR_Q8 brick: %d floats (%zu B FP32) -> %zu B  (%.1fx vs dense FP32)\n",
              core::kBrickVoxels, sizeof(brick), enc.payload.size(),
              static_cast<double>(sizeof(brick)) / enc.payload.size());

#ifdef VIBRANT_HAVE_OPENVDB
  try {
    const auto nv = (argc > 1) ? core::ingestVdbToFp16NanoVDB(argv[1])
                               : core::makeSyntheticFp16NanoVDB(64);
    std::printf("[core] FP16 NanoVDB buffer: %zu bytes%s\n", nv.data.size(),
                argc > 1 ? " (from .vdb)" : " (synthetic)");
  } catch (const std::exception& e) {
    std::printf("[core] ingest failed: %s\n", e.what());
  }
#else
  std::printf("[core] OpenVDB ingestion not built\n");
#endif

  // --- GPU: RAW_FP16 decode into the atlas via imageStore, then read back ---
  vk::Context ctx;
  if (!ctx.init()) {
    std::printf("[vk] no Vulkan device available; CPU path OK, skipping GPU decode\n");
    return 0;
  }

  const uint32_t numSlots = 64;
  vk::Atlas atlas;
  if (!atlas.init(ctx, numSlots)) {
    std::printf("[vk] atlas creation failed\n");
    return 1;
  }

  const auto words = core::packBrickFp16(brick);  // 256 uint32 for one brick
  const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  auto compressed = ctx.createBuffer(words.size() * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host);
  auto requests = ctx.createBuffer(4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host);
  auto offsets = ctx.createBuffer(4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host);
  auto readback = ctx.createBuffer(core::kBrickVoxels * 2, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host);
  std::memcpy(compressed.mapped, words.data(), words.size() * 4);
  const uint32_t zero = 0;
  std::memcpy(requests.mapped, &zero, 4);   // brickId 0
  std::memcpy(offsets.mapped, &zero, 4);    // word offset 0

  vk::BrickDecoder decoder;
  if (!decoder.init(ctx, atlas)) {
    std::printf("[vk] decoder init failed\n");
    return 1;
  }

  auto cmd = ctx.beginOneTimeCommands();
  ctx.recordImageBarrier(cmd, atlas.image(), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         0, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  decoder.recordDecode(cmd, compressed, requests, offsets, 1);
  ctx.recordImageBarrier(cmd, atlas.image(), VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
  VkBufferImageCopy region{};
  region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.imageOffset = {0, 0, 0};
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

  int matches = 0;
  const auto* got = static_cast<const uint16_t*>(readback.mapped);
  for (int i = 0; i < core::kBrickVoxels; ++i)
    if (got[i] == core::floatToHalf(brick[i])) ++matches;
  std::printf("[vk] decoded brick read-back: %d/%d voxels match FP16 source\n",
              matches, core::kBrickVoxels);

  decoder.destroy();
  ctx.destroyBuffer(compressed);
  ctx.destroyBuffer(requests);
  ctx.destroyBuffer(offsets);
  ctx.destroyBuffer(readback);
  atlas.destroy();

  return matches == core::kBrickVoxels ? 0 : 1;
}
