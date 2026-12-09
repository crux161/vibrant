// SPDX-License-Identifier: Apache-2.0
// Copyright Contributors to the Vibrant Project
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>

#include "vibrant/vk/atlas.hpp"
#include "vibrant/vk/context.hpp"

namespace vibrant::vk {

// GPU HAAR_Q8 frame decoder: one workgroup per brick, inverse Haar + dequant + imageStore.
// Used by the benchmark to measure decode throughput (ms/frame, bricks/ms).
class HaarDecoder {
public:
  bool init(Context& ctx, Atlas& atlas);
  void destroy();

  // Atlas must be in VK_IMAGE_LAYOUT_GENERAL. Binds, pushes constants, dispatches numBricks.
  void recordDecode(VkCommandBuffer cmd, const Buffer& compressed, const Buffer& offsets,
                    const Buffer& quant, const Buffer& requests, uint32_t numBricks);

private:
  Context* ctx_ = nullptr;
  Atlas* atlas_ = nullptr;
  VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
  VkPipelineLayout pl_ = VK_NULL_HANDLE;
  VkPipeline pipe_ = VK_NULL_HANDLE;
  VkDescriptorPool pool_ = VK_NULL_HANDLE;
  VkDescriptorSet set_ = VK_NULL_HANDLE;
};

}  // namespace vibrant::vk
