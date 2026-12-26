/*
 * Copyright (C) 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "bufferinfo/BufferInfo.h"
#include "compositor/LayerData.h"
#include "drm/DrmFbImporter.h"
#include "utils/fd.h"

namespace android::drm_hwcomposer {

class DrmDevice;

// Converts and scales YUV layers to XRGB with a V4L2 memory-to-memory device,
// for display controllers whose planes only scan out unscaled RGB.
class VideoConverter {
 public:
  static auto Create(DrmDevice &drm, const std::string &device,
                     std::pair<uint32_t, uint32_t> canvas)
      -> std::unique_ptr<VideoConverter>;
  ~VideoConverter();
  VideoConverter(const VideoConverter &) = delete;
  auto operator=(const VideoConverter &) = delete;

  static auto IsSupported(const LayerData &layer,
                          std::pair<uint32_t, uint32_t> canvas) -> bool;

  // Picks the output buffer for |layer| and returns the layer to scan out in
  // its place, or nullopt if the device refused this format or size before.
  // |serial| changes with every new source buffer.
  auto Prepare(const LayerData &layer, uint64_t serial)
      -> std::optional<LayerData>;
  // Starts filling the prepared buffer, unless it already holds the frame.
  auto Start() -> bool;
  auto Wait() -> bool;
  // The prepared buffer has been handed to the display.
  void OnPresented();
  // The prepared layer was refused, but others can still be converted.
  auto IsRefused() const -> bool;

 private:
  static constexpr size_t kNumOutputs = 3;
  static constexpr uint32_t kNumInputs = 32;

  struct Job {
    uint64_t serial = 0;
    IRect crop{};
    int32_t width = 0;
    int32_t height = 0;
    auto operator==(const Job &rhs) const -> bool {
      return serial == rhs.serial && crop == rhs.crop && width == rhs.width &&
             height == rhs.height;
    }
    auto SameRects(const Job &rhs) const -> bool {
      return crop == rhs.crop && width == rhs.width && height == rhs.height;
    }
  };

  struct Output {
    UniqueFd fd = MakeUniqueFd(-1);
    BufferInfo bi{};
    std::shared_ptr<DrmFbIdHandle> fb;
    std::optional<Job> content;
    uint64_t presented = 0;
  };

  struct Source {
    uint32_t format = 0;
    uint32_t stride = 0;
    uint32_t height = 0;
    BufferColorEncoding encoding{};
    BufferSampleRange range{};
    auto operator==(const Source &rhs) const -> bool {
      return format == rhs.format && stride == rhs.stride &&
             height == rhs.height && encoding == rhs.encoding &&
             range == rhs.range;
    }
  };

  VideoConverter(UniqueFd fd, std::pair<uint32_t, uint32_t> canvas);
  static auto GetSource(const LayerData &layer) -> Source;
  auto AllocateOutputs(DrmDevice &drm) -> bool;
  auto Configure(const Source &source) -> bool;
  auto SetRects(const Job &job) -> bool;
  auto InputIndex(int fd) -> uint32_t;
  void StopStreaming();

  UniqueFd fd_;
  const uint32_t canvas_width_;
  const uint32_t canvas_height_;
  std::array<Output, kNumOutputs> outputs_;
  std::array<uint64_t, kNumInputs> input_inodes_{};
  uint32_t next_input_ = 0;

  std::optional<Source> source_;
  std::optional<Job> rects_;
  std::optional<std::pair<Source, Job>> refused_;
  bool streaming_ = false;

  std::optional<LayerData> layer_;
  std::optional<Job> job_;
  size_t current_ = 0;
  bool running_ = false;
  uint64_t present_count_ = 0;
};

}  // namespace android::drm_hwcomposer
