/*
 * Copyright (C) 2020 The Android Open Source Project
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

#include "GenericCompositionPlanner.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

#include "compositor/CompositionPlanner.h"
#include "compositor/FlatteningController.h"
#include "compositor/ICompositorDisplay.h"
#include "compositor/LayerData.h"
#include "compositor/LayerToPlaneJoiningPlan.h"
#include "drm/CommitStatus.h"
#include "drm/DrmPlane.h"
#include "hwc/HwcLayer.h"
#include "utils/log.h"
#include "utils/properties.h"

namespace android::drm_hwcomposer {

namespace {

// Sampling YUV and converting its colors costs the GPU far more than a blend.
constexpr uint32_t kVideoPixOpCost = 4;

const HwcLayer* GetCursorLayer(const std::vector<const HwcLayer*>& layers) {
  auto it = std::find_if(layers.begin(), layers.end(),
                         [&](auto* layer) -> bool {
                           return layer->GetSfType() ==
                                  CompositionType::kCursor;
                         });
  if (it == layers.end()) {
    return nullptr;
  }
  return *it;
}

}  // namespace

auto GenericCompositionPlanner::ValidateDisplay(
    const ICompositorDisplay* display) -> ValidationResult {
  const auto layers = display->GetOrderLayersByZPos();

  const FlatteningController* flatcon = display->GetFlatCon();
  if (flatcon != nullptr && flatcon->ShouldFlatten()) {
    return {.composition = GetFlattenedComposition(layers,
                                                   FlattenReason::kStaticScene),
            .short_circuited = false};
  }

  if (display->CtmByGpu()) {
    return {.composition = GetFlattenedComposition(layers, FlattenReason::
                                                               kCtmWithOffset),
            .short_circuited = false};
  }

  if (CompositionPlanner::LayersUseDifferentColorspaces(layers) &&
      !display->UseColorPipeline()) {
    return {.composition = GetFlattenedComposition(
                layers, FlattenReason::kNoPerPlaneColorspaceSupport),
            .short_circuited = false};
  }

  bool use_cursor_plane = false;
  const auto* cursor_layer = GetCursorLayer(layers);
  const auto cursor_plane = display->GetCursorPlane();
  if (cursor_layer != nullptr && cursor_plane != nullptr &&
      !IsClientLayer(display, cursor_layer) &&
      cursor_plane->Get()->IsValidForLayer(&cursor_layer->GetLayerData()) &&
      // TODO: Add a check for cursor plane color transform support.
      !display->CursorPlaneNeedsColorPipeline(*cursor_layer)) {
    // Create and test a composition using only cursor plane and all other
    // layers client-composited to infer whether the cursor plane can be used.
    ValidatedComposition cursor_composition{
        .composition_types = GetCompositionTypes(layers, 0, layers.size() - 1,
                                                 /*use_cursor_plane=*/true)};
    use_cursor_plane = display->TestComposition(cursor_composition).success;
  }

  size_t client_start = 0;
  size_t client_size = 0;
  ValidatedComposition validated_composition{};
  CommitStatus commit_status;

  // Populates and tests |validated_composition|, returning whether it
  // succeeded.
  auto validate_and_test = [&]() -> bool {
    validated_composition
        .composition_types = GetCompositionTypes(layers, client_start,
                                                 client_size, use_cursor_plane);

    bool testing_needed = client_start != 0 || client_size != layers.size();
    if (testing_needed) {
      commit_status = display->TestComposition(validated_composition);
      return commit_status.success;
    }

    // Reset the plan in case it was set during a previous test.
    validated_composition.composition_plan.reset();

    return true;
  };

  // Initial composition attempt.
  std::tie(client_start, client_size) = GetClientLayers(display, layers,
                                                        use_cursor_plane);
  bool success = validate_and_test();

  // Cursor fallback: convert all non-cursor layers to client composition and
  // reattempt. (Cursor layer is preserved as _either_ cursor _or_ device
  // composited.)
  if (!success && cursor_layer != nullptr) {
    if (layers.back()->GetSfType() != CompositionType::kCursor) {
      ALOGE("Cursor layer was not found at highest z-order");
      // Continue to next fallback.
    } else {
      client_start = 0;
      client_size = layers.size() - 1;
      success = validate_and_test();
    }
  }

  // Final fallback: convert all layers to client composition.
  if (!success) {
    validated_composition = GetFlattenedComposition(layers,
                                                    FlattenReason::
                                                        kValidateFailed);
    validated_composition.error_code = commit_status.error_code;
  }

  if (use_cursor_plane) {
    validated_composition.cursor_plane_validated = success;
  }

  return {.composition = std::move(validated_composition),
          .short_circuited = false};
}

std::tuple<size_t, size_t> GenericCompositionPlanner::GetClientLayers(
    const ICompositorDisplay* display,
    const std::vector<const HwcLayer*>& layers, bool use_cursor_plane) {
  size_t client_start = 0;
  size_t client_size = 0;

  for (size_t z_order = 0; z_order < layers.size(); ++z_order) {
    if (IsClientLayer(display, layers[z_order])) {
      if (client_size == 0) {
        client_start = z_order;
      }
      client_size = (z_order - client_start) + 1;
    }
  }

  std::tie(client_start, client_size) = GetExtraClientRange(display, layers,
                                                            client_start,
                                                            client_size,
                                                            use_cursor_plane);
  return LimitLinePixels(display, layers, client_start, client_size,
                         use_cursor_plane);
}

bool GenericCompositionPlanner::IsClientLayer(const ICompositorDisplay* display,
                                              const HwcLayer* layer) {
  return !HardwareSupportsLayerType(layer->GetSfType()) ||
         !layer->IsLayerUsableAsDevice() || display->CtmByGpu() ||
         !display->HasPlaneForLayer(*layer) ||
         (layer->GetLayerData().pi.RequireScalingOrPhasing() &&
          display->ForcedScalingWithGpu());
}

bool GenericCompositionPlanner::HardwareSupportsLayerType(
    CompositionType comp_type) {
  return comp_type == CompositionType::kDevice ||
         comp_type == CompositionType::kCursor;
}

uint32_t GenericCompositionPlanner::CalcPixOps(
    const std::vector<const HwcLayer*>& layers, size_t first_z, size_t size) {
  uint32_t pixops = 0;
  ALOGE_IF(first_z + size > layers.size(),
           "CalcPixOps provided range outside of layers");
  for (size_t z_order = first_z;
       z_order < std::min(first_z + size, layers.size()); ++z_order) {
    pixops += layers[z_order]->GetPixOps() *
              (layers[z_order]->IsConverted() ? kVideoPixOpCost : 1);
  }
  return pixops;
}

auto GenericCompositionPlanner::GetCompositionTypes(
    const std::vector<const HwcLayer*>& layers, size_t client_first_z,
    size_t client_size, bool use_cursor_plane) -> CompositionTypeMap {
  CompositionTypeMap composition_types;
  for (size_t z_order = 0; z_order < layers.size(); ++z_order) {
    if (z_order >= client_first_z && z_order < client_first_z + client_size) {
      composition_types[layers[z_order]] = CompositionType::kClient;
    } else if (use_cursor_plane &&
               layers[z_order]->GetSfType() == CompositionType::kCursor) {
      composition_types[layers[z_order]] = CompositionType::kCursor;
    } else {
      composition_types[layers[z_order]] = CompositionType::kDevice;
    }
  }
  return composition_types;
}

std::tuple<size_t, size_t> GenericCompositionPlanner::GetExtraClientRange(
    const ICompositorDisplay* display,
    const std::vector<const HwcLayer*>& layers, size_t client_start,
    size_t client_size, bool use_cursor_plane) {
  size_t avail_planes = display->GetNumAvailablePlanes();
  size_t layers_size = layers.size();

  // Cursor plane is not counted among |avail_planes|, so the cursor layer
  // shouldn't be counted in |layers_size|.
  if (use_cursor_plane) {
    ALOGE_IF(layers.empty() ||
                 layers.back()->GetSfType() != CompositionType::kCursor,
             "Cursor layer was not found at highest z-order");
    --layers_size;
  }

  // If there are more layers than planes, save one plane for client composited
  // layers.
  if (avail_planes < layers_size) {
    avail_planes--;
  }

  // If the cursor plane isn't being used, and the cursor layer isn't already
  // in the client range, reserve a plane for it to be device composited.
  if (!use_cursor_plane && avail_planes > 0 && layers_size > 0 &&
      client_start + client_size < layers_size &&
      layers.back()->GetSfType() == CompositionType::kCursor) {
    avail_planes--;
    layers_size--;
  }

  ALOGE_IF(client_start + client_size > layers.size(),
           "GetExtraClientRange provided client range outside of layers");
  // If extra layers need to be added to the client range, prepare to perform a
  // sliding window search.
  if (layers_size - client_size > avail_planes) {
    const size_t extra_client = (layers_size - client_size) - avail_planes;
    size_t start = 0;
    size_t steps = 0;
    if (client_size != 0) {
      // There are already client layers present, so the window needs to
      // encompass them. Determine the maximum offsets of the ensuing search.
      const size_t prepend = std::min(client_start, extra_client);
      const size_t append = std::min(layers_size - (client_start + client_size),
                                     extra_client);
      start = client_start - prepend;
      client_size += extra_client;
      steps = 1 + std::min(std::min(append, prepend),
                           layers_size - (start + client_size));
    } else {
      // There are no other client layers present, so the window may search the
      // entire range.
      client_size = extra_client;
      steps = 1 + layers_size - extra_client;
    }

    // Use a sliding window to determine the client range that results in the
    // fewest GPU pixops.
    uint32_t gpu_pixops = UINT32_MAX;
    for (size_t i = 0; i < steps; i++) {
      const uint32_t po = CalcPixOps(layers, start + i, client_size);
      if (po < gpu_pixops) {
        gpu_pixops = po;
        client_start = start + i;
      }
    }
  }

  return std::make_tuple(client_start, client_size);
}

// Pixels fetched on the busiest scanline for the given client range.
uint32_t GenericCompositionPlanner::MaxLinePixels(
    const ICompositorDisplay* display,
    const std::vector<const HwcLayer*>& layers, size_t layers_size,
    size_t client_start, size_t client_size) {
  struct Window {
    int32_t top;
    int32_t bottom;
    int32_t width;
  };
  const auto [w, h] = display->GetSize();
  const auto width = static_cast<int32_t>(w);
  const auto height = static_cast<int32_t>(h);
  std::vector<Window> windows;
  Window client{.top = height, .bottom = 0, .width = width};

  for (size_t z = 0; z < layers_size; ++z) {
    Window win{.top = 0, .bottom = height, .width = width};
    if (const auto& df = layers[z]->GetLayerData().pi.display_frame.i_rect) {
      win.top = std::max(df->top, 0);
      win.bottom = std::min(df->bottom, height);
      win.width = std::min(df->right, width) - std::max(df->left, 0);
    }
    if (win.top >= win.bottom || win.width <= 0) {
      continue;
    }
    if (z >= client_start && z < client_start + client_size) {
      client.top = std::min(client.top, win.top);
      client.bottom = std::max(client.bottom, win.bottom);
    } else {
      windows.push_back(win);
    }
  }
  if (client.top < client.bottom) {
    client.top = std::max(client.top - kClientRowPad, 0);
    client.bottom = std::min(client.bottom + kClientRowPad, height);
    windows.push_back(client);
  }

  int32_t busiest = 0;
  for (const auto& at : windows) {
    int32_t line = 0;
    for (const auto& win : windows) {
      if (win.top <= at.top && at.top < win.bottom) {
        line += win.width;
      }
    }
    busiest = std::max(busiest, line);
  }
  return static_cast<uint32_t>(busiest);
}

// Grow the client range until no scanline fetches more than the display
// controller can sustain, at the lowest GPU cost.
std::tuple<size_t, size_t> GenericCompositionPlanner::LimitLinePixels(
    const ICompositorDisplay* display,
    const std::vector<const HwcLayer*>& layers, size_t client_start,
    size_t client_size, bool use_cursor_plane) {
  const bool has_video = std::any_of(layers.begin(), layers.end(),
                                     [](const HwcLayer* layer) {
                                       return layer->IsConverted();
                                     });
  const uint32_t limit = Properties::MaxLineLayers(has_video) *
                         display->GetSize().first;
  const size_t layers_size = layers.size() - (use_cursor_plane ? 1 : 0);
  if (limit == 0 || MaxLinePixels(display, layers, layers_size, client_start,
                                  client_size) <= limit) {
    return std::make_tuple(client_start, client_size);
  }

  const size_t last_start = client_size != 0 ? client_start : layers_size - 1;
  const size_t min_end = client_start + client_size;
  size_t best_start = 0;
  size_t best_size = layers_size;
  uint32_t best_pixops = UINT32_MAX;
  for (size_t start = 0; start <= last_start; ++start) {
    for (size_t end = std::max(min_end, start + 1); end <= layers_size; ++end) {
      if (MaxLinePixels(display, layers, layers_size, start, end - start) >
          limit) {
        continue;
      }
      const uint32_t pixops = CalcPixOps(layers, start, end - start);
      if (pixops < best_pixops) {
        best_pixops = pixops;
        best_start = start;
        best_size = end - start;
      }
      break;
    }
  }
  return std::make_tuple(best_start, best_size);
}

}  // namespace android::drm_hwcomposer
