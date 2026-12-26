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

#define ATRACE_TAG ATRACE_TAG_GRAPHICS

#include "VideoConverter.h"

#include <drm/drm_fourcc.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sync/sync.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utils/Trace.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>

#include "drm/DrmDevice.h"
#include "utils/log.h"

namespace android::drm_hwcomposer {

namespace {

constexpr int kFenceTimeoutMs = 500;
constexpr int kJobTimeoutMs = 200;
constexpr int32_t kMinSize = 32;
constexpr int32_t kMaxScale = 8;
constexpr uint32_t kSourceAlign = 16;
constexpr uint32_t kHdHeight = 720;

constexpr auto kInput = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
constexpr auto kOutput = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;

// drmIoctl() also retries EAGAIN, which would spin on a non-blocking queue.
auto Ioctl(int fd, unsigned long request, void *arg) -> int {
  int ret = 0;
  do {
    ret = ioctl(fd, request, arg);
  } while (ret < 0 && errno == EINTR);
  return ret;
}

auto ToV4l2Format(uint32_t drm_format) -> uint32_t {
  switch (drm_format) {
    case DRM_FORMAT_NV12:
      return V4L2_PIX_FMT_NV12;
    default:
      return 0;
  }
}

auto DmabufSize(int fd) -> uint32_t {
  const off_t size = lseek(fd, 0, SEEK_END);
  lseek(fd, 0, SEEK_SET);
  return size > 0 ? static_cast<uint32_t>(size) : 0;
}

auto StreamOn(int fd, v4l2_buf_type type) -> bool {
  int arg = type;
  return Ioctl(fd, VIDIOC_STREAMON, &arg) == 0;
}

auto RequestBuffers(int fd, v4l2_buf_type type, uint32_t count) -> bool {
  v4l2_requestbuffers req{};
  req.count = count;
  req.type = type;
  req.memory = V4L2_MEMORY_DMABUF;
  return Ioctl(fd, VIDIOC_REQBUFS, &req) == 0 && req.count >= count;
}

auto SetSelection(int fd, uint32_t type, uint32_t target, const IRect &rect)
    -> bool {
  v4l2_selection sel{};
  sel.type = type;
  sel.target = target;
  sel.r = {.left = rect.left,
           .top = rect.top,
           .width = static_cast<uint32_t>(rect.Width()),
           .height = static_cast<uint32_t>(rect.Height())};
  return Ioctl(fd, VIDIOC_S_SELECTION, &sel) == 0 &&
         sel.r.left == rect.left && sel.r.top == rect.top &&
         sel.r.width == static_cast<uint32_t>(rect.Width()) &&
         sel.r.height == static_cast<uint32_t>(rect.Height());
}

auto Queue(int fd, v4l2_buf_type type, uint32_t index, int dmabuf,
           bool payload) -> bool {
  const uint32_t size = DmabufSize(dmabuf);
  v4l2_plane plane{};
  plane.m.fd = dmabuf;
  plane.length = size;
  plane.bytesused = payload ? size : 0;
  v4l2_buffer buf{};
  buf.type = type;
  buf.memory = V4L2_MEMORY_DMABUF;
  buf.index = index;
  buf.length = 1;
  buf.m.planes = &plane;
  return size != 0 && Ioctl(fd, VIDIOC_QBUF, &buf) == 0;
}

auto Dequeue(int fd, v4l2_buf_type type) -> bool {
  v4l2_plane plane{};
  v4l2_buffer buf{};
  buf.type = type;
  buf.memory = V4L2_MEMORY_DMABUF;
  buf.length = 1;
  buf.m.planes = &plane;
  return Ioctl(fd, VIDIOC_DQBUF, &buf) == 0 &&
         (buf.flags & V4L2_BUF_FLAG_ERROR) == 0;
}

// Source pixels to read: whole chroma samples, width in the scaler's units.
auto SourceRect(const FRect &crop) -> IRect {
  const int32_t left = static_cast<int32_t>(std::lround(crop.left)) & ~1;
  const int32_t top = static_cast<int32_t>(std::lround(crop.top)) & ~1;
  const auto align = static_cast<int32_t>(kSourceAlign);
  const int32_t width = static_cast<int32_t>(crop.right) - left;
  const int32_t height = static_cast<int32_t>(crop.bottom) - top;
  const int32_t aligned_left = left & ~(align - 1);
  return {.left = aligned_left,
          .top = top,
          .right = aligned_left + (width & ~(align - 1)),
          .bottom = top + (height & ~1)};
}

}  // namespace

auto VideoConverter::Create(DrmDevice &drm, const std::string &device,
                            std::pair<uint32_t, uint32_t> canvas)
    -> std::unique_ptr<VideoConverter> {
  auto fd = MakeUniqueFd(
      open(device.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC));
  if (!fd) {
    ALOGE("Failed to open %s: %s", device.c_str(), strerror(errno));
    return {};
  }
  v4l2_capability cap{};
  if (Ioctl(*fd, VIDIOC_QUERYCAP, &cap) != 0 ||
      (cap.device_caps & V4L2_CAP_VIDEO_M2M_MPLANE) == 0) {
    ALOGE("%s is not a memory-to-memory device", device.c_str());
    return {};
  }
  // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): priv. constructor usage
  std::unique_ptr<VideoConverter> self(
      new VideoConverter(std::move(fd), canvas));
  if (!self->AllocateOutputs(drm)) {
    return {};
  }
  return self;
}

VideoConverter::VideoConverter(UniqueFd fd,
                               std::pair<uint32_t, uint32_t> canvas)
    : fd_(std::move(fd)),
      canvas_width_(canvas.first),
      canvas_height_(canvas.second) {
}

VideoConverter::~VideoConverter() {
  Wait();
  StopStreaming();
}

auto VideoConverter::IsSupported(const LayerData &layer,
                                 std::pair<uint32_t, uint32_t> canvas) -> bool {
  if (!layer.bi || !layer.fb || !layer.pi.source_crop.f_rect ||
      !layer.pi.display_frame.i_rect) {
    return false;
  }
  const auto &bi = *layer.bi;
  if (ToV4l2Format(bi.format) == 0 || bi.pitches[0] == 0 ||
      bi.pitches[0] % kSourceAlign != 0 || bi.pitches[1] != bi.pitches[0] ||
      bi.offsets[0] != 0 || bi.offsets[1] % bi.pitches[0] != 0 ||
      (bi.modifiers[0] != DRM_FORMAT_MOD_NONE &&
       bi.modifiers[0] != DRM_FORMAT_MOD_INVALID)) {
    return false;
  }
  const auto &transform = layer.pi.transform;
  if (transform.hflip || transform.vflip || transform.rotate90) {
    return false;
  }
  if (layer.transfer_func == TransferFunction::kPq ||
      layer.transfer_func == TransferFunction::kHlg ||
      bi.color_encoding == BufferColorEncoding::kItuRec2020) {
    return false;
  }
  const auto &dst = *layer.pi.display_frame.i_rect;
  const auto src = SourceRect(*layer.pi.source_crop.f_rect);
  return dst.left >= 0 && dst.top >= 0 &&
         dst.right <= static_cast<int32_t>(canvas.first) &&
         dst.bottom <= static_cast<int32_t>(canvas.second) &&
         dst.Width() >= kMinSize && dst.Height() >= kMinSize &&
         src.left >= 0 && src.top >= 0 && src.Width() >= kMinSize &&
         src.Height() >= kMinSize && dst.Width() <= src.Width() * kMaxScale &&
         dst.Height() <= src.Height() * kMaxScale &&
         src.Width() <= dst.Width() * kMaxScale &&
         src.Height() <= dst.Height() * kMaxScale;
}

auto VideoConverter::AllocateOutputs(DrmDevice &drm) -> bool {
  for (auto &output : outputs_) {
    uint32_t handle = 0;
    uint32_t pitch = 0;
    uint64_t size = 0;
    if (drmModeCreateDumbBuffer(*drm.GetFd(), canvas_width_, canvas_height_, 32,
                                0, &handle, &pitch, &size) != 0) {
      ALOGE("Failed to allocate video buffer: %s", strerror(errno));
      return false;
    }
    int fd = -1;
    const int ret = drmPrimeHandleToFD(*drm.GetFd(), handle,
                                       DRM_CLOEXEC | DRM_RDWR, &fd);
    // The dma-buf keeps the memory; the importer takes its own handle.
    drmModeDestroyDumbBuffer(*drm.GetFd(), handle);
    if (ret != 0) {
      ALOGE("Failed to export video buffer: %s", strerror(errno));
      return false;
    }
    output.fd = MakeUniqueFd(fd);
    if (pitch != canvas_width_ * 4) {
      ALOGE("Unexpected video buffer pitch %u", pitch);
      return false;
    }
    output.bi = {.width = canvas_width_,
                 .height = canvas_height_,
                 .format = DRM_FORMAT_XRGB8888,
                 .pitches = {pitch},
                 .offsets = {},
                 .sizes = {static_cast<uint32_t>(size)},
                 .prime_fds = {fd},
                 .modifiers = {DRM_FORMAT_MOD_NONE},
                 .blend_mode = BufferBlendMode::kNone};
    output.fb = drm.GetDefaultFbImporter().GetOrCreateFbId(&output.bi);
    if (!output.fb) {
      return false;
    }
  }
  return true;
}

auto VideoConverter::Prepare(const LayerData &layer, uint64_t serial)
    -> std::optional<LayerData> {
  const auto &dst = *layer.pi.display_frame.i_rect;
  const Job job{.serial = serial,
                .crop = SourceRect(*layer.pi.source_crop.f_rect),
                .width = (dst.Width() + 1) & ~1,
                .height = (dst.Height() + 1) & ~1};

  layer_ = layer;
  job_ = job;
  if (IsRefused()) {
    return std::nullopt;
  }
  if (outputs_[current_].content != job) {
    // Skip the frames that may still be on screen or waiting for vblank.
    current_ = 0;
    for (size_t i = 1; i < outputs_.size(); ++i) {
      if (outputs_[i].presented < outputs_[current_].presented) {
        current_ = i;
      }
    }
  }

  const auto &output = outputs_[current_];
  LayerData scanout = layer;
  scanout.bi = output.bi;
  scanout.bi->width = canvas_width_;
  scanout.bi->blend_mode = layer.bi->blend_mode;
  scanout.fb = output.fb;
  scanout.acquire_fence = {};
  scanout.colorspace = HwcColorspace::kBt709;
  scanout.pi.source_crop.f_rect = FRect{0.F, 0.F,
                                        static_cast<float>(dst.Width()),
                                        static_cast<float>(dst.Height())};
  scanout.pi.damage = {};
  return scanout;
}

void VideoConverter::StopStreaming() {
  if (!streaming_) {
    return;
  }
  for (auto type : {kInput, kOutput}) {
    int arg = type;
    Ioctl(*fd_, VIDIOC_STREAMOFF, &arg);
    RequestBuffers(*fd_, type, 0);
  }
  streaming_ = false;
  running_ = false;
  input_inodes_.fill(0);
}

auto VideoConverter::Configure(const Source &source) -> bool {
  if (streaming_ && source_ == source) {
    return true;
  }
  StopStreaming();
  source_.reset();
  rects_.reset();

  v4l2_format fmt{};
  fmt.type = kInput;
  fmt.fmt.pix_mp.pixelformat = ToV4l2Format(source.format);
  fmt.fmt.pix_mp.width = source.stride;
  fmt.fmt.pix_mp.height = source.height;
  fmt.fmt.pix_mp.num_planes = 1;
  fmt.fmt.pix_mp.field = V4L2_FIELD_NONE;
  // V4L2 drops the encoding and range when no colorspace is given.
  const bool bt601 = source.encoding == BufferColorEncoding::kItuRec601 ||
                     (source.encoding == BufferColorEncoding::kUndefined &&
                      source.height < kHdHeight);
  fmt.fmt.pix_mp.colorspace = bt601 ? V4L2_COLORSPACE_SMPTE170M
                                    : V4L2_COLORSPACE_REC709;
  fmt.fmt.pix_mp.ycbcr_enc = bt601 ? V4L2_YCBCR_ENC_601 : V4L2_YCBCR_ENC_709;
  if (Ioctl(*fd_, VIDIOC_S_FMT, &fmt) != 0 ||
      fmt.fmt.pix_mp.pixelformat != ToV4l2Format(source.format) ||
      fmt.fmt.pix_mp.width != source.stride ||
      fmt.fmt.pix_mp.height != source.height) {
    ALOGE("Video source %ux%u not accepted", source.stride, source.height);
    return false;
  }

  fmt = {};
  fmt.type = kOutput;
  fmt.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_BGR32;
  fmt.fmt.pix_mp.width = canvas_width_;
  fmt.fmt.pix_mp.height = canvas_height_;
  fmt.fmt.pix_mp.num_planes = 1;
  fmt.fmt.pix_mp.field = V4L2_FIELD_NONE;
  fmt.fmt.pix_mp.colorspace = V4L2_COLORSPACE_SRGB;
  // Selects the range of the YCbCr side of the conversion.
  fmt.fmt.pix_mp.quantization = source.range == BufferSampleRange::kFullRange
                                    ? V4L2_QUANTIZATION_FULL_RANGE
                                    : V4L2_QUANTIZATION_LIM_RANGE;
  if (Ioctl(*fd_, VIDIOC_S_FMT, &fmt) != 0 ||
      fmt.fmt.pix_mp.width != canvas_width_ ||
      fmt.fmt.pix_mp.height != canvas_height_ ||
      fmt.fmt.pix_mp.plane_fmt[0].bytesperline != canvas_width_ * 4) {
    ALOGE("Video output %ux%u not accepted", canvas_width_, canvas_height_);
    return false;
  }

  streaming_ = true;
  if (!RequestBuffers(*fd_, kInput, kNumInputs) ||
      !RequestBuffers(*fd_, kOutput, kNumOutputs) ||
      !StreamOn(*fd_, kInput) || !StreamOn(*fd_, kOutput)) {
    ALOGE("Video converter setup failed: %s", strerror(errno));
    StopStreaming();
    return false;
  }
  source_ = source;
  return true;
}

auto VideoConverter::GetSource(const LayerData &layer) -> Source {
  const auto &bi = *layer.bi;
  return {.format = bi.format,
          .stride = bi.pitches[0],
          .height = bi.offsets[1] / bi.pitches[0],
          .encoding = bi.color_encoding,
          .range = bi.sample_range};
}

auto VideoConverter::IsRefused() const -> bool {
  return refused_ && layer_ && job_ && refused_->second.SameRects(*job_) &&
         refused_->first == GetSource(*layer_);
}

auto VideoConverter::SetRects(const Job &job) -> bool {
  if (rects_ && rects_->SameRects(job)) {
    return true;
  }
  rects_.reset();
  if (!SetSelection(*fd_, V4L2_BUF_TYPE_VIDEO_OUTPUT, V4L2_SEL_TGT_CROP,
                    job.crop) ||
      !SetSelection(*fd_, V4L2_BUF_TYPE_VIDEO_CAPTURE, V4L2_SEL_TGT_COMPOSE,
                    {0, 0, job.width, job.height})) {
    ALOGE("Video scaling %dx%d -> %dx%d not accepted", job.crop.Width(),
          job.crop.Height(), job.width, job.height);
    return false;
  }
  rects_ = job;
  return true;
}

auto VideoConverter::InputIndex(int fd) -> uint32_t {
  struct stat st {};
  if (fstat(fd, &st) == 0) {
    const auto *it = std::find(input_inodes_.begin(), input_inodes_.end(),
                               static_cast<uint64_t>(st.st_ino));
    if (it != input_inodes_.end()) {
      return static_cast<uint32_t>(it - input_inodes_.begin());
    }
  }
  const uint32_t index = next_input_;
  next_input_ = (next_input_ + 1) % kNumInputs;
  input_inodes_[index] = st.st_ino;
  return index;
}

auto VideoConverter::Start() -> bool {
  ATRACE_CALL();
  if (!layer_ || !job_) {
    return false;
  }
  auto &output = outputs_[current_];
  if (output.content == job_) {
    return true;
  }
  if (!Wait()) {
    return false;
  }
  output.content.reset();

  const auto &bi = *layer_->bi;
  const auto source = GetSource(*layer_);
  if (!Configure(source) || !SetRects(*job_)) {
    refused_ = {source, *job_};
    return false;
  }
  if (layer_->acquire_fence &&
      sync_wait(*layer_->acquire_fence, kFenceTimeoutMs) != 0) {
    ALOGE("Video buffer not ready: %s", strerror(errno));
    return false;
  }
  if (!Queue(*fd_, kInput, InputIndex(bi.prime_fds[0]), bi.prime_fds[0],
             /*payload=*/true) ||
      !Queue(*fd_, kOutput, current_, *output.fd, /*payload=*/false)) {
    ALOGE("Failed to queue video buffers: %s", strerror(errno));
    refused_ = {source, *job_};
    StopStreaming();
    return false;
  }
  running_ = true;
  output.content = job_;
  return true;
}

auto VideoConverter::Wait() -> bool {
  if (!running_) {
    return true;
  }
  ATRACE_CALL();
  running_ = false;
  pollfd pfd{.fd = *fd_, .events = POLLIN, .revents = 0};
  int ret = 0;
  do {
    ret = poll(&pfd, 1, kJobTimeoutMs);
  } while (ret < 0 && errno == EINTR);
  const bool ready = ret > 0 && (pfd.revents & POLLERR) == 0;
  if (!ready || !Dequeue(*fd_, kOutput) || !Dequeue(*fd_, kInput)) {
    ALOGE("Video conversion failed");
    for (auto &output : outputs_) {
      output.content.reset();
    }
    StopStreaming();
    return false;
  }
  return true;
}

void VideoConverter::OnPresented() {
  outputs_[current_].presented = ++present_count_;
}

}  // namespace android::drm_hwcomposer
