// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "sar_image_viz.hpp"          // NOLINT(build/include_subdir)
#include "sar_image_lut_kernels.hpp"  // NOLINT(build/include_subdir)

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <holoscan/core/expected_macros.hpp>
#include <holoscan/core/payload_options.hpp>
#include <holoscan/core/tensor_contract.hpp>
#include <holoscan/core/tensor_output_loan.hpp>
#include <holoscan/logger/logger.hpp>
#include <holoscan/sensor_io/image_metadata.hpp>
#include <holoscan/sensor_io/provenance.hpp>

#include "radar_common/sdk/tensor_io.hpp"

namespace holoscan::radar::app::sar {
namespace {
__global__ void startup_pixel(std::uint8_t* rgba) {
  rgba[0] = 19;
  rgba[1] = 24;
  rgba[2] = 31;
  rgba[3] = 255;
}
template <typename T>
__global__ void sample_magnitude(const T* input, int64_t source_v, int64_t source_u, float* output,
                                 int64_t height, int64_t width, bool transpose_axes) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= height * width)
    return;
  const int64_t y = i / width, x = i % width;
  // The scrolling strip places along-track v on the horizontal display axis.
  const int64_t display_v = transpose_axes ? x : y;
  const int64_t display_u = transpose_axes ? y : x;
  const int64_t display_v_extent = transpose_axes ? width : height;
  const int64_t display_u_extent = transpose_axes ? height : width;
  const int64_t v0 = display_v * source_v / display_v_extent;
  const int64_t v1 = max(v0 + 1, (display_v + 1) * source_v / display_v_extent);
  const int64_t u0 = display_u * source_u / display_u_extent;
  const int64_t u1 = max(u0 + 1, (display_u + 1) * source_u / display_u_extent);
  double sum = 0.0;
  int64_t count = 0;
  for (int64_t sv = v0; sv < v1; ++sv) {
    for (int64_t su = u0; su < u1; ++su) {
      const T z = input[sv * source_u + su];
      const double magnitude = hypot(static_cast<double>(z.x), static_cast<double>(z.y));
      if (isfinite(magnitude) && magnitude > 0.0) {
        sum += magnitude;
        ++count;
      }
    }
  }
  output[i] = count ? static_cast<float>(sum / static_cast<double>(count)) : 0.0f;
}
__global__ void render_gray(const float* magnitude, std::uint8_t* output, int64_t count, float high,
                            float floor_db) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const float db = 20.0f * log10f(max(magnitude[i], 1.0e-20f) / high);
  const auto gray =
      static_cast<std::uint8_t>(255.0f * fminf(1.0f, fmaxf(0.0f, (db - floor_db) / -floor_db)));
  output[4 * i] = gray;
  output[4 * i + 1] = gray;
  output[4 * i + 2] = gray;
  output[4 * i + 3] = 255U;
}
// Only the small annotation rectangle is touched, once per formed image.
// Coordinates use the presentation canvas, independently of raster resolution.
__global__ void render_sensor_look(std::uint8_t* rgba, int64_t width, int64_t height,
                                   int canvas_width, int image_height, SensorLookAnnotation look,
                                   int x0, int y0, int patch_width, int patch_height) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= patch_width * patch_height)
    return;
  const int x = x0 + i % patch_width, y = y0 + i / patch_width;
  if (x < 0 || x >= width || y < 0 || y >= height)
    return;
  const float fx = (x + 0.5F) * canvas_width / width;
  const float fy = (y + 0.5F) * image_height / height;
  auto* pixel = rgba + (y * width + x) * 4;
  if (fx >= look.label_x && fx <= look.label_x + look.label_width && fy >= look.label_y &&
      fy <= look.label_y + look.label_height) {
    for (int c = 0; c < 3; ++c)
      pixel[c] = static_cast<std::uint8_t>(pixel[c] * 0.18F);
  }
  float opacity = 0;
  for (int j = 0; j < 7; ++j) {
    const float* line = look.segments[j];
    const float dx = line[2] - line[0], dy = line[3] - line[1];
    const float norm = dx * dx + dy * dy;
    const float t =
        norm > 0 ? fminf(1, fmaxf(0, ((fx - line[0]) * dx + (fy - line[1]) * dy) / norm)) : 0;
    const float ex = fx - line[0] - t * dx, ey = fy - line[1] - t * dy;
    const float coverage = fminf(1, fmaxf(0, 1.4F - hypotf(ex, ey)));
    opacity = fmaxf(opacity, coverage * (j < 2 ? 0.45F : 0.9F));
  }
  const float dot = hypotf(fx - look.origin_x, fy - look.origin_y);
  opacity = fmaxf(opacity, fminf(1, fmaxf(0, 2.5F - dot)));
  pixel[0] = static_cast<std::uint8_t>(pixel[0] * (1 - opacity) + 75 * opacity);
  pixel[1] = static_cast<std::uint8_t>(pixel[1] * (1 - opacity) + 180 * opacity);
  pixel[2] = static_cast<std::uint8_t>(pixel[2] * (1 - opacity) + 195 * opacity);
}
}  // namespace

SarImageVizOp::SarImageVizOp(int64_t max_v, int64_t max_u, int64_t display_side,
                             bool transpose_axes, OverlayConfig overlay,
                             std::array<int64_t, 2> product_extent, double display_rate_hz,
                             std::function<bool()> terminal, bool startup_placeholder)
: startup_placeholder_(startup_placeholder),
  max_v_(max_v),
  max_u_(max_u),
  display_side_(display_side),
  transpose_axes_(transpose_axes),
  overlay_(std::move(overlay)),
  product_extent_(product_extent),
  display_rate_hz_(display_rate_hz),
  terminal_(std::move(terminal)) {
  if (max_v_ < 1 || max_u_ < 1 || display_side_ < 1)
    throw std::invalid_argument("SarImageVizOp: invalid image extents");
  if (overlay_.canvas_width <= 0)
    overlay_.canvas_width = display_side_;
  if (overlay_.image_height <= 0)
    overlay_.image_height = display_side_;
}
SarImageVizOp::~SarImageVizOp() {
  if (sampled_magnitude_ != nullptr)
    (void)cudaFree(sampled_magnitude_);
}
void SarImageVizOp::setup(OperatorSpec& spec) {
  constexpr TensorRepresentation device{
      .memory_kind = MemoryKind::kCudaDevice, .dtype = std::nullopt, .rank = std::nullopt};
  constexpr TensorRepresentation rgba{.memory_kind = MemoryKind::kCudaDevice,
                                      .dtype = DLDataType{kDLUInt, 8U, 1U},
                                      .rank = 3U,
                                      .strides = TensorStridePolicy::kContiguousOnly};
  constexpr TensorRepresentation hud_text{.memory_kind = MemoryKind::kHost,
                                          .dtype = DLDataType{kDLUInt, 8U, 1U},
                                          .rank = 2U,
                                          .strides = TensorStridePolicy::kContiguousOnly};
  constexpr TensorRepresentation hud_geom{
      .memory_kind = MemoryKind::kHost, .dtype = DLDataType{kDLFloat, 32U, 1U}, .rank = 1U};
  spec.input(image).queue_depth(4U).expects_tensor(tensor_input(device));
  spec.output(frame)
      .produces_field(schema::ImageFields::encoding, {schema::ImageEncoding_RGBA8})
      .tensor_field(schema::ImageTensorFields::data)
      .produces_tensor(pooled_tensor_output(
          rgba, 3U,
          static_cast<uint64_t>(display_side_) * static_cast<uint64_t>(display_side_) * 4U));
  spec.output(labels).produces_tensor(
      pooled_tensor_output(hud_text, 2U, static_cast<uint64_t>(kHudRuns) * kHudRowBytes));
  spec.output(overlay).produces_tensor(pooled_tensor_output(
      hud_geom, 1U, static_cast<uint64_t>(kHudMaxLines) * kHudLineFloats * sizeof(float)));
}
Contract SarImageVizOp::contract() const {
  Contract result;
  if (startup_placeholder_)
    result
        .trigger(
            OnClock{.period = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::duration<double>(1.0 / std::max(20.0, display_rate_hz_)))})
        .input(image, DrainAll{});
  else
    result.trigger(OnEach{image});
  return result;
}
void SarImageVizOp::start() {
  if (sampled_magnitude_ == nullptr &&
      cudaMalloc(&sampled_magnitude_,
                 static_cast<size_t>(display_side_ * display_side_) * sizeof(float)) != cudaSuccess)
    throw std::runtime_error("SarImageVizOp: sampled magnitude allocation failed");
}
expected<void, Error> SarImageVizOp::emit_startup(ExecutionContext& context) {
  // A 1x1 GPU color fills the image viewport; native SDK text supplies the
  // typography at the configured canvas resolution. No host frame raster.
  HOLOSCAN_TRY(auto pixel,
               frame.allocate_tensor(TensorLoanRequest{.shape = std::array<int64_t, 3>{1, 1, 4},
                                                       .dtype = DLDataType{kDLUInt, 8U, 1U}}));
  HOLOSCAN_TRY(auto writer, pixel.write(context.cuda_stream()));
  startup_pixel<<<1, 1, 0, context.cuda_stream().get()>>>(writer.data_as<std::uint8_t>());
  if (cudaPeekAtLastError() != cudaSuccess)
    return make_unexpected(Error{ErrorCode::kFailure, "SAR startup color failed"});
  HOLOSCAN_RETURN_IF_ERROR(std::move(writer).commit());
  HOLOSCAN_TRY(auto text, labels.allocate_tensor(TensorLoanRequest{
                              .shape = std::array<int64_t, 2>{kHudRuns, kHudRowBytes},
                              .dtype = DLDataType{kDLUInt, 8U, 1U}}));
  HOLOSCAN_RETURN_IF_ERROR(
      text.write_host_and_commit([&](const TensorOutputWriteGuard& out) -> expected<void, Error> {
        write_startup_hud_rows(out.data_as<std::uint8_t>(), overlay_);
        return {};
      }));
  HOLOSCAN_TRY(auto geometry, overlay.allocate_tensor(
                                  TensorLoanRequest{.shape = std::array<int64_t, 1>{kHudLineFloats},
                                                    .dtype = DLDataType{kDLFloat, 32U, 1U}}));
  HOLOSCAN_RETURN_IF_ERROR(geometry.write_host_and_commit(
      [](const TensorOutputWriteGuard& out) -> expected<void, Error> {
        std::memset(out.data(), 0, kHudLineFloats * sizeof(float));
        return {};
      }));
  auto stamp = context.activation_time();
  // Startup chrome is not an acquired image: it must not satisfy EOF display
  // drain. Real images retain their original capture time and provenance.
  stamp.timestamp_ns = -1;
  const EmitOptions startup{.capture_time = stamp};
  HOLOSCAN_RETURN_IF_ERROR(labels.emit(std::move(text), startup));
  HOLOSCAN_RETURN_IF_ERROR(overlay.emit(std::move(geometry), startup));
  schema::ImageT descriptor;
  descriptor.width = 1;
  descriptor.height = 1;
  descriptor.encoding = schema::ImageEncoding_RGBA8;
  HOLOSCAN_RETURN_IF_ERROR(frame.emit_tensor(std::move(pixel), descriptor, startup));
  startup_emitted_ = true;
  return {};
}
expected<void, Error> SarImageVizOp::compute(ExecutionContext& context) {
  // Empty clock ticks may flush a deferred final image even before the paced
  // reader declares EOF. Retain at most the newest owning sample and its stamp.
  if (startup_placeholder_) {
    HOLOSCAN_TRY(auto samples, image.selected_batch());
    if (!samples.empty()) {
      pending_scene_index_ = overlay_index_ + static_cast<int>(samples.size()) - 1;
      overlay_index_ += static_cast<int>(samples.size());
      pending_image_ = std::move(samples.back());
      startup_emitted_ = true;
    }
    if (!pending_image_)
      return startup_emitted_ ? expected<void, Error>{} : emit_startup(context);
  } else {
    HOLOSCAN_TRY(auto sample, image.receive());
    pending_image_ = std::move(sample);
    pending_scene_index_ = overlay_index_++;
  }
  const auto now = std::chrono::steady_clock::now();
  // OnEach headless execution has no future clock tick to flush a pending
  // sample, so render every supplied image there. Windowed runs remain capped.
  if (startup_placeholder_ && last_display_at_ &&
      std::chrono::duration<double>(now - *last_display_at_).count() < 1.0 / display_rate_hz_ &&
      !(terminal_ && terminal_()))
    return {};
  auto sample = std::move(*pending_image_);
  pending_image_.reset();
  const EmitOptions options = sensor_io::derive_from(sample);
  const Tensor input = std::move(sample.data);
  last_display_at_ = now;
  if (input.nbytes() > 0 && input.data() == nullptr)
    return make_unexpected(Error{ErrorCode::kInvalidArgument, "SarImageVizOp: null image storage"});
  const auto shape = input.shape();
  const auto dtype = input.dtype();
  if (shape.size() != 2U || shape[0] < 1 || shape[1] < 1 || shape[0] > max_v_ ||
      shape[1] > max_u_ || dtype.code != kDLComplex || (dtype.bits != 64U && dtype.bits != 128U))
    return make_unexpected(
        Error{ErrorCode::kInvalidArgument, "SarImageVizOp: expected bounded complex image"});
  const int64_t longest = std::max(shape[0], shape[1]);
  const int64_t source_height = transpose_axes_ ? shape[1] : shape[0];
  const int64_t source_width = transpose_axes_ ? shape[0] : shape[1];
  const int64_t height = std::max<int64_t>(1, source_height * display_side_ / longest);
  const int64_t width = std::max<int64_t>(1, source_width * display_side_ / longest);
  const auto stream = context.cuda_stream().get();
  constexpr int kThreads = 256;
  const int64_t output_count = height * width;
  // Execute the device stage
  if (dtype.bits == 128U)
    sample_magnitude<<<(output_count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<const double2*>(input.data()), shape[0], shape[1], sampled_magnitude_, height,
        width, transpose_axes_);
  else
    sample_magnitude<<<(output_count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<const float2*>(input.data()), shape[0], shape[1], sampled_magnitude_, height,
        width, transpose_axes_);
  if (cudaPeekAtLastError() != cudaSuccess)
    return make_unexpected(Error{ErrorCode::kFailure, "SarImageVizOp: sample kernel failed"});
  float high = 0.0f, low = 0.0f;
  size_t valid = 0;
  if (sar_image_percentiles(sampled_magnitude_, static_cast<size_t>(output_count), 99.8, 25.0,
                            &high, &low, &valid, stream) != cudaSuccess)
    return make_unexpected(Error{ErrorCode::kFailure, "SarImageVizOp: percentile sort failed"});
  high = valid ? std::max(high, 1.0e-20f) : 1.0f;
  const float floor_db =
      valid ? std::min(-0.001f, std::max(-30.0f, 20.0f * log10f(low / high))) : -30.0f;
  FormationDiag diag{};
  if (overlay_.diag_at_capture && options.capture_time)
    diag = overlay_.diag_at_capture(options.capture_time->timestamp_ns);
  else if (overlay_.diag)
    diag = overlay_.diag();
  const auto look =
      sensor_look_annotation(diag, transpose_axes_, overlay_.canvas_width, overlay_.image_height);
  auto loan = frame.allocate_tensor(TensorLoanRequest{
      .shape = std::vector<int64_t>{height, width, 4}, .dtype = DLDataType{kDLUInt, 8U, 1U}});
  if (!loan)
    return make_unexpected(std::move(loan).error());
  auto writer = loan->write(context.cuda_stream());
  if (!writer)
    return make_unexpected(std::move(writer).error());
  render_gray<<<(output_count + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      sampled_magnitude_, static_cast<std::uint8_t*>(writer->data()), output_count, high, floor_db);
  if (cudaPeekAtLastError() != cudaSuccess)
    return make_unexpected(Error{ErrorCode::kFailure, "SarImageVizOp: render kernel failed"});
  if (look) {
    const int x0 =
        std::max(0, static_cast<int>(std::floor(look->left * width / overlay_.canvas_width)));
    const int y0 =
        std::max(0, static_cast<int>(std::floor(look->top * height / overlay_.image_height)));
    const int patch_width =
        std::min<int64_t>(width, std::ceil(look->right * width / overlay_.canvas_width)) - x0;
    const int patch_height =
        std::min<int64_t>(height, std::ceil(look->bottom * height / overlay_.image_height)) - y0;
    render_sensor_look<<<(patch_width * patch_height + kThreads - 1) / kThreads, kThreads, 0,
                         stream>>>(static_cast<std::uint8_t*>(writer->data()), width, height,
                                   overlay_.canvas_width, overlay_.image_height, *look, x0, y0,
                                   patch_width, patch_height);
    if (cudaPeekAtLastError() != cudaSuccess)
      return make_unexpected(Error{ErrorCode::kFailure, "SarImageVizOp: sensor look failed"});
  }
  HOLOSCAN_RETURN_IF_ERROR(std::move(*writer).commit());

  // Publish outputs: HUD tensors before the ImageT trigger

  // The interactive activation is a GUI clock tick. Match diagnostics against
  // the selected image's genuine capture stamp, never that clock's timestamp.
  if (diag.capture_time_ns &&
      (!options.capture_time || *diag.capture_time_ns != options.capture_time->timestamp_ns)) {
    diag.collection_elapsed_s.reset();
    diag.budget_s.reset();
    diag.budget_playback_rate.reset();
    diag.bp_compute_s = 0;
    diag.pulses = diag.pixels = 0;
    diag.rate_line.clear();
  }
  std::vector<std::string> banner;
  const int64_t banner_v = product_extent_[0] > 0 ? product_extent_[0] : shape[0];
  const int64_t banner_u = product_extent_[1] > 0 ? product_extent_[1] : shape[1];
  const std::string size = std::to_string(banner_v) + "x" + std::to_string(banner_u);
  if (!overlay_.scene_names.empty()) {
    const size_t idx = static_cast<size_t>(pending_scene_index_) % overlay_.scene_names.size();
    banner.push_back(overlay_.scene_names[idx] + "  " + size);
  } else {
    banner.push_back(size);
  }
  if (!diag.rate_line.empty()) {
    banner.push_back(format_display_rate_line(diag.rate_line));
  } else {
    const std::string rate_line =
        format_bp_rate_line(diag.bp_compute_s, diag.pulses, diag.pixels, diag.bp_num_v,
                            diag.bp_num_u, banner_v, banner_u);
    const auto overlay_now = std::chrono::steady_clock::now();
    if (!rate_line.empty() &&
        (!have_overlay_rate_ ||
         std::chrono::duration<double>(overlay_now - overlay_rate_at_).count() >= 1.0)) {
      overlay_rate_at_ = overlay_now;
      have_overlay_rate_ = true;
      held_rate_line_ = rate_line;
    }
    if (!held_rate_line_.empty())
      banner.push_back(format_display_rate_line(held_rate_line_));
  }
  if (diag.form_latency_s.has_value()) {
    const auto latency = format_form_latency(*diag.form_latency_s);
    if (!latency.empty())
      banner.push_back(latency);
  }

  const std::array<int64_t, 2> label_shape{static_cast<int64_t>(kHudRuns),
                                           static_cast<int64_t>(kHudRowBytes)};
  auto records = labels.allocate_tensor(
      TensorLoanRequest{.shape = label_shape, .dtype = DLDataType{kDLUInt, 8U, 1U}});
  if (!records)
    return make_unexpected(std::move(records).error());
  auto labels_filled = records->write_host_and_commit(
      [&](const TensorOutputWriteGuard& guard) -> expected<void, Error> {
        auto* rows = guard.data_as<std::uint8_t>();
        if (rows == nullptr || guard.byte_size() < kHudRuns * kHudRowBytes)
          return make_unexpected(
              Error{ErrorCode::kFailure, "SarImageVizOp: text record loan is too small"});
        if (overlay_.status_width > 0)
          write_footer_hud_rows(rows, banner, diag, overlay_.show_playback_lag, overlay_);
        else
          write_hud_rows(rows, banner, diag, overlay_.show_playback_lag, height);
        if (look)
          write_sensor_look_row(rows, *look, overlay_.canvas_width,
                                overlay_.image_height + overlay_.footer_height);
        return {};
      });
  if (!labels_filled)
    return make_unexpected(std::move(labels_filled).error());

  // Keep the existing exact-stamp geometry input; the colored annotation is
  // already in the completed display raster, so this is an empty primitive.
  std::vector<float> geom(kHudLineFloats, 0.0F);
  const std::array<int64_t, 1> overlay_shape{static_cast<int64_t>(geom.size())};
  auto lines = overlay.allocate_tensor(
      TensorLoanRequest{.shape = overlay_shape, .dtype = DLDataType{kDLFloat, 32U, 1U}});
  if (!lines)
    return make_unexpected(std::move(lines).error());
  auto overlay_filled = lines->write_host_and_commit(
      [&](const TensorOutputWriteGuard& guard) -> expected<void, Error> {
        auto* out = guard.data_as<float>();
        if (out == nullptr || guard.byte_size() < geom.size() * sizeof(float))
          return make_unexpected(
              Error{ErrorCode::kFailure, "SarImageVizOp: overlay loan is too small"});
        std::memcpy(out, geom.data(), geom.size() * sizeof(float));
        return {};
      });
  if (!overlay_filled)
    return make_unexpected(std::move(overlay_filled).error());

  HOLOSCAN_RETURN_IF_ERROR(labels.emit(std::move(*records), options));
  HOLOSCAN_RETURN_IF_ERROR(overlay.emit(std::move(*lines), options));
  schema::ImageT descriptor{};
  descriptor.height = static_cast<std::int32_t>(height);
  descriptor.width = static_cast<std::int32_t>(width);
  descriptor.encoding = schema::ImageEncoding_RGBA8;
  descriptor.color_space = schema::ColorSpace_UNSPECIFIED;
  HOLOSCAN_RETURN_IF_ERROR(frame.emit_tensor(std::move(*loan), descriptor, options));
  HOLOSCAN_LOG_DEBUG("SarImageVizOp: {}x{} -> {}x{} display", shape[0], shape[1], height, width);
  return {};
}
}  // namespace holoscan::radar::app::sar
