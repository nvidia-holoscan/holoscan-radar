// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>

#include <holoscan/logger/logger.hpp>

#if __has_include(<xcb/xcb.h>)
#include <xcb/xcb.h>
#endif

namespace x11_place_detail {

enum class WindowCorner { kBottomLeft, kTopLeft };

#if __has_include(<xcb/xcb.h>)
// Keep X11 optional at runtime. Checked XCB requests on a separate connection
// let a vanished window fail placement without changing GLFW's Xlib handler.
struct XcbApi {
  void* lib = dlopen("libxcb.so.1", RTLD_NOW | RTLD_LOCAL);

#define RADAR_XCB_SYMBOL(name)   \
  decltype(&::xcb_##name) name = \
      lib ? reinterpret_cast<decltype(&::xcb_##name)>(dlsym(lib, "xcb_" #name)) : nullptr
  RADAR_XCB_SYMBOL(connect);
  RADAR_XCB_SYMBOL(connection_has_error);
  RADAR_XCB_SYMBOL(disconnect);
  RADAR_XCB_SYMBOL(get_setup);
  RADAR_XCB_SYMBOL(setup_roots_iterator);
  RADAR_XCB_SYMBOL(screen_next);
  RADAR_XCB_SYMBOL(intern_atom);
  RADAR_XCB_SYMBOL(intern_atom_reply);
  RADAR_XCB_SYMBOL(get_property);
  RADAR_XCB_SYMBOL(get_property_reply);
  RADAR_XCB_SYMBOL(get_property_value);
  RADAR_XCB_SYMBOL(get_property_value_length);
  RADAR_XCB_SYMBOL(get_geometry);
  RADAR_XCB_SYMBOL(get_geometry_reply);
  RADAR_XCB_SYMBOL(configure_window_checked);
  RADAR_XCB_SYMBOL(request_check);
#undef RADAR_XCB_SYMBOL

  bool available() const {
    return connect && connection_has_error && disconnect && get_setup && setup_roots_iterator &&
           screen_next && intern_atom && intern_atom_reply && get_property && get_property_reply &&
           get_property_value && get_property_value_length && get_geometry && get_geometry_reply &&
           configure_window_checked && request_check;
  }
};

inline const XcbApi& xcb_api() {
  static const XcbApi api;
  return api;
}

template <typename T>
using XcbReply = std::unique_ptr<T, decltype(&std::free)>;

struct WorkArea {
  int x;
  int y;
  int width;
  int height;
};

class PlacementConnection {
 public:
  PlacementConnection() : connection_(nullptr, api_.disconnect) {
    if (!api_.available()) {
      return;
    }
    int screen_number = 0;
    connection_.reset(api_.connect(nullptr, &screen_number));
    if (!connection_ || api_.connection_has_error(connection_.get())) {
      return;
    }
    auto screens = api_.setup_roots_iterator(api_.get_setup(connection_.get()));
    while (screens.rem && screen_number-- > 0) {
      api_.screen_next(&screens);
    }
    if (screens.rem) {
      screen_ = screens.data;
    }
  }

  bool ready() const { return screen_ != nullptr; }

  bool failed() const { return api_.connection_has_error(connection_.get()) != 0; }

  WorkArea work_area() {
    WorkArea area{0, 0, screen_->width_in_pixels, screen_->height_in_pixels};
    const auto reply = property(screen_->root, atom("_NET_WORKAREA"), XCB_ATOM_CARDINAL, 4);
    const auto* values = window_words(reply.get(), 4);
    const auto fits = [values] {
      return std::all_of(values, values + 4, [](uint32_t value) {
        return value <= static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
      });
    };
    if (values && values[2] > 0 && values[3] > 0 && fits()) {
      area = {static_cast<int32_t>(values[0]), static_cast<int32_t>(values[1]),
              static_cast<int32_t>(values[2]), static_cast<int32_t>(values[3])};
    }
    return area;
  }

  bool place(const std::string& title, WindowCorner corner) {
    const auto clients = property(screen_->root, atom("_NET_CLIENT_LIST"), XCB_ATOM_WINDOW, 1024);
    if (!clients || clients->type != XCB_ATOM_WINDOW || clients->format != 32) {
      return false;
    }
    const auto* windows = static_cast<const uint32_t*>(api_.get_property_value(clients.get()));
    const auto title_atom = atom("_NET_WM_NAME");
    for (uint32_t index = 0; index < clients->value_len; ++index) {
      const auto window = windows[index];
      if (has_title(window, title_atom, title) && move_to_corner(window, corner)) {
        return true;
      }
    }
    return false;
  }

 private:
  xcb_atom_t atom(std::string_view name) {
    xcb_generic_error_t* error = nullptr;
    const auto request =
        api_.intern_atom(connection_.get(), 1, static_cast<uint16_t>(name.size()), name.data());
    const XcbReply<xcb_intern_atom_reply_t> reply{
        api_.intern_atom_reply(connection_.get(), request, &error), std::free};
    report_error(error);
    return reply ? reply->atom : static_cast<xcb_atom_t>(XCB_ATOM_NONE);
  }

  XcbReply<xcb_get_property_reply_t> property(xcb_window_t window, xcb_atom_t name, xcb_atom_t type,
                                              uint32_t limit) {
    if (name == XCB_ATOM_NONE) {
      return {nullptr, std::free};
    }
    xcb_generic_error_t* error = nullptr;
    const auto request = api_.get_property(connection_.get(), 0, window, name, type, 0, limit);
    XcbReply<xcb_get_property_reply_t> reply{
        api_.get_property_reply(connection_.get(), request, &error), std::free};
    report_error(error);
    return reply;
  }

  const uint32_t* window_words(const xcb_get_property_reply_t* reply, uint32_t count) const {
    return reply && reply->format == 32 && reply->value_len == count
               ? static_cast<const uint32_t*>(api_.get_property_value(reply))
               : nullptr;
  }

  // Fall back to WM_NAME only when the client has no readable _NET_WM_NAME.
  bool has_title(xcb_window_t window, xcb_atom_t title_atom, const std::string& title) {
    for (const auto name : {title_atom, static_cast<xcb_atom_t>(XCB_ATOM_WM_NAME)}) {
      const auto reply = property(window, name, XCB_GET_PROPERTY_TYPE_ANY, 256);
      const auto length = reply ? api_.get_property_value_length(reply.get()) : 0;
      if (reply && reply->format == 8 && length > 0) {
        return reply->bytes_after == 0 &&
               std::string_view(static_cast<const char*>(api_.get_property_value(reply.get())),
                                length) == title;
      }
    }
    return false;
  }

  bool move_to_corner(xcb_window_t window, WindowCorner corner) {
    const auto area = work_area();
    const auto extents = property(window, atom("_NET_FRAME_EXTENTS"), XCB_ATOM_CARDINAL, 4);
    const auto* frame = window_words(extents.get(), 4);
    xcb_generic_error_t* error = nullptr;
    const auto request = api_.get_geometry(connection_.get(), window);
    const XcbReply<xcb_get_geometry_reply_t> reply{
        api_.get_geometry_reply(connection_.get(), request, &error), std::free};
    report_error(error);
    if (!reply) {
      return false;
    }
    const int frame_height = frame ? static_cast<int>(frame[2] + frame[3]) : 0;
    const auto y = corner == WindowCorner::kBottomLeft
                       ? area.y + std::max(0, area.height - reply->height - frame_height)
                       : area.y;
    const std::array<uint32_t, 2> coordinates{static_cast<uint32_t>(area.x),
                                              static_cast<uint32_t>(y)};
    const auto configure = api_.configure_window_checked(
        connection_.get(), window, XCB_CONFIG_WINDOW_X | XCB_CONFIG_WINDOW_Y, coordinates.data());
    return report_error(api_.request_check(connection_.get(), configure)) && !failed();
  }

  bool report_error(xcb_generic_error_t* error) {
    const XcbReply<xcb_generic_error_t> reply{error, std::free};
    if (reply && reply->error_code != XCB_WINDOW && !warned_) {
      HOLOSCAN_LOG_WARN("window_place: X11 request {} failed with error {}", reply->major_code,
                        reply->error_code);
      warned_ = true;
    }
    return !reply;
  }

  const XcbApi& api_ = xcb_api();
  std::unique_ptr<xcb_connection_t, decltype(&::xcb_disconnect)> connection_;
  xcb_screen_t* screen_ = nullptr;
  bool warned_ = false;
};

inline bool desktop_work_area(int* width, int* height) {
  if (width == nullptr || height == nullptr || std::getenv("DISPLAY") == nullptr) {
    return false;
  }
  PlacementConnection connection;
  if (!connection.ready()) {
    return false;
  }
  const auto area = connection.work_area();
  *width = area.width;
  *height = area.height;
  return true;
}

inline void place_window(const std::string& title, WindowCorner corner) {
  if (std::getenv("DISPLAY") == nullptr) {
    HOLOSCAN_LOG_WARN("window_place: cannot move '{}': DISPLAY is unset", title);
    return;
  }
  PlacementConnection connection;
  if (!connection.ready()) {
    HOLOSCAN_LOG_WARN("window_place: cannot move '{}': X11 connection unavailable", title);
    return;
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
  do {
    if (connection.place(title, corner)) {
      return;
    }
    if (connection.failed()) {
      HOLOSCAN_LOG_WARN("window_place: cannot move '{}': X11 connection failed", title);
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  } while (std::chrono::steady_clock::now() < deadline);
  HOLOSCAN_LOG_WARN("window_place: no window titled '{}' after 1 s; left unmoved", title);
}
#else
inline bool desktop_work_area(int*, int*) {
  return false;
}

inline void place_window(const std::string& title, WindowCorner) {
  HOLOSCAN_LOG_WARN("window_place: cannot move '{}': built without XCB headers", title);
}
#endif

}  // namespace x11_place_detail

inline bool desktop_work_area(int* width, int* height) {
  return x11_place_detail::desktop_work_area(width, height);
}

// The native window maps asynchronously. Keep placement off the graph thread.
inline void spawn_place_window_bottom_left(const std::string& title) {
  static std::mutex mu;
  static bool started = false;
  std::lock_guard<std::mutex> lock(mu);
  if (started) {
    return;
  }
  started = true;
  std::thread([title] {
    x11_place_detail::place_window(title, x11_place_detail::WindowCorner::kBottomLeft);
  }).detach();
}

inline void spawn_place_window_top_left(const std::string& title) {
  static std::mutex mu;
  static bool started = false;
  std::lock_guard<std::mutex> lock(mu);
  if (started) {
    return;
  }
  started = true;
  std::thread([title] {
    x11_place_detail::place_window(title, x11_place_detail::WindowCorner::kTopLeft);
  }).detach();
}
