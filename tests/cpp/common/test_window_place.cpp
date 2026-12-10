// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <X11/Xatom.h>
#include <X11/Xlib.h>

// Xlib macros collide with GoogleTest identifiers.
#undef Bool
#undef None
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "radar_app/sar/window_place.hpp"

namespace {
namespace xp = x11_place_detail;
constexpr auto kTitle = "Radar placement regression";

class WindowPropertyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_NE(display_, nullptr);
    root_ = XDefaultRootWindow(display_.get());
    live_ = XCreateSimpleWindow(display_.get(), root_, 200, 200, 32, 32, 0, 0, 0);
    XStoreName(display_.get(), live_, kTitle);
    XMapWindow(display_.get(), live_);
    ASSERT_TRUE(placement_.ready());
  }

  void TearDown() override {
    if (display_) {
      XDeleteProperty(display_.get(), root_, XInternAtom(display_.get(), "_NET_WORKAREA", False));
      XDeleteProperty(display_.get(), root_,
                      XInternAtom(display_.get(), "_NET_CLIENT_LIST", False));
      XSync(display_.get(), False);
    }
  }

  template <typename T>
  void set_property(Window window, const char* name, Atom type, int format, const T& values) {
    XChangeProperty(display_.get(), window, XInternAtom(display_.get(), name, False), type, format,
                    PropModeReplace, reinterpret_cast<const unsigned char*>(values.data()),
                    static_cast<int>(values.size()));
    XSync(display_.get(), False);
  }

  std::tuple<int, int> position() {
    XWindowAttributes attributes{};
    EXPECT_TRUE(XGetWindowAttributes(display_.get(), live_, &attributes));
    return {attributes.x, attributes.y};
  }

  void expect_screen_area() {
    const auto area = placement_.work_area();
    const auto screen = DefaultScreen(display_.get());
    EXPECT_EQ(std::make_tuple(area.x, area.y, area.width, area.height),
              std::make_tuple(0, 0, XDisplayWidth(display_.get(), screen),
                              XDisplayHeight(display_.get(), screen)));
  }

  void expect_no_clients() {
    EXPECT_FALSE(placement_.place(kTitle, xp::WindowCorner::kTopLeft));
    EXPECT_EQ(position(), std::make_tuple(200, 200));
  }

  const std::unique_ptr<Display, decltype(&XCloseDisplay)> display_{XOpenDisplay(nullptr),
                                                                    XCloseDisplay};
  Window root_ = 0;
  Window live_ = 0;
  xp::PlacementConnection placement_;
};

TEST_F(WindowPropertyTest, RejectsMissingWrongTypeAndMalformedProperties) {
  expect_screen_area();
  expect_no_clients();

  set_property(root_, "_NET_WORKAREA", XA_CARDINAL, 8, std::array<unsigned char, 4>{1, 2, 3, 4});
  expect_screen_area();
  set_property(root_, "_NET_WORKAREA", XA_CARDINAL, 16, std::array<uint16_t, 4>{1, 2, 3, 4});
  expect_screen_area();
  set_property(root_, "_NET_WORKAREA", XA_WINDOW, 32, std::array<Window, 4>{1, 2, 3, 4});
  expect_screen_area();
  set_property(root_, "_NET_WORKAREA", XA_CARDINAL, 32, std::array<Window, 3>{1, 2, 3});
  expect_screen_area();

  const std::array<Window, 1> clients{live_};
  set_property(root_, "_NET_CLIENT_LIST", XA_CARDINAL, 32, clients);
  expect_no_clients();
}

TEST_F(WindowPropertyTest, RejectsWorkAreaBeyondInt32) {
  set_property(root_, "_NET_WORKAREA", XA_CARDINAL, 32,
               std::array<Window, 4>{0, 0, 0x80000000UL, 480});
  expect_screen_area();
  set_property(root_, "_NET_WORKAREA", XA_CARDINAL, 32,
               std::array<Window, 4>{0x80000000UL, 0, 600, 480});
  expect_screen_area();
}

TEST_F(WindowPropertyTest, ScansReturnedPrefixOfLongClientList) {
  set_property(root_, "_NET_CLIENT_LIST", XA_WINDOW, 32, std::vector<Window>(1025, live_));
  ASSERT_TRUE(placement_.place(kTitle, xp::WindowCorner::kTopLeft));
  EXPECT_EQ(position(), std::make_tuple(0, 0));
}

TEST_F(WindowPropertyTest, UsesFirstWorkAreaAndValidFrameExtents) {
  set_property(root_, "_NET_WORKAREA", XA_CARDINAL, 32,
               std::array<Window, 8>{12, 34, 600, 480, 0, 0, 640, 480});
  const auto area = placement_.work_area();
  EXPECT_EQ(std::make_tuple(area.x, area.y, area.width, area.height),
            std::make_tuple(12, 34, 600, 480));

  set_property(root_, "_NET_CLIENT_LIST", XA_WINDOW, 32, std::array<Window, 1>{live_});
  set_property(live_, "_NET_FRAME_EXTENTS", XA_CARDINAL, 16, std::array<uint16_t, 4>{1, 2, 30, 4});
  ASSERT_TRUE(placement_.place(kTitle, xp::WindowCorner::kBottomLeft));
  EXPECT_EQ(position(), std::make_tuple(12, 34 + 480 - 32));

  set_property(live_, "_NET_FRAME_EXTENTS", XA_CARDINAL, 32, std::array<Window, 4>{1, 2, 30, 4});
  ASSERT_TRUE(placement_.place(kTitle, xp::WindowCorner::kBottomLeft));
  EXPECT_EQ(position(), std::make_tuple(12, 34 + 480 - 32 - 30 - 4));
}

TEST_F(WindowPropertyTest, SkipsDestroyedClientAndMovesLiveMatch) {
  const auto stale = XCreateSimpleWindow(display_.get(), root_, 0, 0, 32, 32, 0, 0, 0);
  const auto other = XCreateSimpleWindow(display_.get(), root_, 0, 0, 32, 32, 0, 0, 0);
  XStoreName(display_.get(), other, "Unrelated window");
  XDestroyWindow(display_.get(), stale);
  set_property(root_, "_NET_CLIENT_LIST", XA_WINDOW, 32,
               std::array<Window, 3>{stale, other, live_});

  ASSERT_TRUE(placement_.place(kTitle, xp::WindowCorner::kTopLeft));
  EXPECT_EQ(position(), std::make_tuple(0, 0));
}

TEST_F(WindowPropertyTest, IgnoresLegacyTitleWhenModernTitleDiffers) {
  const auto decoy = XCreateSimpleWindow(display_.get(), root_, 300, 300, 32, 32, 0, 0, 0);
  XStoreName(display_.get(), decoy, kTitle);
  set_property(decoy, "_NET_WM_NAME", XInternAtom(display_.get(), "UTF8_STRING", False), 8,
               std::string("Other"));
  XMapWindow(display_.get(), decoy);
  set_property(root_, "_NET_CLIENT_LIST", XA_WINDOW, 32, std::array<Window, 2>{decoy, live_});

  ASSERT_TRUE(placement_.place(kTitle, xp::WindowCorner::kTopLeft));
  EXPECT_EQ(position(), std::make_tuple(0, 0));
  XWindowAttributes attributes{};
  ASSERT_TRUE(XGetWindowAttributes(display_.get(), decoy, &attributes));
  EXPECT_EQ(std::make_tuple(attributes.x, attributes.y), std::make_tuple(300, 300));
}
}  // namespace
