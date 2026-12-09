# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(fmcw_range_doppler_processor_op
    fmcw_range_doppler_processor_op.cu)
add_library(holoscan::fmcw_range_doppler_processor_op
    ALIAS fmcw_range_doppler_processor_op)

target_include_directories(fmcw_range_doppler_processor_op PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/operators>
    $<INSTALL_INTERFACE:include>)

# Links the split operators: the fused compute() calls their stage
# functions (range_stage.hpp / clutter_stage.hpp / doppler_stage.hpp),
# which is what guarantees split-vs-fused parity by construction.
target_link_libraries(fmcw_range_doppler_processor_op
    PUBLIC
        holoscan::core
        holoscan::radar_common
        holoscan::radar_schemas
    PRIVATE
        holoscan::fmcw_range_processor_op
        holoscan::clutter_filter_op
        holoscan::fmcw_doppler_processor_op
        matx::matx)

holoscan_radar_set_library_properties(fmcw_range_doppler_processor_op)

install(TARGETS fmcw_range_doppler_processor_op
    EXPORT holoscan_radar_targets
)

include(GNUInstallDirs)
# The include/ tree mirrors the installed header layout.
install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
