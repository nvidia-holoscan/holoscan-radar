# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(fmcw_doppler_processor_op fmcw_doppler_processor_op.cu)
add_library(holoscan::fmcw_doppler_processor_op
    ALIAS fmcw_doppler_processor_op)

target_include_directories(fmcw_doppler_processor_op PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/operators>
    $<INSTALL_INTERFACE:include>)

target_link_libraries(fmcw_doppler_processor_op
    PUBLIC
        holoscan::core
        holoscan::radar_common
        holoscan::radar_schemas
    PRIVATE
        matx::matx)

holoscan_radar_set_library_properties(fmcw_doppler_processor_op)

install(TARGETS fmcw_doppler_processor_op
    EXPORT holoscan_radar_targets
)

include(GNUInstallDirs)
# The include/ tree mirrors the installed header layout.
install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
