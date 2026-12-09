# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(esprit_estimator_op
    esprit_estimator_op.cu)
add_library(holoscan::esprit_estimator_op ALIAS esprit_estimator_op)

target_include_directories(esprit_estimator_op PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/operators>
    $<INSTALL_INTERFACE:include>)

target_link_libraries(esprit_estimator_op
    PUBLIC
        holoscan::core
        holoscan::radar_common
        holoscan::radar_common_spatial_smoothing
        holoscan::radar_common_source_count
        holoscan::radar_schemas
    PRIVATE
        matx::matx
        CUDA::cusolver)

holoscan_radar_set_library_properties(esprit_estimator_op)

install(TARGETS esprit_estimator_op
    EXPORT holoscan_radar_targets
)

include(GNUInstallDirs)
# The include/ tree mirrors the installed header layout.
install(DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
