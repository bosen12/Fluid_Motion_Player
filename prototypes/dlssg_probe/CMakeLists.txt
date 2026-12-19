cmake_minimum_required(VERSION 3.24)
project(dlssg_probe CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# nvsdk_ngx_d.lib is built against the dynamic CRT.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")

set(TP ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
set(DLSS ${TP}/dlss_sdk_310.9.16)
if(NOT EXISTS ${DLSS}/include/nvsdk_ngx.h)
  message(FATAL_ERROR "SDKs missing: run fetch_sdks.ps1 first")
endif()

add_library(dlssg_core STATIC src/dlssg_core.cpp)
target_include_directories(dlssg_core PUBLIC src PRIVATE ${DLSS}/include ${TP}/nvof)
target_link_libraries(dlssg_core PUBLIC ${DLSS}/lib/nvsdk_ngx_d.lib d3d12 dxgi d3dcompiler)
target_compile_definitions(dlssg_core PRIVATE UNICODE _UNICODE)
target_compile_options(dlssg_core PRIVATE /W4 /permissive-)

add_executable(dlssg_probe src/probe_main.cpp)
target_link_libraries(dlssg_probe PRIVATE dlssg_core)

add_library(dlssg MODULE src/vs_plugin.cpp)
target_include_directories(dlssg PRIVATE ${TP}/vapoursynth)
target_link_libraries(dlssg PRIVATE dlssg_core)

# NGX looks for the feature DLL in the paths it is given; the probe gives the
# directory of the module that loaded it, so keep the runtime beside both.
foreach(t dlssg_probe dlssg)
  add_custom_command(TARGET ${t} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DLSS}/lib/nvngx_dlssg.dll $<TARGET_FILE_DIR:${t}>)
endforeach()
