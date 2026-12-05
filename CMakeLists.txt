cmake_minimum_required(VERSION 3.16)
project(attrkit-infer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# TensorRT 引擎组件（src/trt_yolo26_attr.*）不经 CMake 默认构建：
# 它依赖用户自备的 TensorRT/CUDA 环境，README 提供 SDL 手工构建说明。
# 本 CMake 只管 ONNX Runtime 组件与测试。

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)

set(ONNXRUNTIME_ROOT "" CACHE PATH "onnxruntime install prefix")
find_library(ONNXRUNTIME_LIB onnxruntime HINTS ${ONNXRUNTIME_ROOT}/lib)
if(NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "onnxruntime library not found; set -DONNXRUNTIME_ROOT=<prefix> (e.g. brew --prefix onnxruntime)")
endif()
# 兼容两种头文件布局：include/ 直下（官方 tgz）或 include/onnxruntime/（Homebrew）
if(EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
    set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include")
elseif(EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime/onnxruntime_cxx_api.h")
    set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include/onnxruntime")
else()
    message(FATAL_ERROR "onnxruntime headers not found under ${ONNXRUNTIME_ROOT}/include")
endif()

add_executable(onnx_demo
    src/onnx_yolo26_attr.cpp
    src/main_onnx_demo.cpp
)
target_include_directories(onnx_demo PRIVATE ${ONNXRUNTIME_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(onnx_demo PRIVATE ${OpenCV_LIBS} ${ONNXRUNTIME_LIB})

enable_testing()
# ASAN/桩测试：不需要 onnxruntime，只链接 OpenCV（TensorRT 头用 tests/stubs 手写桩替代）
add_executable(test_tensor_asan tests/test_tensor_asan.cpp)
target_include_directories(test_tensor_asan PRIVATE tests/stubs ${OpenCV_INCLUDE_DIRS})
target_link_libraries(test_tensor_asan PRIVATE ${OpenCV_LIBS})
add_test(NAME tensor_asan COMMAND test_tensor_asan)
