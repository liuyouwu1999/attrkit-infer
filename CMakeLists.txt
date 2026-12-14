cmake_minimum_required(VERSION 3.16)
project(attrkit-infer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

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

# 统一库：对外只暴露 include/attrkit/detector.hpp 的 attrkit::Detector 门面，
# ONNX Runtime 后端默认编入；TensorRT 后端以 -DATTRKIT_WITH_TENSORRT=ON 开启
# （需自备 CUDA + TensorRT SDK，用 -DTENSORRT_INCLUDE_DIR/-DTENSORRT_LIB 指定路径）。
option(ATTRKIT_WITH_TENSORRT "Build TensorRT backend into the attrkit library (needs CUDA + TensorRT SDK)" OFF)

add_library(attrkit STATIC
    src/attrkit_detector.cpp
    src/onnx_yolo26_attr.cpp
    src/onnx_yolo26_seg_attr.cpp
)
target_include_directories(attrkit
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS}
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${ONNXRUNTIME_INCLUDE_DIR}
)
target_link_libraries(attrkit PUBLIC ${OpenCV_LIBS} PRIVATE ${ONNXRUNTIME_LIB})

if(ATTRKIT_WITH_TENSORRT)
    set(TENSORRT_INCLUDE_DIR "" CACHE PATH "TensorRT SDK include directory")
    set(TENSORRT_LIB "" CACHE FILEPATH "TensorRT libnvinfer library file")
    if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIB)
        message(FATAL_ERROR "ATTRKIT_WITH_TENSORRT=ON requires -DTENSORRT_INCLUDE_DIR=<dir> and -DTENSORRT_LIB=<libnvinfer>")
    endif()
    target_compile_definitions(attrkit PUBLIC ATTRKIT_WITH_TENSORRT)
    target_sources(attrkit PRIVATE src/trt_yolo26_attr.cpp src/trt_yolo26_seg_attr.cpp)
    target_include_directories(attrkit PRIVATE ${TENSORRT_INCLUDE_DIR})
    target_link_libraries(attrkit PRIVATE ${TENSORRT_LIB})
    # pip tensorrt_libs 只带带版本号的 .so.10，find_library 匹配不到，直接 glob
    get_filename_component(_trt_lib_dir "${TENSORRT_LIB}" DIRECTORY)
    file(GLOB _trt_plugin_lib "${_trt_lib_dir}/libnvinfer_plugin.so*")
    if(_trt_plugin_lib)
        list(GET _trt_plugin_lib 0 TENSORRT_PLUGIN_LIB)
        target_link_libraries(attrkit PRIVATE ${TENSORRT_PLUGIN_LIB})
    endif()
    # TRT 源码包含 <cuda_runtime.h>；CUDA 头与 cudart 随 CUDAToolkit 提供
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        target_include_directories(attrkit PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
        target_link_libraries(attrkit PRIVATE CUDA::cudart)
    endif()
    add_executable(trt_engine_demo src/trt_engine_demo.cpp)
    target_link_libraries(trt_engine_demo PRIVATE attrkit)
    add_executable(trt_seg_demo src/main_trt_seg_demo.cpp)
    target_link_libraries(trt_seg_demo PRIVATE attrkit)
endif()

add_executable(onnx_demo src/main_onnx_demo.cpp)
target_link_libraries(onnx_demo PRIVATE attrkit)

# 分割属性 CLI（parity leg3 / 冒烟）：门面自动路由 seg 引擎，JSON 含掩码 RLE
add_executable(seg_demo src/main_seg_demo.cpp)
target_link_libraries(seg_demo PRIVATE attrkit)

enable_testing()
# CI 以 Release 构建测试：-UNDEBUG 排在 CMAKE_CXX_FLAGS_RELEASE 的 -DNDEBUG 之后，保持 assert 生效
# ASAN/桩测试：不需要 onnxruntime，只链接 OpenCV（TensorRT 头用 tests/stubs 手写桩替代）
add_executable(test_tensor_asan tests/test_tensor_asan.cpp)
target_include_directories(test_tensor_asan PRIVATE tests/stubs ${OpenCV_INCLUDE_DIRS})
target_link_libraries(test_tensor_asan PRIVATE ${OpenCV_LIBS})
target_compile_options(test_tensor_asan PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-UNDEBUG>)
add_test(NAME tensor_asan COMMAND test_tensor_asan)

add_executable(test_onnx_nms
    tests/test_onnx_nms.cpp
    src/onnx_yolo26_attr.cpp
)
target_include_directories(test_onnx_nms PRIVATE ${CMAKE_SOURCE_DIR}/src ${ONNXRUNTIME_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(test_onnx_nms PRIVATE ${OpenCV_LIBS} ${ONNXRUNTIME_LIB})
target_compile_options(test_onnx_nms PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-UNDEBUG>)
add_test(NAME onnx_nms COMMAND test_onnx_nms)

# 门面冒烟：真实模型走 attrkit::Detector，验证检测数与 softmax 置信度语义
add_executable(test_facade_onnx tests/test_facade_onnx.cpp)
target_link_libraries(test_facade_onnx PRIVATE attrkit)
target_compile_definitions(test_facade_onnx PRIVATE ATTRKIT_EXAMPLES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/examples")
target_compile_options(test_facade_onnx PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-UNDEBUG>)
add_test(NAME facade_onnx COMMAND test_facade_onnx)

# 门面分割冒烟：未训练 seg attr 固定件，验证 seg 路由/掩码结构/属性解码
add_executable(test_facade_seg_onnx tests/test_facade_seg_onnx.cpp)
target_link_libraries(test_facade_seg_onnx PRIVATE attrkit)
target_compile_definitions(test_facade_seg_onnx PRIVATE ATTRKIT_EXAMPLES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/examples")
target_compile_options(test_facade_seg_onnx PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-UNDEBUG>)
add_test(NAME facade_seg_onnx COMMAND test_facade_seg_onnx)
