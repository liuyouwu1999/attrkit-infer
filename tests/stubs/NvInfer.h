#pragma once
#include <cstddef>
#include "cuda_runtime.h"
// 桩代表 TRT 10+ SDK：定义版本宏，使源码走 enqueueV3/setTensorAddress 现代路径
#define NV_TENSORRT_MAJOR 10
namespace nvinfer1 {
class ICudaEngine;        // 前向声明: IRuntime/ICudaEngine/IExecutionContext 返回类型互相引用
class IExecutionContext;
enum class Severity { kINTERNAL_ERROR = 0, kERROR, kWARNING, kINFO, kVERBOSE };
enum class TensorIOMode { kINPUT = 0, kOUTPUT = 1 };
class ILogger {
public:
    virtual ~ILogger() = default;
    virtual void log(Severity, const char*) = 0;
};
struct Dims {
    int nbDims{0};
    int d[8]{0};
};
enum class DataType { kFLOAT, kHALF, kINT8, kINT32 };
// 桩版本：TRT 10+ API（与 src/trt_yolo26_attr.cpp 的 NV_TENSORRT_MAJOR >= 10 路径配套）
class IRuntime {
public:
    virtual ~IRuntime() = default;
    virtual ICudaEngine* deserializeCudaEngine(const void*, size_t) { return nullptr; }
    void destroy() { delete this; }
};
class ICudaEngine {
public:
    virtual ~ICudaEngine() = default;
    virtual int getNbIOTensors() const { return 0; }
    virtual const char* getIOTensorName(int) const { return ""; }
    virtual TensorIOMode getTensorIOMode(const char*) const { return TensorIOMode::kINPUT; }
    virtual DataType getTensorDataType(const char*) const { return DataType::kFLOAT; }
    virtual Dims getTensorShape(const char*) const { return Dims{}; }
    virtual IExecutionContext* createExecutionContext() { return nullptr; }
    void destroy() { delete this; }
};
class IExecutionContext {
public:
    virtual ~IExecutionContext() = default;
    virtual bool setInputShape(const char*, Dims) { return true; }
    virtual Dims getTensorShape(const char*) const { return Dims{}; }
    virtual bool setTensorAddress(const char*, void*) { return true; }
    virtual bool enqueueV3(cudaStream_t) { return true; }
    void destroy() { delete this; }
};
inline IRuntime* createInferRuntime(ILogger&) { return nullptr; }
}  // namespace nvinfer1
using Severity = nvinfer1::Severity;  // 兼容生产代码 TrtLogger::log 中未限定名称的 Severity
