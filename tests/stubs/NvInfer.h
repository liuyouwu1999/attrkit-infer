#pragma once
#include <cstddef>
#include "cuda_runtime.h"
namespace nvinfer1 {
class ICudaEngine;        // 前向声明: IRuntime/ICudaEngine/IExecutionContext 返回类型互相引用
class IExecutionContext;
enum class Severity { kINTERNAL_ERROR = 0, kERROR, kWARNING, kINFO, kVERBOSE };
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
class IRuntime {
public:
    virtual ~IRuntime() = default;
    virtual ICudaEngine* deserializeCudaEngine(const void*, size_t, void*) { return nullptr; }
    void destroy() { delete this; }
};
class ICudaEngine {
public:
    virtual ~ICudaEngine() = default;
    virtual int getNbBindings() const { return 0; }
    virtual bool bindingIsInput(int) const { return false; }
    virtual const char* getBindingName(int) const { return ""; }
    virtual DataType getBindingDataType(int) const { return DataType::kFLOAT; }
    virtual Dims getBindingDimensions(int) const { return Dims{}; }
    virtual IExecutionContext* createExecutionContext() { return nullptr; }
    void destroy() { delete this; }
};
class IExecutionContext {
public:
    virtual ~IExecutionContext() = default;
    virtual bool setBindingDimensions(int, Dims) { return true; }
    virtual Dims getBindingDimensions(int) const { return Dims{}; }
    virtual bool enqueueV2(void* const*, cudaStream_t, void*) { return true; }
    void destroy() { delete this; }
};
inline IRuntime* createInferRuntime(ILogger&) { return nullptr; }
}  // namespace nvinfer1
using Severity = nvinfer1::Severity;  // 兼容生产代码 TrtLogger::log 中未限定名称的 Severity
