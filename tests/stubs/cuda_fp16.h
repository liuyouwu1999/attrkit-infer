#pragma once
// 仅用于 host 侧编译/内存安全测试: 数值转换为占位实现, 不参与数值断言
struct __half {
    unsigned short bits;
};
inline __half __float2half(float v) {
    __half h;
    h.bits = static_cast<unsigned short>(v);
    return h;
}
inline float __half2float(__half h) { return static_cast<float>(h.bits); }
