#include "trt_yolo26_seg_attr.h"

#include <cuda_runtime.h>
#include <NvInfer.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace yolo26_seg_trt {
namespace {

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        const cudaError_t _e = (expr);                                          \
        if (_e != cudaSuccess) {                                                \
            std::cout << "[ERR] cuda " << #expr << ": "                         \
                      << cudaGetErrorString(_e) << std::endl;                   \
            return false;                                                       \
        }                                                                       \
    } while (0)

class TrtLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cout << "[TRT] " << msg << std::endl;
        }
    }
};

template <typename T>
struct TrtDeleter {
    void operator()(T* p) const {
        if (p) {
            delete p;
        }
    }
};

inline float iou_rect(const cv::Rect& a, const cv::Rect& b) {
    int xx1 = std::max(a.x, b.x);
    int yy1 = std::max(a.y, b.y);
    int xx2 = std::min(a.x + a.width, b.x + b.width);
    int yy2 = std::min(a.y + a.height, b.y + b.height);
    int w = std::max(0, xx2 - xx1);
    int h = std::max(0, yy2 - yy1);
    float inter = static_cast<float>(w * h);
    float uni = static_cast<float>(a.area() + b.area() - inter);
    return uni <= 0.0f ? 0.0f : inter / uni;
}

inline float sigmoidf(float v) {
    return 1.0f / (1.0f + std::exp(-v));
}

// 与 ONNX seg 引擎同一 INI 格式与容错约定
struct AttrDefRec {
    std::string name;
    std::vector<std::string> values;
};

bool load_attr_ini(const std::string& path, std::map<int, std::vector<AttrDefRec>>& out) {
    std::ifstream file(path);
    if (!file.is_open()) {
        return false;
    }
    int current_class = -1;
    std::string line;
    while (std::getline(file, line)) {
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == ';' || line[first] == '#') {
            continue;
        }
        const auto last = line.find_last_not_of(" \t\r");
        const std::string content = line.substr(first, last - first + 1);
        if (!content.empty() && content.front() == '[' && content.back() == ']') {
            const std::string section = content.substr(1, content.size() - 2);
            current_class = section.rfind("class_", 0) == 0 ? std::atoi(section.c_str() + 6) : -1;
            continue;
        }
        if (current_class < 0) {
            continue;
        }
        const auto eq = content.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        const std::string key = content.substr(0, eq);
        const std::string value = content.substr(eq + 1);
        if (key.rfind("attr", 0) != 0) {
            continue;
        }
        const auto us = key.find('_', 4);
        if (us == std::string::npos) {
            continue;
        }
        const size_t idx = static_cast<size_t>(std::atoi(key.c_str() + 4));
        const std::string field = key.substr(us + 1);
        auto& defs = out[current_class];
        if (defs.size() <= idx) {
            defs.resize(idx + 1);
        }
        if (field == "name") {
            defs[idx].name = value;
        } else if (field == "values" && !value.empty()) {
            std::string token;
            std::istringstream stream(value);
            while (std::getline(stream, token, ',')) {
                defs[idx].values.push_back(token);
            }
        }
    }
    return true;
}

}  // namespace

struct YOLO26SegTrtEngine::Impl {
    TrtLogger logger;
    std::unique_ptr<nvinfer1::IRuntime, TrtDeleter<nvinfer1::IRuntime>> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine, TrtDeleter<nvinfer1::ICudaEngine>> engine;
    std::unique_ptr<nvinfer1::IExecutionContext, TrtDeleter<nvinfer1::IExecutionContext>> context;
    cudaStream_t stream = nullptr;

    cv::Size input_size{416, 416};
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;   // 全部输出张量名（按引擎顺序）
    std::vector<std::vector<int64_t>> output_shapes;
    std::vector<void*> input_dev;            // 与 input_names 对齐
    std::vector<void*> output_dev;           // 与 output_names 对齐
    std::vector<std::vector<float>> output_host;

    std::vector<std::string> class_names;
    std::map<int, std::vector<AttrDefRec>> attr_defs;

    ~Impl() {
        if (stream) {
            cudaStreamDestroy(stream);
        }
        for (void* p : input_dev) {
            if (p) cudaFree(p);
        }
        for (void* p : output_dev) {
            if (p) cudaFree(p);
        }
    }
};

YOLO26SegTrtEngine::YOLO26SegTrtEngine() = default;
YOLO26SegTrtEngine::~YOLO26SegTrtEngine() = default;

bool YOLO26SegTrtEngine::looks_like_seg_engine(const std::string& engine_path, int device_id) {
    YOLO26SegTrtEngine probe;
    // 复用 init 的反序列化路径但只看输出名；init 失败一律按「不是 seg」处理
    if (!probe.init(engine_path, "", device_id, "")) {
        return false;
    }
    for (const auto& name : probe.impl_->output_names) {
        if (name.find("proto") != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool YOLO26SegTrtEngine::init(const std::string& engine_path,
                              const std::string& labels_path,
                              int device_id,
                              const std::string& attr_ini_path) {
    impl_ = std::make_unique<Impl>();
    CUDA_CHECK(cudaSetDevice(device_id));
    CUDA_CHECK(cudaStreamCreate(&impl_->stream));

    std::ifstream file(engine_path, std::ios::binary);
    if (!file.is_open()) {
        std::cout << "[ERR] cannot open engine file: " << engine_path << std::endl;
        return false;
    }
    const std::string data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

    impl_->runtime.reset(nvinfer1::createInferRuntime(impl_->logger));
#if NV_TENSORRT_MAJOR >= 10
    impl_->engine.reset(impl_->runtime->deserializeCudaEngine(data.data(), data.size()));
#else
    impl_->engine.reset(impl_->runtime->deserializeCudaEngine(data.data(), data.size(), nullptr));
#endif
    if (!impl_->engine) {
        std::cout << "[ERR] failed to deserialize TensorRT engine" << std::endl;
        return false;
    }
    impl_->context.reset(impl_->engine->createExecutionContext());
    if (!impl_->context) {
        std::cout << "[ERR] failed to create execution context" << std::endl;
        return false;
    }

#if NV_TENSORRT_MAJOR >= 10
    const int32_t nb_io = impl_->engine->getNbIOTensors();
    for (int32_t i = 0; i < nb_io; ++i) {
        const char* name = impl_->engine->getIOTensorName(i);
        const auto mode = impl_->engine->getTensorIOMode(name);
        const auto dims = impl_->engine->getTensorShape(name);
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            impl_->input_names.push_back(name);
            if (dims.nbDims == 4 && dims.d[2] > 0 && dims.d[3] > 0) {
                impl_->input_size = cv::Size(static_cast<int>(dims.d[3]), static_cast<int>(dims.d[2]));
            }
        } else {
            impl_->output_names.push_back(name);
            std::vector<int64_t> shape;
            int64_t numel = 1;
            for (int d = 0; d < dims.nbDims; ++d) {
                shape.push_back(dims.d[d]);
                numel *= dims.d[d];
            }
            impl_->output_shapes.push_back(shape);
            void* dev = nullptr;
            CUDA_CHECK(cudaMalloc(&dev, static_cast<size_t>(numel) * sizeof(float)));
            impl_->output_dev.push_back(dev);
            impl_->output_host.emplace_back(static_cast<size_t>(numel));
        }
    }
#else
    const int nb = impl_->engine->getNbBindings();
    for (int i = 0; i < nb; ++i) {
        const char* name = impl_->engine->getBindingName(i);
        const auto dims = impl_->engine->getBindingDimensions(i);
        if (impl_->engine->bindingIsInput(i)) {
            impl_->input_names.push_back(name);
            if (dims.nbDims == 4 && dims.d[2] > 0 && dims.d[3] > 0) {
                impl_->input_size = cv::Size(static_cast<int>(dims.d[3]), static_cast<int>(dims.d[2]));
            }
        } else {
            impl_->output_names.push_back(name);
            std::vector<int64_t> shape;
            int64_t numel = 1;
            for (int d = 0; d < dims.nbDims; ++d) {
                shape.push_back(dims.d[d]);
                numel *= dims.d[d];
            }
            impl_->output_shapes.push_back(shape);
            void* dev = nullptr;
            CUDA_CHECK(cudaMalloc(&dev, static_cast<size_t>(numel) * sizeof(float)));
            impl_->output_dev.push_back(dev);
            impl_->output_host.emplace_back(static_cast<size_t>(numel));
        }
    }
#endif

    const size_t in_numel = static_cast<size_t>(impl_->input_size.width) *
                            impl_->input_size.height * 3;
    for (size_t i = 0; i < impl_->input_names.size(); ++i) {
        void* dev = nullptr;
        CUDA_CHECK(cudaMalloc(&dev, in_numel * sizeof(float)));
        impl_->input_dev.push_back(dev);
    }

    if (!labels_path.empty()) {
        std::ifstream labels_file(labels_path);
        std::string line;
        while (std::getline(labels_file, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
                line.pop_back();
            }
            if (!line.empty()) {
                impl_->class_names.push_back(line);
            }
        }
    }

    if (!attr_ini_path.empty()) {
        if (!load_attr_ini(attr_ini_path, impl_->attr_defs)) {
            throw std::runtime_error("attr ini load failed: " + attr_ini_path);
        }
    } else {
        const char* ini_env = std::getenv("YOLO26_ATTR_INI");
        if (ini_env && ini_env[0] != '\0') {
            load_attr_ini(ini_env, impl_->attr_defs);
        } else {
            load_attr_ini("cfg/attr.ini", impl_->attr_defs);
        }
    }
    return true;
}

bool YOLO26SegTrtEngine::infer(const cv::Mat& frame_bgr, std::vector<SegDetection>& detections,
                               ProfileInfo* profile) {
    detections.clear();
    if (!impl_ || frame_bgr.empty()) {
        return false;
    }
    Impl& impl = *impl_;
    const int iw = impl.input_size.width;
    const int ih = impl.input_size.height;
    const auto t0 = std::chrono::steady_clock::now();

    // letterbox：与 ONNX seg 引擎逐行同口径（scale≤1、round、±0.1、114、BGR→RGB、/255）
    const float r = std::min(static_cast<float>(ih) / frame_bgr.rows,
                             static_cast<float>(iw) / frame_bgr.cols) < 1.0f
                        ? std::min(static_cast<float>(ih) / frame_bgr.rows,
                                   static_cast<float>(iw) / frame_bgr.cols)
                        : 1.0f;
    const int new_w = static_cast<int>(std::round(frame_bgr.cols * r));
    const int new_h = static_cast<int>(std::round(frame_bgr.rows * r));
    const int dw = iw - new_w;
    const int dh = ih - new_h;
    const int pad_left = static_cast<int>(std::round(dw / 2.0f - 0.1f));
    const int pad_top = static_cast<int>(std::round(dh / 2.0f - 0.1f));
    cv::Mat resized;
    cv::resize(frame_bgr, resized, cv::Size(new_w, new_h));
    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, pad_top, dh - pad_top, pad_left, dw - pad_left,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.0f / 255.0f);

    std::vector<float> blob(static_cast<size_t>(3) * ih * iw);
    std::vector<cv::Mat> channels(3);
    for (int c = 0; c < 3; ++c) {
        channels[c] = cv::Mat(ih, iw, CV_32FC1, blob.data() + static_cast<size_t>(c) * ih * iw);
    }
    cv::split(rgb, channels);
    const auto t1 = std::chrono::steady_clock::now();
    if (profile) {
        profile->preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // H2D + 推理 + D2H（TRT 10/11 与 TRT 8 双路径）
    CUDA_CHECK(cudaMemcpyAsync(impl.input_dev[0], blob.data(),
                               blob.size() * sizeof(float), cudaMemcpyHostToDevice, impl.stream));
    const auto t2 = std::chrono::steady_clock::now();
#if NV_TENSORRT_MAJOR >= 10
    if (!impl.context->setTensorAddress(impl.input_names[0].c_str(), impl.input_dev[0])) {
        std::cout << "[ERR] setTensorAddress input failed" << std::endl;
        return false;
    }
    for (size_t i = 0; i < impl.output_names.size(); ++i) {
        if (!impl.context->setTensorAddress(impl.output_names[i].c_str(), impl.output_dev[i])) {
            std::cout << "[ERR] setTensorAddress output failed: " << impl.output_names[i] << std::endl;
            return false;
        }
    }
    if (!impl.context->enqueueV3(impl.stream)) {
        std::cout << "[ERR] enqueueV3 failed" << std::endl;
        return false;
    }
#else
    std::vector<void*> bindings;
    bindings.push_back(impl.input_dev[0]);
    for (size_t i = 0; i < impl.output_dev.size(); ++i) {
        bindings.push_back(impl.output_dev[i]);
    }
    if (!impl.context->enqueueV2(bindings.data(), impl.stream, nullptr)) {
        std::cout << "[ERR] enqueueV2 failed" << std::endl;
        return false;
    }
#endif
    CUDA_CHECK(cudaStreamSynchronize(impl.stream));
    const auto t3 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < impl.output_dev.size(); ++i) {
        CUDA_CHECK(cudaMemcpyAsync(impl.output_host[i].data(), impl.output_dev[i],
                                   impl.output_host[i].size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, impl.stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(impl.stream));
    const auto t4 = std::chrono::steady_clock::now();
    if (profile) {
        profile->h2d_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        profile->infer_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        profile->d2h_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
    }

    // 输出按名绑定（与 ONNX seg 引擎一致）
    int idx_det = -1, idx_attr = -1, idx_coeff = -1, idx_proto = -1;
    for (size_t i = 0; i < impl.output_names.size(); ++i) {
        const std::string& name = impl.output_names[i];
        if (name.find("attr") != std::string::npos) {
            idx_attr = static_cast<int>(i);
        } else if (name.find("coeff") != std::string::npos) {
            idx_coeff = static_cast<int>(i);
        } else if (name.find("proto") != std::string::npos) {
            idx_proto = static_cast<int>(i);
        } else {
            idx_det = static_cast<int>(i);
        }
    }
    if (idx_det < 0 || idx_attr < 0 || idx_coeff < 0 || idx_proto < 0) {
        std::cout << "[ERR] unexpected seg engine outputs" << std::endl;
        return false;
    }

    const std::vector<int64_t>& det_shape = impl.output_shapes[idx_det];
    if (det_shape.size() != 3 || det_shape[2] != 6) {
        std::cout << "[ERR] unexpected output0 shape" << std::endl;
        return false;
    }
    const int64_t rows = det_shape[1];
    const float* det_data = impl.output_host[idx_det].data();
    const std::vector<int64_t>& attr_shape = impl.output_shapes[idx_attr];
    const float* attr_data = impl.output_host[idx_attr].data();
    const int64_t attr_rows = attr_shape.size() >= 3 ? attr_shape[1] : 0;
    const int64_t attr_cols = attr_shape.size() >= 3 ? attr_shape[2] : 0;
    const std::vector<int64_t>& coeff_shape = impl.output_shapes[idx_coeff];
    const float* coeff_data = impl.output_host[idx_coeff].data();
    const int64_t coeff_rows_n = coeff_shape.size() >= 3 ? coeff_shape[1] : 0;
    const int64_t nm = coeff_shape.size() >= 3 ? coeff_shape[2] : 0;
    const std::vector<int64_t>& proto_shape = impl.output_shapes[idx_proto];
    const float* proto_data = impl.output_host[idx_proto].data();
    const int64_t ph = proto_shape.size() == 4 ? proto_shape[2] : 0;
    const int64_t pw = proto_shape.size() == 4 ? proto_shape[3] : 0;

    const int ow = frame_bgr.cols;
    const int oh = frame_bgr.rows;
    const auto t5 = std::chrono::steady_clock::now();

    for (int64_t i = 0; i < rows; ++i) {
        const float* ptr = det_data + i * 6;
        const float score = ptr[4];
        if (score < conf_threshold_) {
            continue;
        }
        const float x1 = ptr[0], y1 = ptr[1], x2 = ptr[2], y2 = ptr[3];
        const int cls = static_cast<int>(ptr[5]);
        const float fx = (x1 - pad_left) / r;
        const float fy = (y1 - pad_top) / r;
        const float fw = (x2 - x1) / r;
        const float fh = (y2 - y1) / r;
        const int x0 = std::max(0, static_cast<int>(std::round(fx)));
        const int y0 = std::max(0, static_cast<int>(std::round(fy)));
        const int xb = std::min(ow - 1, static_cast<int>(std::round(fx + fw)));
        const int yb = std::min(oh - 1, static_cast<int>(std::round(fy + fh)));

        SegDetection det;
        det.box = cv::Rect(x0, y0, std::max(0, xb - x0), std::max(0, yb - y0));
        det.confidence = score;
        det.class_id = cls;
        if (cls >= 0 && cls < static_cast<int>(impl.class_names.size())) {
            det.class_name = impl.class_names[static_cast<size_t>(cls)];
        }
        if (attr_rows > 0 && attr_cols > 0 && i < attr_rows) {
            auto it = impl.attr_defs.find(cls);
            if (it != impl.attr_defs.end() && !it->second.empty()) {
                const float* attr_ptr = attr_data + i * attr_cols;
                int total = 0;
                for (const auto& d : it->second) {
                    total += static_cast<int>(d.values.size());
                }
                if (total == static_cast<int>(attr_cols)) {
                    int offset = 0;
                    for (const auto& d : it->second) {
                        if (d.values.empty() || d.name.empty()) {
                            offset += static_cast<int>(d.values.size());
                            continue;
                        }
                        int best = 0;
                        float best_prob = 0.0f;
                        softmax_argmax(attr_ptr + offset, static_cast<int>(d.values.size()), best, best_prob);
                        det.attributes.push_back({d.name, best, d.values[static_cast<size_t>(best)], best_prob});
                        offset += static_cast<int>(d.values.size());
                    }
                }
            }
        }
        if (nm > 0 && ph > 0 && pw > 0 && i < coeff_rows_n) {
            // 掩码还原：与 ONNX seg 引擎 restore_mask 同公式
            float gx1 = x1 * static_cast<float>(pw) / iw;
            float gy1 = y1 * static_cast<float>(ph) / ih;
            float gx2 = x2 * static_cast<float>(pw) / iw;
            float gy2 = y2 * static_cast<float>(ph) / ih;
            const int ix1 = std::max(0, static_cast<int>(std::floor(gx1)));
            const int iy1 = std::max(0, static_cast<int>(std::floor(gy1)));
            const int ix2 = std::min(static_cast<int>(pw), std::max(1, static_cast<int>(std::ceil(gx2))));
            const int iy2 = std::min(static_cast<int>(ph), std::max(1, static_cast<int>(std::ceil(gy2))));
            if (ix2 > ix1 && iy2 > iy1) {
                cv::Mat region(iy2 - iy1, ix2 - ix1, CV_32FC1);
                for (int gy = iy1; gy < iy2; ++gy) {
                    float* dst = region.ptr<float>(gy - iy1);
                    const size_t row_base = static_cast<size_t>(gy) * pw;
                    for (int gx = ix1; gx < ix2; ++gx) {
                        float acc = 0.0f;
                        for (int k = 0; k < static_cast<int>(nm); ++k) {
                            acc += coeff_data[i * nm + k] *
                                   proto_data[static_cast<size_t>(k) * ph * pw + row_base + gx];
                        }
                        dst[gx - ix1] = sigmoidf(acc);
                    }
                }
                const int rx1 = std::max(0, static_cast<int>(std::floor(ix1 * iw / static_cast<float>(pw))));
                const int ry1 = std::max(0, static_cast<int>(std::floor(iy1 * ih / static_cast<float>(ph))));
                const int rx2 = std::min(iw, std::max(rx1 + 1, static_cast<int>(std::ceil(ix2 * iw / static_cast<float>(pw)))));
                const int ry2 = std::min(ih, std::max(ry1 + 1, static_cast<int>(std::ceil(iy2 * ih / static_cast<float>(ph)))));
                cv::Mat input_mask = cv::Mat::zeros(ih, iw, CV_32FC1);
                if (rx2 > rx1 && ry2 > ry1) {
                    cv::resize(region, input_mask(cv::Rect(rx1, ry1, rx2 - rx1, ry2 - ry1)),
                               cv::Size(rx2 - rx1, ry2 - ry1), 0, 0, cv::INTER_LINEAR);
                }
                const int vw = std::min(static_cast<int>(std::round(ow * r)), iw - pad_left);
                const int vh = std::min(static_cast<int>(std::round(oh * r)), ih - pad_top);
                cv::Mat orig_mask = cv::Mat::zeros(oh, ow, CV_32FC1);
                if (vw > 0 && vh > 0) {
                    cv::resize(input_mask(cv::Rect(pad_left, pad_top, vw, vh)), orig_mask,
                               cv::Size(ow, oh), 0, 0, cv::INTER_LINEAR);
                }
                cv::Mat out = cv::Mat::zeros(oh, ow, CV_8UC1);
                for (int y = det.box.y; y < det.box.y + det.box.height && y < oh; ++y) {
                    if (y < 0) continue;
                    const float* src = orig_mask.ptr<float>(y);
                    uchar* dstp = out.ptr<uchar>(y);
                    for (int x = det.box.x; x < det.box.x + det.box.width && x < ow; ++x) {
                        if (x < 0) continue;
                        dstp[x] = src[x] > 0.5f ? 255 : 0;
                    }
                }
                det.mask = out;
            }
        }
        detections.push_back(std::move(det));
    }

    if (!detections.empty()) {
        std::vector<SegDetection> nms_results;
        nms(detections, nms_threshold_, nms_results);
        detections = std::move(nms_results);
    }
    if (profile) {
        profile->post_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t5).count();
    }
    return true;
}

void YOLO26SegTrtEngine::softmax_argmax(const float* logits, int n, int& best_idx, float& best_prob) {
    best_idx = 0;
    if (n <= 0) {
        best_prob = 0.0f;
        return;
    }
    float max_val = logits[0];
    for (int i = 1; i < n; ++i) {
        if (logits[i] > max_val) {
            max_val = logits[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += std::exp(logits[i] - max_val);
    }
    best_prob = std::exp(logits[0] - max_val) / sum;
    for (int i = 1; i < n; ++i) {
        const float p = std::exp(logits[i] - max_val) / sum;
        if (p > best_prob) {
            best_prob = p;
            best_idx = i;
        }
    }
}

void YOLO26SegTrtEngine::nms(const std::vector<SegDetection>& detections,
                             float iou_threshold, std::vector<SegDetection>& out) {
    std::vector<int> order(detections.size());
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = static_cast<int>(i);
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return detections[static_cast<size_t>(a)].confidence > detections[static_cast<size_t>(b)].confidence;
    });
    std::vector<bool> suppressed(detections.size(), false);
    for (size_t ai = 0; ai < order.size(); ++ai) {
        const int i = order[ai];
        if (suppressed[static_cast<size_t>(i)]) {
            continue;
        }
        for (size_t bi = ai + 1; bi < order.size(); ++bi) {
            const int j = order[bi];
            if (suppressed[static_cast<size_t>(j)]) {
                continue;
            }
            if (detections[static_cast<size_t>(i)].class_id != detections[static_cast<size_t>(j)].class_id) {
                continue;
            }
            if (iou_rect(detections[static_cast<size_t>(i)].box, detections[static_cast<size_t>(j)].box) > iou_threshold) {
                suppressed[static_cast<size_t>(j)] = true;
            }
        }
    }
    for (int i : order) {
        if (!suppressed[static_cast<size_t>(i)]) {
            out.push_back(detections[static_cast<size_t>(i)]);
        }
    }
}

}  // namespace yolo26_seg_trt
