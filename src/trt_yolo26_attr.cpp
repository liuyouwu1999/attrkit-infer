#include "trt_yolo26_attr.h"

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <fstream>
#include <iostream>
#include <atomic>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <opencv2/imgproc.hpp>
#include <opencv2/core.hpp>
#include <cctype>
#include <unordered_map>

namespace yolo {
/**
 * @author liuyouwu1999
 * @date 2026/1/31
 * @brief YOLO26 检测 TensorRT 推理实现。
 * @details 仅依赖 TensorRT/CUDA/OpenCV，包含预处理、推理与检测后处理实现。
 */
namespace {

class TrtLogger : public nvinfer1::ILogger {
public:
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
#if NV_TENSORRT_MAJOR >= 10
            delete p;  // TRT 10 起 destroy() 移除，析构函数已公开
#else
            p->destroy();
#endif
        }
    }
};

static TrtLogger g_logger;

inline size_t volume(const nvinfer1::Dims& d) {
    size_t v = 1;
    for (int i = 0; i < d.nbDims; ++i) {
        v *= static_cast<size_t>(d.d[i]);
    }
    return v;
}

static std::string dims_to_string(const nvinfer1::Dims& d) {
    std::string s = "[";
    for (int i = 0; i < d.nbDims; ++i) {
        s += std::to_string(d.d[i]);
        if (i + 1 < d.nbDims) {
            s += ",";
        }
    }
    s += "]";
    return s;
}

static std::string to_lower(const std::string& s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

static std::string trim_copy(const std::string& s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) {
        return "";
    }
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

struct AttrDef {
    std::string name;
    std::vector<std::string> values;
};

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start < s.size()) {
        size_t comma = s.find(',', start);
        std::string token = (comma == std::string::npos)
            ? s.substr(start)
            : s.substr(start, comma - start);
        token = trim_copy(token);
        if (!token.empty()) {
            out.push_back(token);
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return out;
}

static bool parse_attr_ini(const std::string& path,
                           std::unordered_map<int, std::vector<AttrDef>>& out) {
    std::ifstream ifs(path);
    if (!ifs) {
        return false;
    }

    std::unordered_map<int, std::unordered_map<int, AttrDef>> temp;
    int current_class = -1;
    std::string line;

    auto parse_class_id = [](const std::string& s, int& class_id) -> bool {
        size_t pos = s.find_first_of("0123456789");
        if (pos == std::string::npos) {
            return false;
        }
        size_t end = pos;
        while (end < s.size() && std::isdigit(static_cast<unsigned char>(s[end]))) {
            end++;
        }
        class_id = std::stoi(s.substr(pos, end - pos));
        return true;
    };

    while (std::getline(ifs, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) {
            line = line.substr(0, hash);
        }
        auto semicolon = line.find(';');
        if (semicolon != std::string::npos) {
            line = line.substr(0, semicolon);
        }
        std::string t = trim_copy(line);
        if (t.empty()) {
            continue;
        }
        if (t.front() == '[' && t.back() == ']') {
            std::string section = trim_copy(t.substr(1, t.size() - 2));
            current_class = -1;
            if (to_lower(section).find("class") == 0) {
                int cls_id = -1;
                if (parse_class_id(section, cls_id)) {
                    current_class = cls_id;
                }
            }
            continue;
        }

        if (current_class < 0) {
            continue;
        }

        size_t eq = t.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        std::string key = trim_copy(t.substr(0, eq));
        std::string val = trim_copy(t.substr(eq + 1));
        if (key.size() < 5 || key.find("attr") != 0) {
            continue;
        }

        size_t idx_pos = 4;
        if (idx_pos >= key.size() || !std::isdigit(static_cast<unsigned char>(key[idx_pos]))) {
            continue;
        }
        size_t idx_end = idx_pos;
        while (idx_end < key.size() && std::isdigit(static_cast<unsigned char>(key[idx_end]))) {
            idx_end++;
        }
        int attr_idx = std::stoi(key.substr(idx_pos, idx_end - idx_pos));
        std::string suffix = key.substr(idx_end);

        AttrDef& def = temp[current_class][attr_idx];
        if (suffix == "_name") {
            def.name = val;
        } else if (suffix == "_values") {
            def.values = split_csv(val);
        }
    }

    for (auto& class_pair : temp) {
        int cls_id = class_pair.first;
        std::vector<std::pair<int, AttrDef>> items;
        items.reserve(class_pair.second.size());
        for (auto& attr_pair : class_pair.second) {
            items.emplace_back(attr_pair.first, attr_pair.second);
        }
        std::sort(items.begin(), items.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<AttrDef> defs;
        for (auto& item : items) {
            AttrDef def = item.second;
            if (def.values.empty()) {
                continue;
            }
            if (def.name.empty()) {
                def.name = "attr" + std::to_string(item.first);
            }
            defs.push_back(def);
        }
        if (!defs.empty()) {
            out[cls_id] = defs;
        }
    }

    return !out.empty();
}

static void softmax_argmax(const float* logits, int n, int& best_idx, float& best_prob) {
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
    int max_i = 0;
    float max_p = 0.0f;
    for (int i = 0; i < n; ++i) {
        float v = std::exp(logits[i] - max_val);
        sum += v;
        if (v > max_p) {
            max_p = v;
            max_i = i;
        }
    }
    best_idx = max_i;
    best_prob = (sum > 0.0f) ? (max_p / sum) : 0.0f;
}

static bool parse_end2end_output(const float* out,
                                 const nvinfer1::Dims& dims,
                                 int batch,
                                 int b,
                                 float conf_threshold,
                                 const cv::Rect& pad,
                                 float scale,
                                 int img_w,
                                 int img_h,
                                 std::vector<Detection>& detections,
                                 const float* attr = nullptr,
                                 const nvinfer1::Dims* attr_dims = nullptr,
                                 const std::unordered_map<int, std::vector<AttrDef>>* attr_defs = nullptr) {
    if (dims.nbDims <= 0) {
        return false;
    }
    size_t total = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) {
            return false;
        }
        total *= static_cast<size_t>(dims.d[i]);
    }
    if (batch <= 0) {
        batch = 1;
    }
    size_t per_batch = total / static_cast<size_t>(batch);
    const float* ptr = out + per_batch * static_cast<size_t>(b);

    std::vector<int> shape;
    shape.reserve(dims.nbDims);
    for (int i = 0; i < dims.nbDims; ++i) {
        if (i == 0 && dims.d[0] == batch) {
            continue;
        }
        if (dims.d[i] == 1) {
            continue;
        }
        shape.push_back(dims.d[i]);
    }
    if (shape.empty()) {
        return false;
    }
    int rows = shape[0];
    int cols = 1;
    for (size_t i = 1; i < shape.size(); ++i) {
        cols *= shape[i];
    }
    if (rows <= 0 || cols <= 0) {
        return false;
    }

    cv::Mat mat(rows, cols, CV_32F, const_cast<float*>(ptr));
    if (cols != 6 && rows == 6) {
        cv::Mat transposed;
        cv::transpose(mat, transposed);
        mat = transposed;
        rows = mat.rows;
        cols = mat.cols;
    }
    if (cols != 6) {
        return false;
    }

    int attr_rows = 0;
    int attr_cols = 0;
    const float* attr_ptr = nullptr;
    cv::Mat attr_mat;
    if (attr && attr_dims && attr_dims->nbDims >= 2) {
        std::vector<int> attr_shape;
        attr_shape.reserve(attr_dims->nbDims);
        for (int i = 0; i < attr_dims->nbDims; ++i) {
            if (i == 0 && attr_dims->d[0] == batch) {
                continue;
            }
            if (attr_dims->d[i] == 1) {
                continue;
            }
            attr_shape.push_back(attr_dims->d[i]);
        }
        if (attr_shape.size() >= 2) {
            attr_rows = attr_shape[0];
            attr_cols = 1;
            for (size_t i = 1; i < attr_shape.size(); ++i) {
                attr_cols *= attr_shape[i];
            }
            size_t attr_total = 1;
            for (int i = 0; i < attr_dims->nbDims; ++i) {
                if (attr_dims->d[i] <= 0) {
                    attr_rows = 0;
                    attr_cols = 0;
                    break;
                }
                attr_total *= static_cast<size_t>(attr_dims->d[i]);
            }
            if (attr_rows > 0 && attr_cols > 0) {
                size_t attr_per_batch = attr_total / static_cast<size_t>(batch);
                attr_ptr = attr + attr_per_batch * static_cast<size_t>(b);
                attr_mat = cv::Mat(attr_rows, attr_cols, CV_32F, const_cast<float*>(attr_ptr));
            }
        }
    }
    if (attr_mat.data && attr_rows != rows && attr_cols == rows) {
        cv::Mat transposed;
        cv::transpose(attr_mat, transposed);
        attr_mat = transposed;
        attr_rows = attr_mat.rows;
        attr_cols = attr_mat.cols;
    }

    detections.clear();
    for (int i = 0; i < rows; ++i) {
        float score = mat.at<float>(i, 4);
        if (score < conf_threshold) {
            continue;
        }
        float x1 = mat.at<float>(i, 0);
        float y1 = mat.at<float>(i, 1);
        float x2 = mat.at<float>(i, 2);
        float y2 = mat.at<float>(i, 3);
        int cls = static_cast<int>(mat.at<float>(i, 5));

        float x = (x1 - pad.x) / scale;
        float y = (y1 - pad.y) / scale;
        float w = (x2 - x1) / scale;
        float h = (y2 - y1) / scale;

        int x0 = std::max(0, static_cast<int>(std::round(x)));
        int y0 = std::max(0, static_cast<int>(std::round(y)));
        int x1c = std::min(img_w - 1, static_cast<int>(std::round(x + w)));
        int y1c = std::min(img_h - 1, static_cast<int>(std::round(y + h)));

        Detection det;
        det.box = cv::Rect(x0, y0, std::max(0, x1c - x0), std::max(0, y1c - y0));
        det.confidence = score;
        det.class_id = cls;
        if (attr_defs && attr_mat.data && attr_rows > 0 && attr_cols > 0 && i < attr_rows) {
            auto it = attr_defs->find(cls);
            if (it != attr_defs->end()) {
                const std::vector<AttrDef>& defs = it->second;
                int offset = 0;
                const float* row = attr_mat.ptr<float>(i);
                for (const auto& def : defs) {
                    int dim = static_cast<int>(def.values.size());
                    if (dim <= 0 || offset + dim > attr_cols) {
                        break;
                    }
                    int best_idx = 0;
                    float best_prob = 0.0f;
                    softmax_argmax(row + offset, dim, best_idx, best_prob);
                    Detection::AttrItem item;
                    item.name = def.name;
                    item.value = best_idx;
                    if (best_idx >= 0 && best_idx < static_cast<int>(def.values.size())) {
                        item.value_name = def.values[best_idx];
                    }
                    item.confidence = best_prob;
                    det.attributes.push_back(item);
                    offset += dim;
                }
            }
        }
        detections.push_back(det);
    }
    return true;
}

static void nms_by_class(const std::vector<Detection>& in,
                         float nms_thresh,
                         std::vector<Detection>& out);

static bool parse_raw_output(const float* out,
                             const nvinfer1::Dims& dims,
                             int batch,
                             int b,
                             float conf_threshold,
                             float nms_threshold,
                             const cv::Rect& pad,
                             float scale,
                             int img_w,
                             int img_h,
                             std::vector<Detection>& detections) {
    if (dims.nbDims < 2) {
        return false;
    }

    int rows = 0;
    int cols = 0;
    int start_dim = (dims.nbDims >= 3 && dims.d[0] == batch) ? 1 : 0;
    std::vector<int> non_one;
    for (int i = start_dim; i < dims.nbDims; ++i) {
        if (dims.d[i] > 1) {
            non_one.push_back(dims.d[i]);
        }
    }
    if (non_one.empty()) {
        return false;
    }
    if (non_one.size() == 1) {
        rows = non_one[0];
        cols = 1;
    } else {
        rows = non_one[0];
        cols = 1;
        for (size_t i = 1; i < non_one.size(); ++i) {
            cols *= non_one[i];
        }
    }
    if (rows <= 0 || cols <= 0) {
        return false;
    }

    size_t per_batch = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const float* ptr = out + per_batch * static_cast<size_t>(b);
    cv::Mat outputMat(rows, cols, CV_32F, const_cast<float*>(ptr));
    if (rows > cols && cols > 4) {
        cv::Mat transposed;
        cv::transpose(outputMat, transposed);
        outputMat = transposed;
    }

    int numDetections = outputMat.cols;
    int numClasses = outputMat.rows - 4;
    if (numClasses <= 0) {
        return false;
    }

    std::vector<Detection> filteredResults;
    filteredResults.reserve(static_cast<size_t>(numDetections));
    for (int i = 0; i < numDetections; ++i) {
        float cx = outputMat.at<float>(0, i);
        float cy = outputMat.at<float>(1, i);
        float w = outputMat.at<float>(2, i);
        float h = outputMat.at<float>(3, i);

        float maxConfidence = 0.0f;
        int maxClass = -1;
        for (int c = 0; c < numClasses; ++c) {
            float score = outputMat.at<float>(4 + c, i);
            if (score > maxConfidence) {
                maxConfidence = score;
                maxClass = c;
            }
        }
        if (maxConfidence < conf_threshold) {
            continue;
        }

        Detection detResult;
        detResult.box = cv::Rect(cx - w / 2, cy - h / 2, w, h);
        detResult.confidence = maxConfidence;
        detResult.class_id = maxClass;
        filteredResults.push_back(detResult);
    }

    std::vector<Detection> nmsResults;
    nms_by_class(filteredResults, nms_threshold, nmsResults);

    for (auto& det : nmsResults) {
        det.box.x = static_cast<int>((det.box.x - pad.x) / scale);
        det.box.y = static_cast<int>((det.box.y - pad.y) / scale);
        det.box.width = static_cast<int>(det.box.width / scale);
        det.box.height = static_cast<int>(det.box.height / scale);
    }

    detections.clear();
    for (const auto& det : nmsResults) {
        int x0 = std::max(0, det.box.x);
        int y0 = std::max(0, det.box.y);
        int x1 = std::min(img_w - 1, det.box.x + det.box.width);
        int y1 = std::min(img_h - 1, det.box.y + det.box.height);

        Detection out_det;
        out_det.box = cv::Rect(x0, y0, std::max(0, x1 - x0), std::max(0, y1 - y0));
        out_det.confidence = det.confidence;
        out_det.class_id = det.class_id;
        detections.push_back(out_det);
    }

    return true;
}

inline float iou(const cv::Rect& a, const cv::Rect& b) {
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

inline __half to_half_scalar(float v) {
    return __float2half(v);
}

inline float from_half(__half v) {
    return __half2float(v);
}

class Tensor {
public:
    enum class Type {
        Float32,
        Float16
    };
    enum class DataHead {
        InCPU,
        InGPU
    };

    Tensor() = default;
    Tensor(int n, int c, int h, int w, Type type = Type::Float32) { resize(n, c, h, w, type); }
    Tensor(const std::vector<int>& dims, Type type = Type::Float32) { resize(dims, type); }
    Tensor(const Tensor& other) { *this = other; }
    ~Tensor() { release(); release_temp_gpu(); }

    Tensor& operator=(const Tensor& other) {
        if (this == &other) {
            return *this;
        }
        from(other.cpu(), other.dims_, other.type_);
        return *this;
    }

    void release() {
        if (host_) {
            free(host_);
            host_ = nullptr;
        }
        if (device_) {
            cudaFree(device_);
            device_ = nullptr;
        }
        device_capacity_ = 0;
        num_ = channel_ = height_ = width_ = 0;
        bytes_ = 0;
        capacity_ = 0;
        head_ = DataHead::InCPU;
    }

    bool empty() const { return host_ == nullptr; }

    void resize(const std::vector<int>& dims, Type type) {
        type_ = type;
        std::vector<int> ndims = dims;
        if (ndims.size() == 3) {
            ndims = {1, ndims[0], ndims[1], ndims[2]};
        } else if (ndims.size() == 2) {
            ndims = {1, ndims[0], ndims[1], 1};
        } else if (ndims.size() == 1) {
            ndims = {1, ndims[0], 1, 1};
        }
        resize(ndims[0], ndims[1], ndims[2], ndims[3], type_);
    }

    void resize(int n, int c, int h, int w, Type type = Type::Float32) {
        size_t need = static_cast<size_t>(n) * c * h * w * (type == Type::Float16 ? sizeof(__half) : sizeof(float));
        if (type_ == type && num_ == n && channel_ == c && height_ == h && width_ == w && bytes_ == need) {
            return;  // 形状与类型均未变化
        }
        if (need > capacity_) {
            release();
            capacity_ = need;
            host_ = malloc(need);
            if (host_) {
                memset(host_, 0, need);
            }
            head_ = DataHead::InCPU;
        }
        bytes_ = need;
        type_ = type;
        num_ = n;
        channel_ = c;
        height_ = h;
        width_ = w;
        update_dims();
        shape_string();
    }

    void resize_like(const Tensor& other) {
        resize(other.num_, other.channel_, other.height_, other.width_, other.type_);
    }

    void reshape(int n, int c, int h, int w) {
        size_t total = count();
        if (total != static_cast<size_t>(n) * c * h * w) {
            throw std::runtime_error("reshape size mismatch");
        }
        num_ = n;
        channel_ = c;
        height_ = h;
        width_ = w;
        update_dims();
        shape_string();
    }

    void reshape_like(const Tensor& other) {
        reshape(other.num_, other.channel_, other.height_, other.width_);
    }

    size_t count(int start_axis = 0) const {
        int dims[] = {num_, channel_, height_, width_};
        start_axis = std::max(0, start_axis);
        start_axis = std::min(3, start_axis);
        size_t size = 1;
        for (int i = start_axis; i < 4; ++i) {
            size *= static_cast<size_t>(dims[i]);
        }
        return size;
    }

    int offset(int n = 0, int c = 0, int h = 0, int w = 0) const {
        return ((n * channel_ + c) * height_ + h) * width_ + w;
    }

    int num() const { return num_; }
    int channel() const { return channel_; }
    int height() const { return height_; }
    int width() const { return width_; }
    int bytes() const { return static_cast<int>(bytes_); }
    int bytes(int start_axis) const { return static_cast<int>(count(start_axis) * element_size()); }
    int element_size() const { return type_ == Type::Float16 ? sizeof(__half) : sizeof(float); }
    const char* shape_string() {
        snprintf(shape_string_, sizeof(shape_string_), "%d x %d x %d x %d", num_, channel_, height_, width_);
        return shape_string_;
    }

    void copy_from(const Tensor& other) {
        if (count() != other.count()) {
            resize_like(other);
        } else {
            reshape_like(other);
        }
        if (other.head_ == DataHead::InGPU) {
            if (device_capacity_ < bytes_) {
                if (device_) {
                    cudaFree(device_);
                    device_ = nullptr;
                }
                cudaMalloc(&device_, bytes_);
                device_capacity_ = bytes_;
            }
            head_ = DataHead::InGPU;
            cudaMemcpy(device_, other.device_, bytes_, cudaMemcpyDeviceToDevice);
        } else {
            head_ = DataHead::InCPU;
            memcpy(host_, other.host_, bytes_);
        }
    }

    void set_to(float value) {
        size_t c = count();
        if (type_ == Type::Float32) {
            float* ptr = cpu<float>();
            for (size_t i = 0; i < c; ++i) {
                ptr[i] = value;
            }
        } else {
            __half* ptr = cpu<__half>();
            for (size_t i = 0; i < c; ++i) {
                ptr[i] = to_half_scalar(value);
            }
        }
    }

    void set_random(float low = 0.0f, float high = 1.0f) {
        if (high < low) {
            std::swap(low, high);
        }
        size_t c = count();
        if (type_ == Type::Float32) {
            float* ptr = cpu<float>();
            for (size_t i = 0; i < c; ++i) {
                ptr[i] = rng()->uniform(low, high);
            }
        } else {
            __half* ptr = cpu<__half>();
            for (size_t i = 0; i < c; ++i) {
                ptr[i] = to_half_scalar(rng()->uniform(low, high));
            }
        }
    }

    void print() {
        if (empty()) {
            std::cout << "[ERR] Tensor is empty" << std::endl;
            return;
        }
        if (type_ == Type::Float16) {
            to_float();
        }
        std::cout << "Tensor: " << num_ << "," << channel_ << "," << height_ << "," << width_ << std::endl;
        for (int n = 0; n < num_; ++n) {
            for (int c = 0; c < channel_; ++c) {
                float* ptr = cpu<float>(n, c);
                cv::Mat m(height_, width_, CV_32F, ptr);
                std::cout << m << std::endl;
            }
        }
    }

    void to_gpu(bool copy_if_cpu = true) {
        // 设备缓冲按需增长：bytes_ 超过已分配容量时重分配（修复小 batch 后放大 batch 的越界写）
        if (device_capacity_ < bytes_) {
            if (device_) {
                cudaFree(device_);
                device_ = nullptr;
            }
            cudaMalloc(&device_, bytes_);
            device_capacity_ = bytes_;
            copy_if_cpu = true;      // 新缓冲无有效数据，必须从 host 拷贝
            head_ = DataHead::InCPU; // 确保走下方拷贝分支
        }
        if (head_ == DataHead::InGPU) {
            return;
        }
        if (copy_if_cpu && host_) {
            cudaMemcpy(device_, host_, bytes_, cudaMemcpyHostToDevice);
        }
        head_ = DataHead::InGPU;
    }

    void to_cpu(bool copy_if_gpu = true) {
        if (head_ == DataHead::InCPU) {
            return;
        }
        if (copy_if_gpu && device_ && host_) {
            cudaMemcpy(host_, device_, bytes_, cudaMemcpyDeviceToHost);
        }
        head_ = DataHead::InCPU;
    }

    void to_float() {
        if (type_ == Type::Float32) {
            return;
        }
        size_t c = count();
        std::vector<float> tmp(c);
        const __half* src = cpu<__half>();
        for (size_t i = 0; i < c; ++i) {
            tmp[i] = from_half(src[i]);
        }
        type_ = Type::Float32;
        resize(num_, channel_, height_, width_, type_);
        memcpy(host_, tmp.data(), tmp.size() * sizeof(float));
    }

    void to_half() {
        if (type_ == Type::Float16) {
            return;
        }
        size_t c = count();
        std::vector<__half> tmp(c);
        const float* src = cpu<float>();
        for (size_t i = 0; i < c; ++i) {
            tmp[i] = to_half_scalar(src[i]);
        }
        type_ = Type::Float16;
        resize(num_, channel_, height_, width_, type_);
        memcpy(host_, tmp.data(), tmp.size() * sizeof(__half));
    }

    void from(const void* ptr, const std::vector<int>& dims, Type type) {
        resize(dims, type);
        if (host_ && ptr) {
            memcpy(host_, ptr, bytes_);
        }
        head_ = DataHead::InCPU;
    }

    void set_mat(int n, const cv::Mat& image) {
        if (image.empty()) {
            return;
        }
        if (image.channels() != channel_ || image.rows != height_ || image.cols != width_) {
            std::cout << "[ERR] set_mat shape mismatch" << std::endl;
            return;
        }
        if (type_ != Type::Float32 || image.type() != CV_32FC(image.channels())) {
            std::cout << "[ERR] set_mat expects CV_32F" << std::endl;
            return;
        }
        to_cpu(false);
        if (image.channels() == 1) {
            memcpy(cpu<float>(n), image.data, width_ * height_ * sizeof(float));
            return;
        }
        std::vector<cv::Mat> ms(image.channels());
        for (int i = 0; i < image.channels(); ++i) {
            ms[i] = cv::Mat(height_, width_, CV_32F, cpu<float>(n, i));
        }
        cv::split(image, ms);
    }

    void from_mat(const cv::Mat& image) { set_mat(0, image); }

    void from_vec_mat(const std::vector<cv::Mat>& images) {
        for (size_t i = 0; i < images.size(); ++i) {
            set_mat(static_cast<int>(i), images[i]);
        }
    }

    cv::Mat to_mat() {
        to_cpu(true);
        if (num_ != 1) {
            return cv::Mat();
        }
        if (type_ == Type::Float16) {
            to_float();
        }
        float* base = cpu<float>();
        if (channel_ <= 4) {
            std::vector<cv::Mat> channels;
            for (int i = 0; i < channel_; ++i) {
                channels.emplace_back(height_, width_, CV_32F, base + i * height_ * width_);
            }
            cv::Mat merged;
            cv::merge(channels, merged);
            return merged;
        }
        cv::Mat reshaped(height_ * channel_, width_, CV_32F, base);
        return reshaped.clone();
    }

    std::vector<cv::Mat> to_vec_mat() {
        to_cpu(true);
        if (type_ == Type::Float16) {
            to_float();
        }
        std::vector<cv::Mat> vec;
        float* base = cpu<float>();
        for (int i = 0; i < num_; ++i) {
            if (channel_ > 1) {
                std::vector<cv::Mat> vec_c;
                for (int c = 0; c < channel_; ++c) {
                    vec_c.emplace_back(height_, width_, CV_32F, base + (i * channel_ + c) * height_ * width_);
                }
                cv::Mat img;
                cv::hconcat(vec_c, img);
                cv::transpose(img, img);
                vec.push_back(img.clone());
            } else {
                cv::Mat img(height_, width_, CV_32F, base + i * height_ * width_);
                vec.push_back(img.clone());
            }
        }
        return vec;
    }

    cv::Mat at_mat(int n = 0, int c = 0) {
        return cv::Mat(height_, width_, CV_32F, cpu<float>(n, c));
    }

    void set_norm_mat(int n, const cv::Mat& image, float mean[3], float stdv[3]) {
        if (image.empty() || image.channels() != 3 || type_ != Type::Float32) {
            return;
        }
        to_cpu(false);
        cv::Mat input = image;
        if (input.size() != cv::Size(width_, height_)) {
            cv::resize(input, input, cv::Size(width_, height_));
        }
        input.convertTo(input, CV_32F, 1.0 / 255.0);
        std::vector<cv::Mat> ms(3);
        for (int c = 0; c < 3; ++c) {
            ms[c] = cv::Mat(height_, width_, CV_32F, cpu<float>(n, c));
        }
        cv::split(input, ms);
        for (int c = 0; c < 3; ++c) {
            ms[c] = (ms[c] - mean[c]) / stdv[c];
        }
    }

    void set_mat_mean_scale(int n, const cv::Mat& image, float mean[3], float scale = 1.0f) {
        if (image.empty() || image.channels() != 3 || type_ != Type::Float32) {
            return;
        }
        cv::Mat input = image;
        if (input.size() != cv::Size(width_, height_)) {
            cv::resize(input, input, cv::Size(width_, height_));
        }
        input.convertTo(input, CV_32F);
        input -= cv::Scalar(mean[0], mean[1], mean[2]);
        if (scale != 1.0f) {
            input *= scale;
        }
        std::vector<cv::Mat> ms(3);
        for (int c = 0; c < 3; ++c) {
            ms[c] = cv::Mat(height_, width_, CV_32F, cpu<float>(n, c));
        }
        cv::split(input, ms);
    }

    Tensor transpose(int axis0, int axis1, int axis2, int axis3) {
        int dims[] = {num_, channel_, height_, width_};
        int muls[] = {static_cast<int>(count(1)), static_cast<int>(count(2)), static_cast<int>(count(3)), 1};
        Tensor t(dims[axis0], dims[axis1], dims[axis2], dims[axis3], type_);
        int esize = element_size();
        void* tptr = t.cpu();
        void* sptr = cpu();
        for (int a0 = 0; a0 < dims[axis0]; ++a0) {
            for (int a1 = 0; a1 < dims[axis1]; ++a1) {
                for (int a2 = 0; a2 < dims[axis2]; ++a2) {
                    for (int a3 = 0; a3 < dims[axis3]; ++a3) {
                        size_t offset_t = static_cast<size_t>(a0) * t.count(1)
                                          + static_cast<size_t>(a1) * t.count(2)
                                          + static_cast<size_t>(a2) * t.count(3) + a3;
                        size_t offset_s = static_cast<size_t>(a0) * muls[axis0]
                                          + static_cast<size_t>(a1) * muls[axis1]
                                          + static_cast<size_t>(a2) * muls[axis2]
                                          + static_cast<size_t>(a3) * muls[axis3];
                        memcpy(static_cast<char*>(tptr) + offset_t * esize,
                               static_cast<char*>(sptr) + offset_s * esize, esize);
                    }
                }
            }
        }
        return t;
    }

    void transpose_inplace(int axis0, int axis1, int axis2, int axis3) {
        *this = transpose(axis0, axis1, axis2, axis3);
    }

    void* get_temp_gpu(size_t size) {
        if (temp_gpu_len_ < size) {
            if (temp_gpu_) {
                cudaFree(temp_gpu_);
            }
            temp_gpu_len_ = size;
            cudaMalloc(&temp_gpu_, temp_gpu_len_);
        }
        return temp_gpu_;
    }

    void release_temp_gpu() {
        if (temp_gpu_) {
            cudaFree(temp_gpu_);
            temp_gpu_ = nullptr;
            temp_gpu_len_ = 0;
        }
    }

    void set_batch(int batch) { num_ = batch; update_dims(); }

    template <typename DataT>
    DataT* cpu(int n = 0, int c = 0, int h = 0, int w = 0) {
        to_cpu();
        return reinterpret_cast<DataT*>(host_) + offset(n, c, h, w);
    }

    template <typename DataT>
    const DataT* cpu(int n = 0, int c = 0, int h = 0, int w = 0) const {
        const_cast<Tensor*>(this)->to_cpu();
        return reinterpret_cast<const DataT*>(host_) + offset(n, c, h, w);
    }

    template <typename DataT>
    DataT* gpu(int n = 0, int c = 0, int h = 0, int w = 0) {
        to_gpu();
        return reinterpret_cast<DataT*>(device_) + offset(n, c, h, w);
    }

    template <typename DataT>
    const DataT* gpu(int n = 0, int c = 0, int h = 0, int w = 0) const {
        const_cast<Tensor*>(this)->to_gpu();
        return reinterpret_cast<const DataT*>(device_) + offset(n, c, h, w);
    }

    void* cpu() { to_cpu(); return host_; }
    const void* cpu() const { const_cast<Tensor*>(this)->to_cpu(); return host_; }
    void* gpu() { to_gpu(); return device_; }
    const void* gpu() const { const_cast<Tensor*>(this)->to_gpu(); return device_; }

    Type type() const { return type_; }
    const std::vector<int>& dims() const { return dims_; }

private:
    void update_dims() { dims_ = {num_, channel_, height_, width_}; }

    std::shared_ptr<cv::RNG> rng() {
        static std::shared_ptr<cv::RNG> g_rng(new cv::RNG(25));
        return g_rng;
    }

    int num_ = 0;
    int channel_ = 0;
    int height_ = 0;
    int width_ = 0;
    void* host_ = nullptr;
    void* device_ = nullptr;
    size_t capacity_ = 0;
    size_t device_capacity_ = 0;  // 设备侧已分配字节数（bytes_ 增长时需重分配，防越界写）
    size_t bytes_ = 0;
    DataHead head_ = DataHead::InCPU;
    Type type_ = Type::Float32;
    char shape_string_[100] = {0};
    void* temp_gpu_ = nullptr;
    size_t temp_gpu_len_ = 0;
    std::vector<int> dims_ = {0, 0, 0, 0};
};

/**
 * @brief 默认预处理（letterbox + /255）。
 * @param src 原始 BGR 图像
 * @param dstHeight 模型输入高度
 * @param dstWidth 模型输入宽度
 * @param dst 输出预处理图像
 * @param paddingRect letterbox padding 区域
 * @param resizeScale 原图到输入图的缩放比例
 * @return 0 表示成功
 */
static int default_letterbox_transform(const cv::Mat& src,
                                  int dstHeight,
                                  int dstWidth,
                                  cv::Mat& dst,
                                  cv::Rect& paddingRect,
                                  float& resizeScale) {
    float srcHeight = static_cast<float>(src.rows);
    float srcWidth = static_cast<float>(src.cols);

    // 与 ONNX/py 侧预处理逐位一致（attrkit-train 训练/导出口径）：
    // 缩放比上限 1.0（小图不放大）、round 取整、padding 按 -0.1 偏置均分（Ultralytics 风格）
    float heightScale = dstHeight / srcHeight;
    float widthScale = dstWidth / srcWidth;
    resizeScale = std::min<float>(heightScale, widthScale);
    if (resizeScale > 1.0f) {
        resizeScale = 1.0f;
    }

    int newHeight = static_cast<int>(std::round(srcHeight * resizeScale));
    int newWidth = static_cast<int>(std::round(srcWidth * resizeScale));

    int dw = dstWidth - newWidth;
    int dh = dstHeight - newHeight;
    int leftPadding = static_cast<int>(std::round(dw / 2.0f - 0.1f));
    int rightPadding = dw - newWidth - leftPadding;
    int topPadding = static_cast<int>(std::round(dh / 2.0f - 0.1f));
    int bottomPadding = dh - newHeight - topPadding;

    (void)bottomPadding;
    (void)rightPadding;

    cv::Mat img_temp;
    cv::resize(src, img_temp, cv::Size(newWidth, newHeight));

    cv::Mat letterbox(dstHeight, dstWidth, CV_8UC3, cv::Scalar(114, 114, 114));
    img_temp.copyTo(letterbox(cv::Rect(leftPadding, topPadding, newWidth, newHeight)));
    cv::cvtColor(letterbox, dst, cv::COLOR_BGR2RGB);

    paddingRect = cv::Rect(leftPadding, topPadding, newWidth, newHeight);
    return 0;
}

static void nms_by_class(const std::vector<Detection>& in,
                         float nms_thresh,
                         std::vector<Detection>& out) {
    std::map<int, std::vector<Detection>> class_map;
    for (const auto& d : in) {
        class_map[d.class_id].push_back(d);
    }
    for (auto& kv : class_map) {
        auto& dets = kv.second;
        std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) {
            return a.confidence > b.confidence;
        });
        std::vector<bool> suppressed(dets.size(), false);
        for (size_t i = 0; i < dets.size(); ++i) {
            if (suppressed[i]) {
                continue;
            }
            out.push_back(dets[i]);
            for (size_t j = i + 1; j < dets.size(); ++j) {
                if (suppressed[j]) {
                    continue;
                }
                if (iou(dets[i].box, dets[j].box) > nms_thresh) {
                    suppressed[j] = true;
                }
            }
        }
    }
}

}  // namespace


struct Yolo26DetectEngine::Impl {
    std::unique_ptr<nvinfer1::IRuntime, TrtDeleter<nvinfer1::IRuntime>> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine, TrtDeleter<nvinfer1::ICudaEngine>> engine;
    std::unique_ptr<nvinfer1::IExecutionContext, TrtDeleter<nvinfer1::IExecutionContext>> context;
    cudaStream_t stream = nullptr;

    int input_index = -1;
    int output_index = -1;
    int attr_output_index = -1;
    int nb_bindings = 0;
    int input_count = 0;
    int output_count = 0;
    std::vector<int> output_indices;
    std::vector<std::string> binding_names;

    nvinfer1::DataType input_type = nvinfer1::DataType::kFLOAT;
    nvinfer1::Dims input_dims{};
    nvinfer1::Dims output_dims{};
    nvinfer1::Dims attr_output_dims{};
    std::unordered_map<int, std::vector<AttrDef>> attr_defs;

    int input_w = 640;
    int input_h = 640;
    float conf_threshold = 0.4f;
    float nms_threshold = 0.5f;

    std::vector<Tensor> binding_tensors;
    std::vector<nvinfer1::DataType> binding_types;
    std::vector<bool> binding_is_input;

    DetectorTransform transform;

    ProfileInfo last_profile{};
    bool has_profile = false;
};

Yolo26DetectEngine::Yolo26DetectEngine() : impl_(new Impl()) {}

Yolo26DetectEngine::~Yolo26DetectEngine() {
    if (impl_->stream) {
        cudaStreamDestroy(impl_->stream);
        impl_->stream = nullptr;
    }
    delete impl_;
}

bool Yolo26DetectEngine::get_last_profile(ProfileInfo& profile) const {
    if (!impl_ || !impl_->has_profile) {
        return false;
    }
    profile = impl_->last_profile;
    return true;
}

static bool read_file(const std::string& path, std::string& data) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::cout << "[ERR] engine file not found: " << path << std::endl;
        return false;
    }
    ifs.seekg(0, std::ios::end);
    std::streamsize size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    data.resize(static_cast<size_t>(size));
    if (!ifs.read(&data[0], size)) {
        std::cout << "[ERR] failed to read engine file: " << path << std::endl;
        return false;
    }
    return true;
}

bool Yolo26DetectEngine::init(const std::string& engine_path,
                        int input_w,
                        int input_h,
                        int device_id,
                        const std::string& attr_ini_path) {
    if (!impl_->transform) {
        impl_->transform = default_letterbox_transform;
    }

    cudaSetDevice(device_id);
    cudaStreamCreate(&impl_->stream);

    std::string engine_data;
    if (!read_file(engine_path, engine_data)) {
        return false;
    }

    initLibNvInferPlugins(&g_logger, "");
    impl_->runtime.reset(nvinfer1::createInferRuntime(g_logger));
    if (!impl_->runtime) {
        std::cout << "[ERR] failed to create TensorRT runtime" << std::endl;
        return false;
    }

#if NV_TENSORRT_MAJOR >= 10
    // TRT 10 起三参形式（pluginFactory）移除，只剩 blob+size 两参
    impl_->engine.reset(impl_->runtime->deserializeCudaEngine(engine_data.data(), engine_data.size()));
#else
    impl_->engine.reset(impl_->runtime->deserializeCudaEngine(engine_data.data(), engine_data.size(), nullptr));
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
    // TRT 10/11：按 IO 张量名枚举（binding-index API 在 TRT 10 已移除）
    impl_->nb_bindings = impl_->engine->getNbIOTensors();

    impl_->binding_names.resize(static_cast<size_t>(impl_->nb_bindings));
    for (int i = 0; i < impl_->nb_bindings; ++i) {
        const char* name = impl_->engine->getIOTensorName(i);
        impl_->binding_names[i] = name ? name : "";
        if (impl_->engine->getTensorIOMode(impl_->binding_names[i].c_str()) == nvinfer1::TensorIOMode::kINPUT) {
            impl_->input_index = i;
            impl_->input_type = impl_->engine->getTensorDataType(impl_->binding_names[i].c_str());
            impl_->input_count += 1;
        } else {
            impl_->output_indices.push_back(i);
            impl_->output_count += 1;
        }
    }
#else
    // TRT 8.x：binding-index API（enqueueV2）
    impl_->nb_bindings = impl_->engine->getNbBindings();

    impl_->binding_names.resize(static_cast<size_t>(impl_->nb_bindings));
    for (int i = 0; i < impl_->nb_bindings; ++i) {
        if (impl_->engine->bindingIsInput(i)) {
            impl_->input_index = i;
            impl_->input_type = impl_->engine->getBindingDataType(i);
            impl_->input_count += 1;
        } else {
            impl_->output_indices.push_back(i);
            impl_->output_count += 1;
        }
        const char* name = impl_->engine->getBindingName(i);
        impl_->binding_names[i] = name ? name : "";
    }
#endif
    if (impl_->input_count != 1 || impl_->output_count < 1) {
        std::cout << "[ERR] engine must have 1 input and at least 1 output" << std::endl;
        return false;
    }
    impl_->output_index = impl_->output_indices.front();
    for (int idx : impl_->output_indices) {
        const std::string& name = impl_->binding_names[idx];
        if (name.find("attr") != std::string::npos) {
            impl_->attr_output_index = idx;
            break;
        }
    }

    // 属性定义按实例持有：显式路径优先（打不开直接抛错，不静默产出无属性结果）；
    // 留空时回退 YOLO26_ATTR_INI 环境变量、工作目录 cfg/attr.ini
    impl_->attr_defs.clear();
    if (!attr_ini_path.empty()) {
        if (!parse_attr_ini(attr_ini_path, impl_->attr_defs)) {
            throw std::runtime_error("attr ini load failed: " + attr_ini_path);
        }
    } else {
        const char* ini_env = std::getenv("YOLO26_ATTR_INI");
        if (ini_env && ini_env[0] != '\0') {
            parse_attr_ini(ini_env, impl_->attr_defs);
        } else {
            parse_attr_ini("cfg/attr.ini", impl_->attr_defs);
        }
    }

#if NV_TENSORRT_MAJOR >= 10
    for (int i = 0; i < impl_->nb_bindings; ++i) {
        nvinfer1::Dims dims = impl_->engine->getTensorShape(impl_->binding_names[i].c_str());
        std::cout << "[TRT] io tensor[" << i << "] "
                  << (impl_->engine->getTensorIOMode(impl_->binding_names[i].c_str()) == nvinfer1::TensorIOMode::kINPUT
                          ? "input "
                          : "output ")
                  << (impl_->binding_names[i].empty() ? "(null)" : impl_->binding_names[i])
                  << " dims=" << dims_to_string(dims)
                  << std::endl;
    }

    impl_->input_dims = impl_->engine->getTensorShape(impl_->binding_names[impl_->input_index].c_str());
#else
    for (int i = 0; i < impl_->nb_bindings; ++i) {
        nvinfer1::Dims dims = impl_->engine->getBindingDimensions(i);
        std::cout << "[TRT] binding[" << i << "] "
                  << (impl_->engine->bindingIsInput(i) ? "input " : "output ")
                  << (impl_->binding_names[i].empty() ? "(null)" : impl_->binding_names[i])
                  << " dims=" << dims_to_string(dims)
                  << std::endl;
    }

    impl_->input_dims = impl_->engine->getBindingDimensions(impl_->input_index);
#endif
    if (impl_->input_dims.nbDims != 4 && impl_->input_dims.nbDims != 3) {
        std::cout << "[ERR] unsupported input dims" << std::endl;
        return false;
    }
    bool override_dims = input_w > 0 && input_h > 0;
    if (impl_->input_dims.nbDims == 4) {
        impl_->input_dims.d[0] = 1;
        impl_->input_dims.d[1] = 3;
        if (override_dims) {
            impl_->input_dims.d[2] = input_h;
            impl_->input_dims.d[3] = input_w;
        }
        impl_->input_h = impl_->input_dims.d[2];
        impl_->input_w = impl_->input_dims.d[3];
    } else {
        impl_->input_dims.d[0] = 3;
        if (override_dims) {
            impl_->input_dims.d[1] = input_h;
            impl_->input_dims.d[2] = input_w;
        }
        impl_->input_h = impl_->input_dims.d[1];
        impl_->input_w = impl_->input_dims.d[2];
    }
    if (impl_->input_w <= 0 || impl_->input_h <= 0) {
        std::cout << "[ERR] invalid input size from engine, use override input_w/input_h" << std::endl;
        return false;
    }

#if NV_TENSORRT_MAJOR >= 10
    if (!impl_->context->setInputShape(impl_->binding_names[impl_->input_index].c_str(), impl_->input_dims)) {
        std::cout << "[ERR] failed to set input shape" << std::endl;
        return false;
    }

    impl_->output_dims = impl_->context->getTensorShape(impl_->binding_names[impl_->output_index].c_str());
    if (impl_->attr_output_index >= 0) {
        impl_->attr_output_dims = impl_->context->getTensorShape(impl_->binding_names[impl_->attr_output_index].c_str());
    }
#else
    if (!impl_->context->setBindingDimensions(impl_->input_index, impl_->input_dims)) {
        std::cout << "[ERR] failed to set input binding dimensions" << std::endl;
        return false;
    }

    impl_->output_dims = impl_->context->getBindingDimensions(impl_->output_index);
    if (impl_->attr_output_index >= 0) {
        impl_->attr_output_dims = impl_->context->getBindingDimensions(impl_->attr_output_index);
    }
#endif

    impl_->binding_tensors.assign(static_cast<size_t>(impl_->nb_bindings), Tensor());
    impl_->binding_types.assign(static_cast<size_t>(impl_->nb_bindings), nvinfer1::DataType::kFLOAT);
    impl_->binding_is_input.assign(static_cast<size_t>(impl_->nb_bindings), false);

    for (int i = 0; i < impl_->nb_bindings; ++i) {
#if NV_TENSORRT_MAJOR >= 10
        impl_->binding_types[i] = impl_->engine->getTensorDataType(impl_->binding_names[i].c_str());
        impl_->binding_is_input[i] =
            impl_->engine->getTensorIOMode(impl_->binding_names[i].c_str()) == nvinfer1::TensorIOMode::kINPUT;
        nvinfer1::Dims dims = impl_->binding_is_input[i]
            ? impl_->input_dims
            : impl_->context->getTensorShape(impl_->binding_names[i].c_str());
#else
        impl_->binding_types[i] = impl_->engine->getBindingDataType(i);
        impl_->binding_is_input[i] = impl_->engine->bindingIsInput(i);
        nvinfer1::Dims dims = impl_->binding_is_input[i]
            ? impl_->input_dims
            : impl_->context->getBindingDimensions(i);
#endif

        std::vector<int> d;
        for (int k = 0; k < dims.nbDims; ++k) {
            if (dims.d[k] <= 0) {
                std::cout << "[ERR] invalid binding dims, please set input shape explicitly" << std::endl;
                return false;
            }
            d.push_back(dims.d[k]);
        }

        Tensor::Type t = impl_->binding_types[i] == nvinfer1::DataType::kHALF ? Tensor::Type::Float16 : Tensor::Type::Float32;
        impl_->binding_tensors[i].resize(d, t);
        impl_->binding_tensors[i].to_gpu(false);
    }

    return true;
}

void Yolo26DetectEngine::set_thresholds(float conf_threshold, float nms_threshold) {
    impl_->conf_threshold = conf_threshold;
    impl_->nms_threshold = nms_threshold;
}

bool Yolo26DetectEngine::set_input_shape(const std::vector<int>& dims) {
    if (!impl_->context) {
        return false;
    }
    nvinfer1::Dims d;
    d.nbDims = static_cast<int>(dims.size());
    for (int i = 0; i < d.nbDims; ++i) {
        d.d[i] = dims[i];
    }
#if NV_TENSORRT_MAJOR >= 10
    if (!impl_->context->setInputShape(impl_->binding_names[impl_->input_index].c_str(), d)) {
        return false;
    }
#else
    if (!impl_->context->setBindingDimensions(impl_->input_index, d)) {
        return false;
    }
#endif
    if (d.nbDims == 4) {
        impl_->input_h = d.d[2];
        impl_->input_w = d.d[3];
    } else if (d.nbDims == 3) {
        impl_->input_h = d.d[1];
        impl_->input_w = d.d[2];
    }
    impl_->input_dims = d;
#if NV_TENSORRT_MAJOR >= 10
    impl_->output_dims = impl_->context->getTensorShape(impl_->binding_names[impl_->output_index].c_str());
    if (impl_->attr_output_index >= 0) {
        impl_->attr_output_dims = impl_->context->getTensorShape(impl_->binding_names[impl_->attr_output_index].c_str());
    }
#else
    impl_->output_dims = impl_->context->getBindingDimensions(impl_->output_index);
    if (impl_->attr_output_index >= 0) {
        impl_->attr_output_dims = impl_->context->getBindingDimensions(impl_->attr_output_index);
    }
#endif

    for (int i = 0; i < impl_->nb_bindings; ++i) {
#if NV_TENSORRT_MAJOR >= 10
        nvinfer1::Dims dims_i = impl_->binding_is_input[i]
            ? impl_->input_dims
            : impl_->context->getTensorShape(impl_->binding_names[i].c_str());
#else
        nvinfer1::Dims dims_i = impl_->binding_is_input[i]
            ? impl_->input_dims
            : impl_->context->getBindingDimensions(i);
#endif

        std::vector<int> d_i;
        for (int k = 0; k < dims_i.nbDims; ++k) {
            if (dims_i.d[k] <= 0) {
                std::cout << "[ERR] invalid binding dims after set_input_shape" << std::endl;
                return false;
            }
            d_i.push_back(dims_i.d[k]);
        }

        Tensor::Type t = impl_->binding_types[i] == nvinfer1::DataType::kHALF ? Tensor::Type::Float16 : Tensor::Type::Float32;
        impl_->binding_tensors[i].resize(d_i, t);
        impl_->binding_tensors[i].to_gpu(false);
    }
    return true;
}

int Yolo26DetectEngine::register_image_transform(DetectorTransform transform) {
    impl_->transform = transform;
    return static_cast<int>(ErrorCode::Ok);
}

/**
 * @brief 组织输入数据，优先使用自定义预处理。
 * @param src 原始 BGR 图像
 * @param input_h 模型输入高度
 * @param input_w 模型输入宽度
 * @param transform 预处理回调
 * @param pad padding 区域
 * @param scale 缩放比例
 * @param dst 输出预处理图像
 * @return true 成功，false 失败
 */
static bool package_input(const cv::Mat& src,
                          int input_h,
                          int input_w,
                          DetectorTransform& transform,
                          cv::Rect& pad,
                          float& scale,
                          cv::Mat& dst) {
    if (!transform) {
        std::cout << "[ERR] RegisterImageTransform not set" << std::endl;
        return false;
    }
    int code = transform(src, input_h, input_w, dst, pad, scale);
    return code == static_cast<int>(ErrorCode::Ok);
}

bool Yolo26DetectEngine::infer(const cv::Mat& image_bgr, std::vector<Detection>& detections) {
    return infer(image_bgr, detections, impl_->conf_threshold, impl_->nms_threshold);
}

bool Yolo26DetectEngine::infer(const cv::Mat& image_bgr,
                         std::vector<Detection>& detections,
                         float conf_threshold,
                         float nms_threshold) {
    try {
        if (!impl_->context || image_bgr.empty()) {
            return false;
        }

        cv::Rect pad;
        float scale = 1.0f;
        cv::Mat processed;
        if (!package_input(image_bgr, impl_->input_h, impl_->input_w, impl_->transform, pad, scale, processed)) {
            return false;
        }
        if (processed.type() != CV_32F) {
            processed.convertTo(processed, CV_32F, 1.0 / 255.0);
        }

        impl_->binding_tensors[impl_->input_index].from_mat(processed);
        impl_->binding_tensors[impl_->input_index].to_gpu(true);

#if NV_TENSORRT_MAJOR >= 10
        for (int i = 0; i < impl_->nb_bindings; ++i) {
            if (!impl_->context->setTensorAddress(impl_->binding_names[i].c_str(),
                                                  impl_->binding_tensors[i].gpu())) {
                std::cout << "[ERR] setTensorAddress failed for " << impl_->binding_names[i] << std::endl;
                return false;
            }
        }
        if (!impl_->context->enqueueV3(impl_->stream)) {
            std::cout << "[ERR] enqueueV3 failed" << std::endl;
            return false;
        }
#else
        std::vector<void*> bindings(static_cast<size_t>(impl_->nb_bindings), nullptr);
        for (int i = 0; i < impl_->nb_bindings; ++i) {
            bindings[i] = impl_->binding_tensors[i].gpu();
        }

        if (!impl_->context->enqueueV2(bindings.data(), impl_->stream, nullptr)) {
            std::cout << "[ERR] enqueueV2 failed" << std::endl;
            return false;
        }
#endif

        cudaStreamSynchronize(impl_->stream);
        impl_->binding_tensors[impl_->output_index].to_cpu(true);
        if (impl_->binding_tensors[impl_->output_index].type() == Tensor::Type::Float16) {
            impl_->binding_tensors[impl_->output_index].to_float();
        }
        const float* attr = nullptr;
        const nvinfer1::Dims* attr_dims = nullptr;
        if (impl_->attr_output_index >= 0) {
            impl_->binding_tensors[impl_->attr_output_index].to_cpu(true);
            if (impl_->binding_tensors[impl_->attr_output_index].type() == Tensor::Type::Float16) {
                impl_->binding_tensors[impl_->attr_output_index].to_float();
            }
            attr = reinterpret_cast<const float*>(impl_->binding_tensors[impl_->attr_output_index].cpu());
            attr_dims = &impl_->attr_output_dims;
        }

        detections.clear();
        const float* out = reinterpret_cast<const float*>(impl_->binding_tensors[impl_->output_index].cpu());
        const nvinfer1::Dims& out_dims = impl_->output_dims;
        bool parsed = parse_end2end_output(out, out_dims, 1, 0, conf_threshold, pad, scale,
                                           image_bgr.cols, image_bgr.rows, detections, attr, attr_dims, &impl_->attr_defs);
        if (!parsed) {
            parsed = parse_raw_output(out, out_dims, 1, 0, conf_threshold, nms_threshold, pad, scale,
                                      image_bgr.cols, image_bgr.rows, detections);
        }
        if (!parsed) {
            std::cout << "[ERR] unexpected output shape: " << dims_to_string(out_dims) << std::endl;
            return false;
        }
        return true;
    } catch (const cv::Exception& e) {
        std::cout << "[ERR] OpenCV exception: " << e.what() << std::endl;
        return false;
    } catch (const std::exception& e) {
        std::cout << "[ERR] exception: " << e.what() << std::endl;
        return false;
    }
}

bool Yolo26DetectEngine::infer_batch(const std::vector<cv::Mat>& images_bgr,
                               std::vector<std::vector<Detection>>& detections) {
    detections.clear();
    if (!impl_->context || images_bgr.empty()) {
        return false;
    }

    using Clock = std::chrono::high_resolution_clock;
    auto ms = [](const Clock::time_point& a, const Clock::time_point& b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto t0 = Clock::now();

    int batch = static_cast<int>(images_bgr.size());
    std::vector<cv::Rect> pads(batch);
    std::vector<float> scales(batch, 1.0f);
    std::vector<cv::Mat> processed(batch);

    std::atomic<bool> ok(true);
    cv::parallel_for_(cv::Range(0, batch), [&](const cv::Range& r) {
        for (int i = r.start; i < r.end; ++i) {
            if (!ok.load()) {
                return;
            }
            if (images_bgr[i].empty()) {
                ok.store(false);
                return;
            }
            if (!package_input(images_bgr[i], impl_->input_h, impl_->input_w, impl_->transform,
                               pads[i], scales[i], processed[i])) {
                ok.store(false);
                return;
            }
            if (processed[i].type() != CV_32F) {
                processed[i].convertTo(processed[i], CV_32F, 1.0 / 255.0);
            }
        }
    });
    if (!ok.load()) {
        return false;
    }

    auto t1 = Clock::now();

    std::vector<int> input_dims;
    if (impl_->input_dims.nbDims == 4) {
        input_dims = {batch, 3, impl_->input_h, impl_->input_w};
    } else {
        input_dims = {3, impl_->input_h, impl_->input_w};
    }
    if (!set_input_shape(input_dims)) {
        std::cout << "[ERR] set_input_shape failed for batch" << std::endl;
        return false;
    }

    Tensor& input_t = impl_->binding_tensors[impl_->input_index];
    input_t.from_vec_mat(processed);
    input_t.to_gpu(true);

    auto t2 = Clock::now();

#if NV_TENSORRT_MAJOR >= 10
    for (int i = 0; i < impl_->nb_bindings; ++i) {
        if (!impl_->context->setTensorAddress(impl_->binding_names[i].c_str(),
                                              impl_->binding_tensors[i].gpu())) {
            std::cout << "[ERR] setTensorAddress failed for " << impl_->binding_names[i] << std::endl;
            return false;
        }
    }
    if (!impl_->context->enqueueV3(impl_->stream)) {
        std::cout << "[ERR] enqueueV3 failed" << std::endl;
        return false;
    }
#else
    std::vector<void*> bindings(static_cast<size_t>(impl_->nb_bindings), nullptr);
    for (int i = 0; i < impl_->nb_bindings; ++i) {
        bindings[i] = impl_->binding_tensors[i].gpu();
    }

    if (!impl_->context->enqueueV2(bindings.data(), impl_->stream, nullptr)) {
        std::cout << "[ERR] enqueueV2 failed" << std::endl;
        return false;
    }
#endif
    cudaStreamSynchronize(impl_->stream);

    auto t3 = Clock::now();

    detections.assign(batch, {});

    Tensor& out_t = impl_->binding_tensors[impl_->output_index];
    out_t.to_cpu(true);
    if (out_t.type() == Tensor::Type::Float16) {
        out_t.to_float();
    }
    const float* attr = nullptr;
    const nvinfer1::Dims* attr_dims = nullptr;
    if (impl_->attr_output_index >= 0) {
        Tensor& attr_t = impl_->binding_tensors[impl_->attr_output_index];
        attr_t.to_cpu(true);
        if (attr_t.type() == Tensor::Type::Float16) {
            attr_t.to_float();
        }
        attr = reinterpret_cast<const float*>(attr_t.cpu());
        attr_dims = &impl_->attr_output_dims;
    }

    auto t4 = Clock::now();

    const float* out = reinterpret_cast<const float*>(out_t.cpu());
    const nvinfer1::Dims& out_dims = impl_->output_dims;

    for (int b = 0; b < batch; ++b) {
        bool parsed = parse_end2end_output(out, out_dims, batch, b, impl_->conf_threshold,
                                           pads[b], scales[b], images_bgr[b].cols,
                                           images_bgr[b].rows, detections[b], attr, attr_dims, &impl_->attr_defs);
        if (!parsed) {
            parsed = parse_raw_output(out, out_dims, batch, b, impl_->conf_threshold, impl_->nms_threshold,
                                      pads[b], scales[b], images_bgr[b].cols,
                                      images_bgr[b].rows, detections[b]);
        }
        if (!parsed) {
            std::cout << "[ERR] unexpected output shape: " << dims_to_string(out_dims) << std::endl;
            return false;
        }
    }

    auto t5 = Clock::now();
    impl_->last_profile = {ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4), ms(t4, t5)};
    impl_->has_profile = true;

    return true;
}

}  // namespace yolo
