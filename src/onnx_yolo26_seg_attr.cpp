#include "onnx_yolo26_seg_attr.h"
#include "sha1.hpp"

/**
 * @author liuyouwu1999
 * @brief YOLO26 分割 + 逐实例属性 ONNX 推理实现（seg spike）
 * @details 预处理/检测行解码/属性解码与 onnx_yolo26_attr（检测版）逐行同口径
 *          （scale≤1、round、±0.1 偏置、114 灰边、BGR→RGB、/255；组内 softmax；
 *          按类别分组 NMS）。新增：四路输出按名绑定，逐实例掩码
 *          mask = sigmoid(Σ coeff × proto)，在 proto 网格上按框裁剪、双线性
 *          上采样后按同一 letterbox 参数逆映射回原图。
 */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace yolo26_seg_attr {
namespace {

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

// 与检测版同一 INI 格式与容错约定
bool load_attr_ini(const std::string& path, std::map<int, std::vector<AttrDef>>& out) {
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

inline float sigmoidf(float v) {
    return 1.0f / (1.0f + std::exp(-v));
}

}  // namespace

YOLO26SegAttrProcessor::YOLO26SegAttrProcessor(const std::string& model_path,
                                               const std::string& labels_path,
                                               bool use_gpu,
                                               const std::string& attr_ini_path) {
    try {
        env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "YOLO26SegAttrProcessor");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(4);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        if (use_gpu) {
            std::vector<std::string> providers = Ort::GetAvailableProviders();
            bool cuda_ok = std::find(providers.begin(), providers.end(),
                                     "CUDAExecutionProvider") != providers.end();
            if (cuda_ok) {
                OrtCUDAProviderOptions cuda_options;
                options.AppendExecutionProvider_CUDA(cuda_options);
            } else {
                std::cout << "[WARN] CUDA not available, fallback to CPU\n";
            }
        }

        session_ = std::make_unique<Ort::Session>(*env_, model_path.c_str(), options);
        memory_info_ = std::make_unique<Ort::MemoryInfo>(
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault));

        try {
            Ort::TypeInfo in_type = session_->GetInputTypeInfo(0);
            auto in_shape = in_type.GetTensorTypeAndShapeInfo().GetShape();
            if (in_shape.size() == 4 && in_shape[2] > 0 && in_shape[3] > 0) {
                input_size_ = cv::Size(static_cast<int>(in_shape[3]), static_cast<int>(in_shape[2]));
            }
        } catch (const Ort::Exception&) {
        }

        Ort::AllocatorWithDefaultOptions allocator;
        const size_t num_outputs = session_->GetOutputCount();
        for (size_t i = 0; i < num_outputs; ++i) {
            Ort::AllocatedStringPtr name = session_->GetOutputNameAllocated(i, allocator);
            output_names_.push_back(name.get());
        }
        const size_t num_inputs = session_->GetInputCount();
        for (size_t i = 0; i < num_inputs; ++i) {
            Ort::AllocatedStringPtr name = session_->GetInputNameAllocated(i, allocator);
            input_names_.push_back(name.get());
        }

        std::ifstream labels_file(labels_path);
        if (labels_file.is_open()) {
            std::string line;
            while (std::getline(labels_file, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
                    line.pop_back();
                }
                if (!line.empty()) {
                    class_names_.push_back(line);
                }
            }
        } else {
            std::cout << "[WARN] failed to open labels file: " << labels_path << "\n";
        }

        if (!attr_ini_path.empty()) {
            if (!load_attr_ini(attr_ini_path, attr_defs_)) {
                throw std::runtime_error("attr ini load failed: " + attr_ini_path);
            }
        } else {
            const char* ini_env = std::getenv("YOLO26_ATTR_INI");
            if (ini_env && ini_env[0] != '\0') {
                load_attr_ini(ini_env, attr_defs_);
            } else {
                load_attr_ini("cfg/attr.ini", attr_defs_);
            }
        }

        model_loaded_ = true;
    } catch (const Ort::Exception& e) {
        std::cout << "[ERR] init onnx runtime failed: " << e.what() << "\n";
        model_loaded_ = false;
    }
}

YOLO26SegAttrProcessor::~YOLO26SegAttrProcessor() = default;

bool YOLO26SegAttrProcessor::looks_like_seg_model(const std::string& model_path) {
    try {
        Ort::Env env(ORT_LOGGING_LEVEL_FATAL, "attrkit-sniff");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
        Ort::Session session(env, model_path.c_str(), options);
        const size_t n = session.GetOutputCount();
        if (n <= 2) {
            return false;
        }
        Ort::AllocatorWithDefaultOptions allocator;
        bool has_proto = false;
        for (size_t i = 0; i < n; ++i) {
            Ort::AllocatedStringPtr name = session.GetOutputNameAllocated(i, allocator);
            if (std::string(name.get()).find("proto") != std::string::npos) {
                has_proto = true;
            }
        }
        return has_proto;
    } catch (const std::exception&) {
        return false;
    }
}

YOLO26SegAttrProcessor::PreprocessResult YOLO26SegAttrProcessor::preprocess(const cv::Mat& frame) const {
    // 与检测版逐行同口径：scale≤1、round、±0.1 偏置、114 灰边、BGR→RGB、/255
    PreprocessResult result;
    result.input_size = input_size_;
    cv::Mat resized;

    float r = std::min(static_cast<float>(input_size_.height) / frame.rows,
                       static_cast<float>(input_size_.width) / frame.cols);
    if (r > 1.0f) {
        r = 1.0f;
    }
    int new_w = static_cast<int>(std::round(frame.cols * r));
    int new_h = static_cast<int>(std::round(frame.rows * r));

    int dw = input_size_.width - new_w;
    int dh = input_size_.height - new_h;
    int pad_left = static_cast<int>(std::round(dw / 2.0f - 0.1f));
    int pad_right = static_cast<int>(std::round(dw / 2.0f + 0.1f));
    int pad_top = static_cast<int>(std::round(dh / 2.0f - 0.1f));
    int pad_bottom = static_cast<int>(std::round(dh / 2.0f + 0.1f));

    cv::resize(frame, resized, cv::Size(new_w, new_h));
    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, pad_top, pad_bottom, pad_left, pad_right,
                       cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32FC3, 1.0f / 255.0f);

    result.chw.resize(static_cast<size_t>(rgb.cols * rgb.rows * 3));
    std::vector<cv::Mat> channels(3);
    for (int i = 0; i < 3; ++i) {
        channels[i] = cv::Mat(rgb.rows, rgb.cols, CV_32FC1,
                              result.chw.data() + static_cast<size_t>(i) * rgb.cols * rgb.rows);
    }
    cv::split(rgb, channels);

    result.scale = r;
    result.pad_left = pad_left;
    result.pad_top = pad_top;
    return result;
}

cv::Mat YOLO26SegAttrProcessor::restore_mask(const float* coeff, int nm,
                                             const float* proto, int ph, int pw,
                                             float x1, float y1, float x2, float y2,
                                             int input_w, int input_h,
                                             float scale, int pad_left, int pad_top,
                                             const cv::Size& original_size,
                                             const cv::Rect& box) {
    // proto 网格上的框区域（模型输出坐标在 letterbox 输入空间，含 padding）
    float gx1 = x1 * static_cast<float>(pw) / static_cast<float>(input_w);
    float gy1 = y1 * static_cast<float>(ph) / static_cast<float>(input_h);
    float gx2 = x2 * static_cast<float>(pw) / static_cast<float>(input_w);
    float gy2 = y2 * static_cast<float>(ph) / static_cast<float>(input_h);
    int ix1 = std::max(0, static_cast<int>(std::floor(gx1)));
    int iy1 = std::max(0, static_cast<int>(std::floor(gy1)));
    int ix2 = std::min(pw, std::max(1, static_cast<int>(std::ceil(gx2))));
    int iy2 = std::min(ph, std::max(1, static_cast<int>(std::ceil(gy2))));
    if (ix2 <= ix1 || iy2 <= iy1) {
        return cv::Mat();
    }

    // proto 网格掩码（仅框内）：m = sigmoid(Σ coeff × proto)，布局 [nm][ph][pw] 行主序
    cv::Mat region(iy2 - iy1, ix2 - ix1, CV_32FC1);
    for (int gy = iy1; gy < iy2; ++gy) {
        float* dst = region.ptr<float>(gy - iy1);
        const size_t row_base = static_cast<size_t>(gy) * pw;
        for (int gx = ix1; gx < ix2; ++gx) {
            float acc = 0.0f;
            for (int k = 0; k < nm; ++k) {
                acc += coeff[k] * proto[static_cast<size_t>(k) * ph * pw + row_base + gx];
            }
            dst[gx - ix1] = sigmoidf(acc);
        }
    }

    // 区域上采样回输入尺度（F.interpolate bilinear align_corners=False 同半像素中心）
    float rx1f = static_cast<float>(ix1) * input_w / pw;
    float ry1f = static_cast<float>(iy1) * input_h / ph;
    float rx2f = static_cast<float>(ix2) * input_w / pw;
    float ry2f = static_cast<float>(iy2) * input_h / ph;
    int rx1 = std::max(0, static_cast<int>(std::floor(rx1f)));
    int ry1 = std::max(0, static_cast<int>(std::floor(ry1f)));
    int rx2 = std::min(input_w, std::max(rx1 + 1, static_cast<int>(std::ceil(rx2f))));
    int ry2 = std::min(input_h, std::max(ry1 + 1, static_cast<int>(std::ceil(ry2f))));
    cv::Mat input_mask = cv::Mat::zeros(input_h, input_w, CV_32FC1);
    if (rx2 > rx1 && ry2 > ry1) {
        cv::resize(region, input_mask(cv::Rect(rx1, ry1, rx2 - rx1, ry2 - ry1)),
                   cv::Size(rx2 - rx1, ry2 - ry1), 0, 0, cv::INTER_LINEAR);
    }

    // letterbox 逆映射：原图有效区域对应输入图 [pad_left, pad_left + W*scale)
    const int ow = original_size.width;
    const int oh = original_size.height;
    int vx1 = pad_left;
    int vy1 = pad_top;
    int vw = static_cast<int>(std::round(ow * scale));
    int vh = static_cast<int>(std::round(oh * scale));
    vw = std::min(vw, input_w - vx1);
    vh = std::min(vh, input_h - vy1);
    cv::Mat orig_mask = cv::Mat::zeros(oh, ow, CV_32FC1);
    if (vw > 0 && vh > 0) {
        cv::resize(input_mask(cv::Rect(vx1, vy1, vw, vh)), orig_mask,
                   cv::Size(ow, oh), 0, 0, cv::INTER_LINEAR);
    }

    cv::Mat out = cv::Mat::zeros(oh, ow, CV_8UC1);
    for (int y = box.y; y < box.y + box.height && y < oh; ++y) {
        if (y < 0) {
            continue;
        }
        const float* src = orig_mask.ptr<float>(y);
        uchar* dst = out.ptr<uchar>(y);
        for (int x = box.x; x < box.x + box.width && x < ow; ++x) {
            if (x < 0) {
                continue;
            }
            dst[x] = src[x] > 0.5f ? 255 : 0;
        }
    }
    return out;
}

std::vector<SegDetection> YOLO26SegAttrProcessor::detectFrame(const cv::Mat& frame,
                                                              float conf_threshold,
                                                              float iou_threshold) {
    std::vector<SegDetection> detections;
    if (!model_loaded_ || frame.empty()) {
        return detections;
    }

    // 四路输出按名绑定（导出命名为 output0 / attr_topk / mask_coeff / proto）
    int idx_det = -1, idx_attr = -1, idx_coeff = -1, idx_proto = -1;
    for (size_t i = 0; i < output_names_.size(); ++i) {
        const std::string& name = output_names_[i];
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
        std::cout << "[ERR] unexpected seg model outputs:";
        for (const auto& n : output_names_) {
            std::cout << " " << n;
        }
        std::cout << "\n";
        return detections;
    }

    const char* input_names[] = {input_names_[0].c_str()};
    std::vector<const char*> output_names;
    output_names.reserve(output_names_.size());
    for (const auto& name : output_names_) {
        output_names.push_back(name.c_str());
    }

    PreprocessResult prep = preprocess(frame);
    // 对拍诊断：输入 blob 指纹（parity_check leg3 据此选择容差策略）
    std::cerr << "blob_sha1: " << sha1_hex(prep.chw.data(), prep.chw.size() * sizeof(float)) << std::endl;

    std::vector<int64_t> input_shape = {1, 3, input_size_.height, input_size_.width};
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        *memory_info_, prep.chw.data(), prep.chw.size(), input_shape.data(), input_shape.size());
    std::vector<Ort::Value> outputs = session_->Run(
        Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
        output_names.data(), output_names.size());
    if (outputs.size() < 4) {
        return detections;
    }

    auto shape_of = [&](int idx) { return outputs[static_cast<size_t>(idx)].GetTensorTypeAndShapeInfo(); };
    auto data_of = [&](int idx) {
        return outputs[static_cast<size_t>(idx)].GetTensorMutableData<float>();
    };

    const auto det_info = shape_of(idx_det);
    std::vector<int64_t> det_shape = det_info.GetShape();
    if (det_shape.size() != 3) {
        return detections;
    }
    const int64_t rows = det_shape[1];
    const int64_t cols = det_shape[2];
    if (cols != 6) {
        return detections;
    }
    const float* det_data = data_of(idx_det);

    const auto attr_info = shape_of(idx_attr);
    std::vector<int64_t> attr_shape = attr_info.GetShape();
    const float* attr_data = data_of(idx_attr);
    const int64_t attr_rows = attr_shape.size() >= 3 ? attr_shape[1] : 0;
    const int64_t attr_cols = attr_shape.size() >= 3 ? attr_shape[2] : 0;

    const auto coeff_info = shape_of(idx_coeff);
    std::vector<int64_t> coeff_shape = coeff_info.GetShape();
    const float* coeff_data = data_of(idx_coeff);
    const int64_t coeff_rows = coeff_shape.size() >= 3 ? coeff_shape[1] : 0;
    const int64_t nm = coeff_shape.size() >= 3 ? coeff_shape[2] : 0;

    const auto proto_info = shape_of(idx_proto);
    std::vector<int64_t> proto_shape = proto_info.GetShape();
    const float* proto_data = data_of(idx_proto);
    // proto 形状兼容 [1, nm, ph, pw] 与展平 [1, nm, ph*pw]
    int64_t ph = 0, pw = 0;
    if (proto_shape.size() == 4) {
        ph = proto_shape[2];
        pw = proto_shape[3];
    } else if (proto_shape.size() == 3 && nm > 0) {
        const int64_t plane = proto_shape[2] / nm;
        ph = static_cast<int64_t>(std::sqrt(static_cast<double>(plane)));
        pw = plane / std::max<int64_t>(ph, 1);
    }

    for (int64_t i = 0; i < rows; ++i) {
        const float* ptr = det_data + i * 6;
        const float score = ptr[4];
        if (score < conf_threshold) {
            continue;
        }
        const float x1 = ptr[0], y1 = ptr[1], x2 = ptr[2], y2 = ptr[3];
        const int cls = static_cast<int>(ptr[5]);

        // 检测行逆映射与检测版逐行同口径
        const float fx = (x1 - prep.pad_left) / prep.scale;
        const float fy = (y1 - prep.pad_top) / prep.scale;
        const float fw = (x2 - x1) / prep.scale;
        const float fh = (y2 - y1) / prep.scale;
        const int x0 = std::max(0, static_cast<int>(std::round(fx)));
        const int y0 = std::max(0, static_cast<int>(std::round(fy)));
        const int xb = std::min(frame.cols - 1, static_cast<int>(std::round(fx + fw)));
        const int yb = std::min(frame.rows - 1, static_cast<int>(std::round(fy + fh)));

        SegDetection det;
        det.box = cv::Rect(x0, y0, std::max(0, xb - x0), std::max(0, yb - y0));
        det.confidence = score;
        det.class_id = cls;
        if (cls >= 0 && cls < static_cast<int>(class_names_.size())) {
            det.class_name = class_names_[static_cast<size_t>(cls)];
        }

        // 属性解码：与检测版同语义（组内 softmax、分段 argmax、列数校验）
        if (attr_rows > 0 && attr_cols > 0 && i < attr_rows) {
            auto it = attr_defs_.find(cls);
            if (it != attr_defs_.end() && !it->second.empty()) {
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

        // mask 还原（coeff 行与检测行对齐）
        if (nm > 0 && ph > 0 && pw > 0 && i < coeff_rows) {
            det.mask = restore_mask(coeff_data + i * nm, static_cast<int>(nm),
                                    proto_data, static_cast<int>(ph), static_cast<int>(pw),
                                    x1, y1, x2, y2,
                                    input_size_.width, input_size_.height,
                                    prep.scale, prep.pad_left, prep.pad_top,
                                    frame.size(), det.box);
        }

        detections.push_back(std::move(det));
    }

    if (!detections.empty()) {
        std::vector<SegDetection> nms_results;
        nms(detections, iou_threshold, nms_results);
        return nms_results;
    }
    return detections;
}

void YOLO26SegAttrProcessor::softmax_argmax(const float* logits, int n, int& best_idx, float& best_prob) {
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

void YOLO26SegAttrProcessor::nms(const std::vector<SegDetection>& detections,
                                 float iou_threshold,
                                 std::vector<SegDetection>& out) {
    std::vector<int> order(static_cast<size_t>(detections.size()));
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
            // 同类别才互相抑制（与检测版/TensorRT nms_by_class 同语义）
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

void YOLO26SegAttrProcessor::drawResults(cv::Mat& frame,
                                         const std::vector<SegDetection>& detections,
                                         float font_scale) {
    for (const auto& d : detections) {
        // 掩码着色：类 id 决定色相，45% 透明叠加
        if (!d.mask.empty()) {
            const double hue = (d.class_id * 57) % 180;
            cv::Mat color(frame.size(), CV_8UC3, cv::Scalar(0, 0, 0));
            std::vector<cv::Mat> ch(3, d.mask);
            cv::Mat hsv;
            cv::merge(ch, hsv);
            cv::cvtColor(hsv, color, cv::COLOR_HSV2BGR);
            cv::Mat blend = frame.clone();
            color.copyTo(blend, d.mask);
            cv::addWeighted(blend, 0.45, frame, 0.55, 0.0, frame);
        }
        const cv::Scalar green(0, 200, 0);
        cv::rectangle(frame, d.box, green, 2);
        std::string label = d.class_name.empty() ? ("id=" + std::to_string(d.class_id)) : d.class_name;
        label += " " + std::to_string(static_cast<int>(d.confidence * 100 + 0.5f)) + "%";
        int base = std::max(d.box.y - 6, static_cast<int>(font_scale * 22) + 4);
        cv::putText(frame, label, cv::Point(d.box.x, base), cv::FONT_HERSHEY_SIMPLEX,
                    font_scale, green, 2);
        int row = 1;
        for (const auto& a : d.attributes) {
            std::string line = a.name + "=" + a.value_name + " "
                             + std::to_string(static_cast<int>(a.confidence * 100 + 0.5f)) + "%";
            cv::putText(frame, line, cv::Point(d.box.x, base + static_cast<int>(row * font_scale * 20)),
                        cv::FONT_HERSHEY_SIMPLEX, font_scale * 0.85f, cv::Scalar(0, 0, 0), 1);
            ++row;
        }
    }
}

}  // namespace yolo26_seg_attr
