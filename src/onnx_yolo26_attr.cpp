#include "onnx_yolo26_attr.h"
#include "sha1.hpp"

/**
 * @author liuyouwu1999
 * @brief YOLO26_attr ONNX 推理实现
 * @details 负责模型加载、预处理、推理与后处理。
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

namespace yolo26_attr {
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

// 解析属性定义 INI：[class_<id>] 段内 attr<N>_name / attr<N>_values（逗号分隔，索引即值）。
// 与 TensorRT 引擎侧 (trt_yolo26_attr) 使用同一 INI 格式约定。
// 返回 false 表示文件打不开；文件打开但内容为空不算失败。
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

// 点在多边形内判定（射线法），只依赖 core，兼容任意 OpenCV 版本
bool point_in_polygon(const std::vector<cv::Point>& poly, const cv::Point2f& pt) {
    bool inside = false;
    const size_t n = poly.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const float ax = static_cast<float>(poly[i].x);
        const float ay = static_cast<float>(poly[i].y);
        const float bx = static_cast<float>(poly[j].x);
        const float by = static_cast<float>(poly[j].y);
        if ((ay > pt.y) != (by > pt.y) &&
            pt.x < (bx - ax) * (pt.y - ay) / (by - ay) + ax) {
            inside = !inside;
        }
    }
    return inside;
}

}  // namespace

YOLO26AttrProcessor::YOLO26AttrProcessor(const std::string& model_path,
                                 const std::string& labels_path,
                                 bool use_gpu,
                                 const std::string& attr_ini_path) {
    try {
        env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "YOLO26AttrProcessor");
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

        // 从模型读取输入尺寸（W,H）；动态输入模型保持默认回退值
        try {
            Ort::TypeInfo in_type = session_->GetInputTypeInfo(0);
            auto in_shape = in_type.GetTensorTypeAndShapeInfo().GetShape();
            if (in_shape.size() == 4 && in_shape[2] > 0 && in_shape[3] > 0) {
                input_size_ = cv::Size(static_cast<int>(in_shape[3]), static_cast<int>(in_shape[2]));
            }
        } catch (const Ort::Exception&) {
        }

        Ort::AllocatorWithDefaultOptions allocator;
        size_t num_inputs = session_->GetInputCount();
        size_t num_outputs = session_->GetOutputCount();
        for (size_t i = 0; i < num_inputs; ++i) {
            Ort::AllocatedStringPtr name = session_->GetInputNameAllocated(i, allocator);
            input_names_.push_back(name.get());
        }
        for (size_t i = 0; i < num_outputs; ++i) {
            Ort::AllocatedStringPtr name = session_->GetOutputNameAllocated(i, allocator);
            output_names_.push_back(name.get());
        }

        std::ifstream labels_file(labels_path);
        if (labels_file.is_open()) {
            std::string line;
            while (std::getline(labels_file, line)) {
                if (!line.empty()) {
                    class_names_.push_back(line);
                }
            }
            labels_file.close();
        } else {
            std::cout << "[WARN] failed to open labels file: " << labels_path << "\n";
        }

        // 属性定义按实例持有：显式路径优先（打不开直接抛错，不静默产出无属性结果）；
        // 留空时回退 YOLO26_ATTR_INI 环境变量、工作目录 cfg/attr.ini（与引擎侧约定一致）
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

YOLO26AttrProcessor::~YOLO26AttrProcessor() = default;

YOLO26AttrProcessor::PreprocessResult YOLO26AttrProcessor::preprocess(const cv::Mat& frame) const {
    PreprocessResult result;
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
                              result.chw.data() + i * rgb.cols * rgb.rows);
    }
    cv::split(rgb, channels);

    result.scale = r;
    result.pad_left = pad_left;
    result.pad_top = pad_top;
    result.resized_shape = padded.size();
    return result;
}

std::vector<Detection> YOLO26AttrProcessor::detectFrame(const cv::Mat& frame,
                                                    float confThreshold,
                                                    float iouThreshold) {
    if (!model_loaded_ || frame.empty()) {
        return {};
    }

    const char* input_names[] = {input_names_[0].c_str()};
    std::vector<const char*> output_names;
    output_names.reserve(output_names_.size());
    for (const auto& name : output_names_) {
        output_names.push_back(name.c_str());
    }

    // 输入尺寸：模型元数据可读则用之；部分构建 GetShape 为空——此时从首跑异常消息自愈
    // （ORT 报错含 "index: N Got: X Expected: Y"），解析 Expected 并重试一次。
    std::vector<Ort::Value> outputs;
    PreprocessResult prep;
    for (int attempt = 0; attempt < 2; ++attempt) {
        prep = preprocess(frame);
        // 对拍诊断：把引擎输入 blob 的指纹打到 stderr（parity_check leg3 据此选择容差策略）
        std::cerr << "blob_sha1: " << sha1_hex(prep.chw.data(), prep.chw.size() * sizeof(float)) << std::endl;
        std::vector<int64_t> input_shape = {1, 3, input_size_.height, input_size_.width};
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            *memory_info_, prep.chw.data(), prep.chw.size(),
            input_shape.data(), input_shape.size());
        try {
            outputs = session_->Run(Ort::RunOptions{nullptr},
                                    input_names, &input_tensor, 1,
                                    output_names.data(), output_names.size());
            break;
        } catch (const Ort::Exception& e) {
            if (attempt == 1) {
                throw;
            }
            const std::string what = e.what();
            const auto pos = what.find("Expected: ");
            if (pos == std::string::npos) {
                throw;
            }
            try {
                const int expected = std::stoi(what.substr(pos + 10));
                input_size_ = cv::Size(expected, expected);
                std::cerr << "[infer] input size self-healed to " << expected << "\n";
            } catch (const std::logic_error&) {
                throw;
            }
        }
    }
    if (outputs.empty()) {
        return {};
    }

    float* output_data = outputs[0].GetTensorMutableData<float>();
    auto info = outputs[0].GetTensorTypeAndShapeInfo();
    std::vector<int64_t> output_shape = info.GetShape();

    const float* attr_data = nullptr;
    std::vector<int64_t> attr_shape;
    if (outputs.size() > 1) {
        for (size_t i = 1; i < outputs.size(); ++i) {
            const std::string& name = output_names_[i];
            if (name.find("attr") != std::string::npos) {
                attr_data = outputs[i].GetTensorMutableData<float>();
                auto attr_info = outputs[i].GetTensorTypeAndShapeInfo();
                attr_shape = attr_info.GetShape();
                break;
            }
        }
    }

    return postprocess(frame.size(), prep, output_data, output_shape, attr_data, attr_shape,
                       confThreshold, iouThreshold);
}

std::vector<Detection> YOLO26AttrProcessor::postprocess(const cv::Size& original_size,
                                                    const PreprocessResult& prep,
                                                    const float* output,
                                                    const std::vector<int64_t>& output_shape,
                                                    const float* attr_output,
                                                    const std::vector<int64_t>& attr_shape,
                                                    float conf_threshold,
                                                    float iou_threshold) const {
    std::vector<Detection> detections;
    if (output_shape.size() < 3) {
        return detections;
    }

    int64_t dim1 = output_shape[1];
    int64_t dim2 = output_shape[2];
    bool use_attr = (dim2 == 6 || dim1 == 6);
    int64_t attr_rows = 0;
    int64_t attr_cols = 0;
    if (use_attr && attr_output && attr_shape.size() >= 3) {
        attr_rows = attr_shape[1];
        attr_cols = attr_shape[2];
    }

    auto add_det = [&](float x1, float y1, float x2, float y2, float score, int cls, int det_index) {
        if (score < conf_threshold) {
            return;
        }

        float x = (x1 - prep.pad_left) / prep.scale;
        float y = (y1 - prep.pad_top) / prep.scale;
        float w = (x2 - x1) / prep.scale;
        float h = (y2 - y1) / prep.scale;

        int x0 = std::max(0, static_cast<int>(std::round(x)));
        int y0 = std::max(0, static_cast<int>(std::round(y)));
        int x1c = std::min(original_size.width - 1, static_cast<int>(std::round(x + w)));
        int y1c = std::min(original_size.height - 1, static_cast<int>(std::round(y + h)));

        Detection det;
        det.box = cv::Rect(x0, y0, std::max(0, x1c - x0), std::max(0, y1c - y0));
        det.confidence = score;
        det.class_id = cls;
        if (cls >= 0 && cls < static_cast<int>(class_names_.size())) {
            det.class_name = class_names_[static_cast<size_t>(cls)];
        }

        // INI 驱动的逐实例属性解码：attr 输出按检测行对齐，按属性组分段 argmax
        if (attr_output && attr_rows > 0 && attr_cols > 0 && det_index >= 0 &&
            det_index < static_cast<int>(attr_rows)) {
            auto it = attr_defs_.find(cls);
            if (it != attr_defs_.end() && !it->second.empty()) {
                const float* attr_ptr = attr_output + static_cast<int64_t>(det_index) * attr_cols;
                int total = 0;
                for (const auto& d : it->second) {
                    total += static_cast<int>(d.values.size());
                }
                if (total == static_cast<int>(attr_cols)) {
                    int offset = 0;
                    for (const auto& d : it->second) {
                        if (d.values.empty() || d.name.empty()) {
                            // 跳号或只写 values 的槽位：无完整属性定义，如实跳过
                            offset += static_cast<int>(d.values.size());
                            continue;
                        }
                        int best = 0;
                        float best_prob = 0.0f;
                        // 置信度与 TensorRT 后端同语义：组内 softmax 概率（0–1），argmax 不变
                        softmax_argmax(attr_ptr + offset, static_cast<int>(d.values.size()), best, best_prob);
                        det.attributes.push_back({d.name, best, d.values[static_cast<size_t>(best)], best_prob});
                        offset += static_cast<int>(d.values.size());
                    }
                }
            }
        }

        detections.push_back(det);
    };

    if (dim2 == 6) {
        // (B, N, 6)
        int64_t num = dim1;
        for (int64_t i = 0; i < num; ++i) {
            const float* ptr = output + i * 6;
            add_det(ptr[0], ptr[1], ptr[2], ptr[3], ptr[4], static_cast<int>(ptr[5]), static_cast<int>(i));
        }
        return detections;
    }

    if (dim1 == 6) {
        // (B, 6, N)
        int64_t num = dim2;
        for (int64_t i = 0; i < num; ++i) {
            float x1 = output[0 * num + i];
            float y1 = output[1 * num + i];
            float x2 = output[2 * num + i];
            float y2 = output[3 * num + i];
            float score = output[4 * num + i];
            int cls = static_cast<int>(output[5 * num + i]);
            add_det(x1, y1, x2, y2, score, cls, static_cast<int>(i));
        }
        return detections;
    }

    // Raw output (B, 4 + nc, N)
    int num_features = static_cast<int>(dim1);
    int num_dets = static_cast<int>(dim2);
    int num_classes = num_features - 4;
    if (num_classes <= 0) {
        return detections;
    }

    for (int i = 0; i < num_dets; ++i) {
        float cx = output[0 * num_dets + i];
        float cy = output[1 * num_dets + i];
        float w = output[2 * num_dets + i];
        float h = output[3 * num_dets + i];

        float max_score = 0.0f;
        int max_cls = -1;
        for (int c = 0; c < num_classes; ++c) {
            float score = output[(4 + c) * num_dets + i];
            if (score > max_score) {
                max_score = score;
                max_cls = c;
            }
        }
        if (max_score < conf_threshold) {
            continue;
        }
        float x1 = cx - w / 2.0f;
        float y1 = cy - h / 2.0f;
        float x2 = cx + w / 2.0f;
        float y2 = cy + h / 2.0f;
        add_det(x1, y1, x2, y2, max_score, max_cls, i);
    }

    if (!detections.empty()) {
        std::vector<Detection> nms_results;
        nms(detections, iou_threshold, nms_results);
        return nms_results;
    }
    return detections;
}

void YOLO26AttrProcessor::softmax_argmax(const float* logits, int n, int& best_idx, float& best_prob) {
    // 与 TensorRT 引擎 (trt_yolo26_attr.cpp softmax_argmax) 数值实现一致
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

void YOLO26AttrProcessor::nms(const std::vector<Detection>& detections,
                          float iou_threshold,
                          std::vector<Detection>& out) {
    out.clear();
    if (detections.empty()) {
        return;
    }

    std::vector<Detection> sorted = detections;
    std::sort(sorted.begin(), sorted.end(),
              [](const Detection& a, const Detection& b) { return a.confidence > b.confidence; });

    std::vector<bool> suppressed(sorted.size(), false);
    for (size_t i = 0; i < sorted.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }
        out.push_back(sorted[i]);
        for (size_t j = i + 1; j < sorted.size(); ++j) {
            if (suppressed[j]) {
                continue;
            }
            // 按类别分组抑制：不同类别的框即使高度重叠也不互相抑制（与 TensorRT nms_by_class 同语义）
            if (sorted[j].class_id == sorted[i].class_id &&
                iou_rect(sorted[i].box, sorted[j].box) > iou_threshold) {
                suppressed[j] = true;
            }
        }
    }
}

void YOLO26AttrProcessor::drawResults(cv::Mat& frame,
                                  const std::vector<Detection>& detections,
                                  float fontScale) const {
    cv::Scalar color(0, 255, 0);
    for (const auto& det : detections) {
        cv::rectangle(frame, det.box, color, 2);
        std::string label = det.class_name.empty()
            ? ("id=" + std::to_string(det.class_id))
            : det.class_name;
        for (const auto& attr : det.attributes) {
            label += " " + attr.name + "=" + attr.value_name;
        }

        int font_height = std::max(12, static_cast<int>(fontScale * 30));
        int x = std::max(det.box.x, 0);
        int y = std::max(det.box.y, font_height);

        int baseline = 0;
        cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, fontScale, 1, &baseline);
        int text_width = text_size.width;
        int text_height = std::max(font_height, text_size.height);
        cv::rectangle(frame,
                      cv::Rect(x, y - text_height, text_width + 4, text_height + 4),
                      color, cv::FILLED);
        cv::putText(frame, label, cv::Point(x + 2, y),
                    cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(0, 0, 0), 1);
    }
}

void YOLO26AttrProcessor::setRoiArea(const std::vector<cv::Point>& points) {
    roi_area_ = points;
    use_roi_ = !points.empty();
}

int YOLO26AttrProcessor::countInRoiAndDraw(cv::Mat& frame, const std::vector<Detection>& detections) {
    int total = 0;
    if (use_roi_ && !roi_area_.empty()) {
        std::vector<std::vector<cv::Point>> contours{roi_area_};
        cv::drawContours(frame, contours, -1, cv::Scalar(0, 0, 255), 2);
    }
    for (const auto& det : detections) {
        const cv::Point2f center(det.box.x + det.box.width / 2.0f,
                                 det.box.y + det.box.height / 2.0f);
        if (use_roi_ && !roi_area_.empty() && !point_in_polygon(roi_area_, center)) {
            continue;
        }
        ++total;
        cv::rectangle(frame, det.box, cv::Scalar(0, 255, 0), 2);
    }
    return total;
}

}  // namespace yolo26_attr
