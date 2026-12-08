#include "attrkit/detector.hpp"

#include "onnx_yolo26_attr.h"
#include "onnx_yolo26_seg_attr.h"

#ifdef ATTRKIT_WITH_TENSORRT
#include "trt_yolo26_attr.h"
#endif

#include <opencv2/imgproc.hpp>

#include <fstream>
#include <stdexcept>
#include <utility>

namespace attrkit {
namespace {

std::vector<std::string> read_labels(const std::string& path) {
    std::vector<std::string> labels;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
            line.pop_back();
        }
        if (!line.empty()) {
            labels.push_back(line);
        }
    }
    return labels;
}

// 属性 INI 路径由 DetectorOptions::attr_ini_path 逐实例传给后端，本库不改进程环境；
// 环境变量 YOLO26_ATTR_INI / 工作目录 cfg/attr.ini 仅作为后端留空时的兜底约定。
AttrItem to_attr(const yolo26_attr::AttrItem& a) {
    AttrItem out;
    out.name = a.name;
    out.value = a.value;
    out.value_name = a.value_name;
    out.confidence = a.confidence;
    return out;
}

AttrItem to_attr(const yolo26_seg_attr::AttrItem& a) {
    AttrItem out;
    out.name = a.name;
    out.value = a.value;
    out.value_name = a.value_name;
    out.confidence = a.confidence;
    return out;
}

}  // namespace

struct Detector::Impl {
    DetectorOptions options;
    std::vector<std::string> labels;
    std::unique_ptr<yolo26_attr::YOLO26AttrProcessor> onnx;
    std::unique_ptr<yolo26_seg_attr::YOLO26SegAttrProcessor> onnx_seg;
#ifdef ATTRKIT_WITH_TENSORRT
    std::unique_ptr<yolo::Yolo26DetectEngine> trt;
#endif
    float conf_threshold = 0.25f;
    float nms_threshold = 0.45f;

    explicit Impl(const DetectorOptions& o)
        : options(o), conf_threshold(o.conf_threshold), nms_threshold(o.nms_threshold) {
        if (o.model_path.empty()) {
            throw std::runtime_error("attrkit: model_path is empty");
        }
        if (o.labels_path.empty()) {
            throw std::runtime_error("attrkit: labels_path is empty");
        }
        if (o.backend == Backend::OnnxRuntime) {
            // 按模型输出路由：分割属性模型（四路含 proto）走 seg 引擎，检测模型走检测引擎
            if (yolo26_seg_attr::YOLO26SegAttrProcessor::looks_like_seg_model(o.model_path)) {
                onnx_seg = std::make_unique<yolo26_seg_attr::YOLO26SegAttrProcessor>(
                    o.model_path, o.labels_path, /*use_gpu=*/false, o.attr_ini_path);
                if (!onnx_seg->isLoaded()) {
                    throw std::runtime_error("attrkit: ONNX seg model load failed: " + o.model_path);
                }
            } else {
                onnx = std::make_unique<yolo26_attr::YOLO26AttrProcessor>(
                    o.model_path, o.labels_path, /*use_gpu=*/false, o.attr_ini_path);
                if (!onnx->isLoaded()) {
                    throw std::runtime_error("attrkit: ONNX model load failed: " + o.model_path);
                }
            }
        } else {
#ifdef ATTRKIT_WITH_TENSORRT
            labels = read_labels(o.labels_path);
            trt = std::make_unique<yolo::Yolo26DetectEngine>();
            if (!trt->init(o.model_path, o.input_width, o.input_height, o.device_id,
                           o.attr_ini_path)) {
                throw std::runtime_error("attrkit: TensorRT engine init failed: " + o.model_path);
            }
            trt->set_thresholds(o.conf_threshold, o.nms_threshold);
#else
            throw std::runtime_error(
                "attrkit: built without TensorRT support (rebuild with -DATTRKIT_WITH_TENSORRT=ON)");
#endif
        }
    }

    std::vector<Detection> detect(const cv::Mat& frame) {
        std::vector<Detection> out;
        if (onnx_seg) {
            for (const auto& d : onnx_seg->detectFrame(frame, conf_threshold, nms_threshold)) {
                Detection det;
                det.box = d.box;
                det.confidence = d.confidence;
                det.class_id = d.class_id;
                det.class_name = d.class_name;
                det.mask = d.mask;
                for (const auto& a : d.attributes) {
                    det.attributes.push_back(to_attr(a));
                }
                out.push_back(std::move(det));
            }
            return out;
        }
        if (onnx) {
            for (const auto& d : onnx->detectFrame(frame, conf_threshold, nms_threshold)) {
                Detection det;
                det.box = d.box;
                det.confidence = d.confidence;
                det.class_id = d.class_id;
                det.class_name = d.class_name;
                for (const auto& a : d.attributes) {
                    det.attributes.push_back(to_attr(a));
                }
                out.push_back(std::move(det));
            }
            return out;
        }
#ifdef ATTRKIT_WITH_TENSORRT
        std::vector<yolo::Detection> dets;
        if (!trt->infer(frame, dets, conf_threshold, nms_threshold)) {
            throw std::runtime_error("attrkit: TensorRT inference failed");
        }
        for (const auto& d : dets) {
            Detection det;
            det.box = d.box;
            det.confidence = d.confidence;
            det.class_id = d.class_id;
            if (d.class_id >= 0 && static_cast<size_t>(d.class_id) < labels.size()) {
                det.class_name = labels[static_cast<size_t>(d.class_id)];
            }
            for (const auto& a : d.attributes) {
                AttrItem item;
                item.name = a.name;
                item.value = a.value;
                item.value_name = a.value_name;
                item.confidence = a.confidence;
                det.attributes.push_back(item);
            }
            out.push_back(std::move(det));
        }
        return out;
#else
        return out;  // 不可达：TRT 分支在构造时已抛错
#endif
    }
};

Detector::Detector(const DetectorOptions& options) : impl_(std::make_unique<Impl>(options)) {}
Detector::~Detector() = default;
Detector::Detector(Detector&&) noexcept = default;
Detector& Detector::operator=(Detector&&) noexcept = default;

std::vector<Detection> Detector::detect(const cv::Mat& frame_bgr) {
    if (!impl_) {
        throw std::runtime_error("attrkit: Detector used after move");
    }
    return impl_->detect(frame_bgr);
}

void Detector::set_conf_threshold(float value) {
    impl_->conf_threshold = value;
}

void Detector::set_nms_threshold(float value) {
    impl_->nms_threshold = value;
}

// 后端无关的标注绘制：掩码着色（分割模型）+ 框 + 类别/置信度 + 逐属性一行
void Detector::draw(cv::Mat& frame, const std::vector<Detection>& detections, float font_scale) {
    const auto green = cv::Scalar(0, 200, 0);
    for (const auto& d : detections) {
        if (!d.mask.empty()) {
            cv::Mat color(frame.size(), CV_8UC3, cv::Scalar(0, 0, 0));
            std::vector<cv::Mat> ch(3, d.mask);
            cv::Mat hsv;
            cv::merge(ch, hsv);
            cv::cvtColor(hsv, color, cv::COLOR_HSV2BGR);
            cv::Mat blend = frame.clone();
            color.copyTo(blend, d.mask);
            cv::addWeighted(blend, 0.45, frame, 0.55, 0.0, frame);
        }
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

}  // namespace attrkit
