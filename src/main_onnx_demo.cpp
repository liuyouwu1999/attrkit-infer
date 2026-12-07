// 单图推理 demo：加载 ONNX 属性模型 + 标签 + 属性 INI，输出 JSON 结果。
// 走 attrkit 统一接口（attrkit::Detector）；两套后端的对外说明见 include/attrkit/detector.hpp。
// 用法: onnx_demo <model.onnx> <labels.txt> <image> [--ini attr.ini] [--out annotated.jpg]
#include "attrkit/detector.hpp"

#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <string>
#include <iostream>

// Escape a UTF-8 string for JSON output (labels.txt is user-supplied and may
// contain quotes or backslashes; control characters are dropped).
static std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char ch : in) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20) continue;  // drop other control chars
                out += static_cast<char>(ch);
        }
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cout << "usage: onnx_demo <model.onnx> <labels.txt> <image> [--ini attr.ini] [--out annotated.jpg]\n";
        return 2;
    }
    const std::string model = argv[1];
    const std::string labels = argv[2];
    const std::string image = argv[3];
    std::string ini_path;
    std::string out_path;
    for (int i = 4; i < argc; ++i) {
        if (std::string(argv[i]) == "--ini" && i + 1 < argc) {
            ini_path = argv[i + 1];
            ++i;
        } else if (std::string(argv[i]) == "--out" && i + 1 < argc) {
            out_path = argv[i + 1];
            ++i;
        }
    }

    cv::Mat frame = cv::imread(image);
    if (frame.empty()) {
        std::cout << "[ERR] cannot read image: " << image << "\n";
        return 1;
    }

    std::vector<attrkit::Detection> detections;
    try {
        attrkit::DetectorOptions opt;
        opt.backend = attrkit::Backend::OnnxRuntime;
        opt.model_path = model;
        opt.labels_path = labels;
        opt.attr_ini_path = ini_path;
        attrkit::Detector detector(opt);
        detections = detector.detect(frame);
    } catch (const std::exception& e) {
        std::cout << "[ERR] " << e.what() << "\n";
        return 1;
    }

    std::cout << "[\n";
    for (size_t i = 0; i < detections.size(); ++i) {
        const auto& d = detections[i];
        std::cout << "  {\"box\": [" << d.box.x << ", " << d.box.y << ", "
                  << d.box.width << ", " << d.box.height << "], "
                  << "\"confidence\": " << d.confidence << ", "
                  << "\"class_id\": " << d.class_id << ", "
                  << "\"class_name\": \"" << json_escape(d.class_name) << "\", "
                  << "\"attributes\": [";
        for (size_t j = 0; j < d.attributes.size(); ++j) {
            const auto& a = d.attributes[j];
            std::cout << "{\"name\": \"" << json_escape(a.name) << "\", \"value\": " << a.value
                      << ", \"value_name\": \"" << json_escape(a.value_name) << "\", "
                      << "\"confidence\": " << a.confidence << "}";
            if (j + 1 < d.attributes.size()) {
                std::cout << ", ";
            }
        }
        std::cout << "]}";
        if (i + 1 < detections.size()) {
            std::cout << ",";
        }
        std::cout << "\n";
    }
    std::cout << "]\n";

    if (!out_path.empty()) {
        attrkit::Detector::draw(frame, detections);
        cv::imwrite(out_path, frame);
        std::cerr << "[out] annotated image saved to " << out_path << "\n";
    }
    return 0;
}
