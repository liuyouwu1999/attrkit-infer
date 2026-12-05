// 单图推理 demo：加载 ONNX 属性模型 + 标签 + 属性 INI，输出 JSON 结果。
// 用法: onnx_demo <model.onnx> <labels.txt> <image> [--ini attr.ini] [--out annotated.jpg]
#include "onnx_yolo26_attr.h"

#include <opencv2/imgcodecs.hpp>
#include <stdexcept>

#include <cstdlib>
#include <iostream>
#include <string>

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
    std::string out_path;
    for (int i = 4; i < argc; ++i) {
        if (std::string(argv[i]) == "--ini" && i + 1 < argc) {
#ifdef _WIN32
            _putenv_s("YOLO26_ATTR_INI", argv[i + 1]);
#else
            setenv("YOLO26_ATTR_INI", argv[i + 1], 1);
#endif
            ++i;
        } else if (std::string(argv[i]) == "--out" && i + 1 < argc) {
            out_path = argv[i + 1];
            ++i;
        }
    }

    yolo26_attr::YOLO26AttrProcessor processor(model, labels, /*use_gpu=*/false);
    if (!processor.isLoaded()) {
        std::cout << "[ERR] model load failed\n";
        return 1;
    }

    cv::Mat frame = cv::imread(image);
    if (frame.empty()) {
        std::cout << "[ERR] cannot read image: " << image << "\n";
        return 1;
    }

    std::vector<yolo26_attr::Detection> detections;
    try {
        detections = processor.detectFrame(frame);
    } catch (const std::exception& e) {
        std::cout << "[ERR] inference failed: " << e.what() << "\n";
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
        processor.drawResults(frame, detections);
        cv::imwrite(out_path, frame);
        std::cerr << "[out] annotated image saved to " << out_path << "\n";
    }
    return 0;
}
