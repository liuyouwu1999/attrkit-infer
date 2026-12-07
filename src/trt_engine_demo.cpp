// TensorRT 引擎单图推理 demo：加载 *.engine + 标签 + 属性 INI，输出与 onnx_demo 同款 JSON。
// 用法: trt_engine_demo <model.engine> <labels.txt> <image> [--ini attr.ini]
// 属性 INI 路径经 init() 逐实例传入；留空时后端按 YOLO26_ATTR_INI / cfg/attr.ini 兜底。
#include "trt_yolo26_attr.h"

#include <opencv2/imgcodecs.hpp>

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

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
                if (ch < 0x20) continue;
                out += static_cast<char>(ch);
        }
    }
    return out;
}

static std::vector<std::string> read_labels(const std::string& path) {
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

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cout << "usage: trt_engine_demo <model.engine> <labels.txt> <image> [--ini attr.ini]\n";
        return 2;
    }
    const std::string engine_path = argv[1];
    const std::string labels_path = argv[2];
    const std::string image = argv[3];
    std::string attr_ini_path;
    for (int i = 4; i < argc; ++i) {
        if (std::string(argv[i]) == "--ini" && i + 1 < argc) {
            attr_ini_path = argv[i + 1];
            ++i;
        }
    }

    const std::vector<std::string> labels = read_labels(labels_path);

    yolo::Yolo26DetectEngine engine;
    std::vector<yolo::Detection> detections;
    try {
        if (!engine.init(engine_path, /*input_w=*/0, /*input_h=*/0, /*device_id=*/0,
                         attr_ini_path)) {
            std::cout << "[ERR] TensorRT engine load failed: " << engine_path << "\n";
            return 1;
        }
        engine.set_thresholds(0.25f, 0.45f);

        cv::Mat frame = cv::imread(image);
        if (frame.empty()) {
            std::cout << "[ERR] cannot read image: " << image << "\n";
            return 1;
        }

        if (!engine.infer(frame, detections, 0.25f, 0.45f)) {
            std::cout << "[ERR] TensorRT inference failed\n";
            return 1;
        }
    } catch (const std::exception& e) {
        // 属性 INI 显式路径打不开时 init 抛错；与 onnx_demo 同款报错形态
        std::cout << "[ERR] " << e.what() << "\n";
        return 1;
    }

    std::cout << "[\n";
    for (size_t i = 0; i < detections.size(); ++i) {
        const auto& d = detections[i];
        std::string class_name = d.class_id >= 0 && static_cast<size_t>(d.class_id) < labels.size()
                                     ? labels[static_cast<size_t>(d.class_id)]
                                     : "id=" + std::to_string(d.class_id);
        std::cout << "  {\"box\": [" << d.box.x << ", " << d.box.y << ", "
                  << d.box.width << ", " << d.box.height << "], "
                  << "\"confidence\": " << d.confidence << ", "
                  << "\"class_id\": " << d.class_id << ", "
                  << "\"class_name\": \"" << json_escape(class_name) << "\", "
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
    return 0;
}
