// seg_demo：attrkit::Detector 门面的分割属性推理 CLI（parity leg3 / 耗时测量用）。
// 用法：seg_demo <model.onnx|engine> <labels.txt> <image.jpg> [--ini path] [--conf t] [--repeat N]
// --repeat N>1 时在 stderr 打印平均单帧耗时（含预处理与解码的整条流水线）。
// stdout 输出 JSON 数组（box [x,y,w,h] / confidence / class_id / class_name /
// attributes / mask_rle），掩码为原图尺寸的 COCO 无压缩 RLE（列扫描）。
// 引擎把输入 blob 指纹打到 stderr（parity leg3 据此分级容差）。
#include <attrkit/detector.hpp>

#include <opencv2/imgcodecs.hpp>

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace attrkit;

namespace {

// COCO 无压缩 RLE（列扫描）：counts 交替 0 段/1 段，首段为 0 的长度
std::vector<int64_t> rle_encode(const cv::Mat& mask) {
    const int h = mask.rows;
    const int w = mask.cols;
    std::vector<int64_t> counts;
    int prev = 0;
    int64_t run = 0;
    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) {
            const int v = mask.at<uchar>(y, x) != 0 ? 1 : 0;
            if (v == prev) {
                ++run;
            } else {
                counts.push_back(run);
                prev = v;
                run = 1;
            }
        }
    }
    counts.push_back(run);
    return counts;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cout << "usage: " << argv[0]
                  << " <model> <labels.txt> <image.jpg> [--ini path] [--conf t]\n";
        return 2;
    }
    const std::string model = argv[1];
    const std::string labels = argv[2];
    const std::string image = argv[3];
    std::string ini;
    float conf = 0.25f;
    int repeat = 1;
    for (int i = 4; i < argc; i += 2) {
        const std::string flag = argv[i];
        if (i + 1 >= argc) {
            break;
        }
        if (flag == "--ini") {
            ini = argv[i + 1];
        } else if (flag == "--conf") {
            conf = std::stof(argv[i + 1]);
        } else if (flag == "--repeat") {
            repeat = std::stoi(argv[i + 1]);
        }
    }

    DetectorOptions opts;
    opts.backend = Backend::OnnxRuntime;
    opts.model_path = model;
    opts.labels_path = labels;
    opts.attr_ini_path = ini;
    opts.conf_threshold = conf;
    Detector detector(opts);

    const cv::Mat frame = cv::imread(image);
    if (frame.empty()) {
        std::cerr << "failed to read image: " << image << "\n";
        return 2;
    }
    std::vector<Detection> dets = detector.detect(frame);
    if (repeat > 1) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < repeat; ++i) {
            dets = detector.detect(frame);
        }
        const double wall = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count() / repeat;
        std::cerr << "profile_avg_ms: wall " << wall << std::endl;
    }

    std::cout << "[";
    bool first = true;
    for (const auto& d : dets) {
        if (!first) {
            std::cout << ",";
        }
        first = false;
        std::cout << "{\"box\":[" << d.box.x << "," << d.box.y << ","
                  << d.box.width << "," << d.box.height << "]"
                  << ",\"confidence\":" << d.confidence
                  << ",\"class_id\":" << d.class_id
                  << ",\"class_name\":\"" << d.class_name << "\""
                  << ",\"attributes\":[";
        bool first_attr = true;
        for (const auto& a : d.attributes) {
            if (!first_attr) {
                std::cout << ",";
            }
            first_attr = false;
            std::cout << "{\"name\":\"" << a.name << "\",\"value\":" << a.value
                      << ",\"value_name\":\"" << a.value_name
                      << "\",\"confidence\":" << a.confidence << "}";
        }
        std::cout << "]";
        if (!d.mask.empty()) {
            std::cout << ",\"mask_rle\":{\"size\":[" << d.mask.rows << "," << d.mask.cols
                      << "],\"counts\":[";
            const auto counts = rle_encode(d.mask);
            for (size_t i = 0; i < counts.size(); ++i) {
                if (i) {
                    std::cout << ",";
                }
                std::cout << counts[i];
            }
            std::cout << "]}";
        }
        std::cout << "}";
    }
    std::cout << "]\n";
    return 0;
}
