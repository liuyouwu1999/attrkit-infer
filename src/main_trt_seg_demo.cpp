// trt_seg_demo：分割属性 TensorRT 引擎 CLI（parity leg3 / 耗时测量用）。
// 用法：trt_seg_demo <model.engine> <labels.txt> <image.jpg> [--ini path] [--conf t] [--repeat N]
// stdout 输出 JSON 数组（与 seg_demo 同 schema，掩码为 COCO 无压缩 RLE 列扫描）。
// 引擎把输入 blob 指纹打到 stderr（parity leg3 据此分级容差）；--repeat N>1 时
// 另在 stderr 打印分段平均耗时（preprocess/h2d/infer/d2h/post）。
#include "trt_yolo26_seg_attr.h"
#include "sha1.hpp"

#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace attrkit;

namespace {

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
                  << " <model.engine> <labels.txt> <image.jpg> [--ini path] [--conf t] [--repeat N]\n";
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

    yolo26_seg_trt::YOLO26SegTrtEngine engine;
    if (!engine.init(model, labels, /*device_id=*/0, ini)) {
        std::cerr << "trt seg engine init failed: " << model << "\n";
        return 2;
    }
    engine.set_thresholds(conf, 0.45f);

    const cv::Mat frame = cv::imread(image);
    if (frame.empty()) {
        std::cerr << "failed to read image: " << image << "\n";
        return 2;
    }

    // 输入 blob 指纹：parity leg3 容差分级依据（与 ONNX 引擎同约定）
    {
        const int iw = 416, ih = 416;
        const float r = std::min(static_cast<float>(ih) / frame.rows,
                                 static_cast<float>(iw) / frame.cols) < 1.0f
                            ? std::min(static_cast<float>(ih) / frame.rows,
                                       static_cast<float>(iw) / frame.cols)
                            : 1.0f;
        cv::Mat resized, padded, rgb;
        cv::resize(frame, resized,
                   cv::Size(static_cast<int>(std::round(frame.cols * r)),
                            static_cast<int>(std::round(frame.rows * r))));
        const int dw = iw - resized.cols, dh = ih - resized.rows;
        cv::copyMakeBorder(resized, padded,
                           static_cast<int>(std::round(dh / 2.0f - 0.1f)),
                           dh - static_cast<int>(std::round(dh / 2.0f - 0.1f)),
                           static_cast<int>(std::round(dw / 2.0f - 0.1f)),
                           dw - static_cast<int>(std::round(dw / 2.0f - 0.1f)),
                           cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
        cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
        rgb.convertTo(rgb, CV_32FC3, 1.0f / 255.0f);
        std::vector<float> blob(static_cast<size_t>(rgb.rows) * rgb.cols * 3);
        std::vector<cv::Mat> channels(3);
        for (int c = 0; c < 3; ++c) {
            channels[c] = cv::Mat(rgb.rows, rgb.cols, CV_32FC1,
                                  blob.data() + static_cast<size_t>(c) * rgb.rows * rgb.cols);
        }
        cv::split(rgb, channels);
        std::cerr << "blob_sha1: " << sha1_hex(blob.data(), blob.size() * sizeof(float)) << std::endl;
    }

    std::vector<yolo26_seg_trt::SegDetection> dets;
    yolo26_seg_trt::ProfileInfo prof;
    if (!engine.infer(frame, dets, &prof)) {
        std::cerr << "trt seg infer failed\n";
        return 2;
    }

    if (repeat > 1) {
        yolo26_seg_trt::ProfileInfo acc;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < repeat; ++i) {
            yolo26_seg_trt::ProfileInfo p;
            if (!engine.infer(frame, dets, &p)) {
                std::cerr << "trt seg infer failed at repeat " << i << "\n";
                return 2;
            }
            acc.preprocess_ms += p.preprocess_ms;
            acc.h2d_ms += p.h2d_ms;
            acc.infer_ms += p.infer_ms;
            acc.d2h_ms += p.d2h_ms;
            acc.post_ms += p.post_ms;
        }
        const double wall = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count() / repeat;
        std::cerr << "profile_avg_ms: wall " << wall
                  << " pre " << acc.preprocess_ms / repeat
                  << " h2d " << acc.h2d_ms / repeat
                  << " infer " << acc.infer_ms / repeat
                  << " d2h " << acc.d2h_ms / repeat
                  << " post " << acc.post_ms / repeat << std::endl;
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
