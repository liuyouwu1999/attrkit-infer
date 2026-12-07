// 冒烟测试：attrkit::Detector（ONNX 后端）在真实模型上完成检测 + 属性解码，
// 属性置信度落在 (0, 1]（softmax 语义，与 TensorRT 后端一致）。
// 另覆盖多实例隔离：同一模型配两份不同 INI，属性定义按实例持有、互不串；
// 显式 INI 路径打不开时构造抛错（本库不依赖进程级环境变量传配置）。
#include "attrkit/detector.hpp"

#include <opencv2/imgcodecs.hpp>

#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

int main() {
    const std::string dir = ATTRKIT_EXAMPLES_DIR;

    attrkit::DetectorOptions opt;
    opt.backend = attrkit::Backend::OnnxRuntime;
    opt.model_path = dir + "/best.onnx";
    opt.labels_path = dir + "/labels.txt";
    opt.attr_ini_path = dir + "/demo.ini";

    attrkit::Detector detector(opt);

    cv::Mat frame = cv::imread(dir + "/sample.jpg");
    assert(!frame.empty());

    auto detections = detector.detect(frame);
    assert(detections.size() == 5);

    bool has_bus = false;
    for (const auto& d : detections) {
        if (!d.attributes.empty() && d.attributes[0].value_name == "bus") {
            has_bus = true;
        }
        for (const auto& a : d.attributes) {
            assert(a.confidence > 0.0f && a.confidence <= 1.0f);
        }
    }
    assert(has_bus);

    // 多实例隔离：同一模型配两份不同 INI，属性定义按实例持有，互不影响。
    // demo_alt.ini 把 type 的值改成首字母大写，以此区分两份配置。
    attrkit::DetectorOptions alt_opt = opt;
    alt_opt.attr_ini_path = dir + "/demo_alt.ini";
    attrkit::Detector detector_alt(alt_opt);

    auto dets_alt = detector_alt.detect(frame);
    assert(dets_alt.size() == 5);

    bool alt_pascal = false;   // 值名来自 demo_alt.ini（Bus/Car/Truck）
    bool base_pascal = false;  // 原 detector 的值名仍来自 demo.ini（bus/car/truck）
    for (const auto& d : dets_alt) {
        for (const auto& a : d.attributes) {
            assert(a.confidence > 0.0f && a.confidence <= 1.0f);
            if (a.value_name == "Bus" || a.value_name == "Car" || a.value_name == "Truck") {
                alt_pascal = true;
            }
        }
    }
    for (const auto& d : detector.detect(frame)) {
        for (const auto& a : d.attributes) {
            if (a.value_name == "Bus" || a.value_name == "Car" || a.value_name == "Truck") {
                base_pascal = true;
            }
        }
    }
    assert(alt_pascal);
    assert(!base_pascal);

    // 显式路径打不开：构造时抛错，而不是静默产出无属性结果
    {
        attrkit::DetectorOptions bad = opt;
        bad.attr_ini_path = dir + "/no_such_file.ini";
        bool threw = false;
        try {
            attrkit::Detector bad_detector(bad);
            (void)bad_detector;
        } catch (const std::exception&) {
            threw = true;
        }
        assert(threw);
    }

    // 阈值 setter 生效：提高阈值后检出数不增
    detector.set_conf_threshold(0.95f);
    auto strict = detector.detect(frame);
    assert(strict.size() <= detections.size());

    printf("facade onnx smoke (5 boxes, softmax confidences in (0,1], multi-instance ini isolation): PASS\n");
    return 0;
}
