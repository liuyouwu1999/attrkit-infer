// 门面分割冒烟：未训练 seg attr ONNX（随机权重固定件）走 attrkit::Detector，
// 断言：seg 路由、四路输出解码、掩码结构（原图尺寸/二值/框内限定）、属性组解码。
// 随机权重下框与掩码无语义，只验证结构正确性（训练模型的数值正确性由 parity 锁）。
#include <attrkit/detector.hpp>

#include <opencv2/imgcodecs.hpp>

#include <cassert>
#include <cstdio>
#include <string>

using namespace attrkit;

#ifndef ATTRKIT_EXAMPLES_DIR
#error "ATTRKIT_EXAMPLES_DIR not defined"
#endif

static const std::string kExamplesDir = ATTRKIT_EXAMPLES_DIR;

int main() {
    DetectorOptions opts;
    opts.backend = Backend::OnnxRuntime;
    opts.model_path = kExamplesDir + "/attrseg-random.onnx";
    opts.labels_path = kExamplesDir + "/seg_labels.txt";
    opts.attr_ini_path = kExamplesDir + "/seg_demo.ini";
    opts.conf_threshold = 0.0f;  // 随机权重分数低，取全部行验证解码路径
    opts.nms_threshold = 0.45f;

    Detector det(opts);

    // 合成图：640x480 BGR
    cv::Mat frame = cv::Mat::zeros(480, 640, CV_8UC3);
    cv::randu(frame, cv::Scalar(0, 0, 0), cv::Scalar(255, 255, 255));
    const auto dets = det.detect(frame);
    assert(!dets.empty());

    int with_mask = 0;
    int with_attrs = 0;
    for (const auto& d : dets) {
        // 框在图内
        assert(0 <= d.box.x && 0 <= d.box.y);
        assert(d.box.x + d.box.width <= frame.cols);
        assert(d.box.y + d.box.height <= frame.rows);
        // 掩码：原图尺寸、8UC1、只有 0/255、非零像素限定在实例框内
        assert(!d.mask.empty());
        assert(d.mask.size() == frame.size());
        assert(d.mask.type() == CV_8UC1);
        double mn, mx;
        cv::minMaxLoc(d.mask, &mn, &mx);
        assert(mn == 0.0 && mx == 255.0);
        // 非零像素 ⊆ 框（逐像素抽验角点 + 统计）
        cv::Mat nz;
        cv::compare(d.mask, 0, nz, cv::CMP_NE);
        assert(cv::countNonZero(nz(cv::Rect(d.box))) == cv::countNonZero(nz));
        ++with_mask;
        if (!d.attributes.empty()) {
            assert(d.attributes.size() == 1);  // vehicle: 1 组 type
            assert(d.attributes[0].name == "type");
            assert(d.attributes[0].value >= 0 && d.attributes[0].value < 3);
            assert(d.attributes[0].confidence >= 0.0f && d.attributes[0].confidence <= 1.0f);
            ++with_attrs;
        }
    }
    assert(with_mask == static_cast<int>(dets.size()));
    std::printf("seg facade ok: %zu dets, %d masks, %d attr groups decoded\n",
                dets.size(), with_mask, with_attrs);

    // 检测模型路由回归：examples/best.onnx 走检测引擎，mask 为空
    DetectorOptions dopts = opts;
    dopts.model_path = kExamplesDir + "/best.onnx";
    dopts.labels_path = kExamplesDir + "/labels.txt";
    dopts.attr_ini_path = kExamplesDir + "/demo.ini";
    dopts.conf_threshold = 0.25f;
    Detector ddet(dopts);
    const auto ddets = ddet.detect(cv::imread(kExamplesDir + "/sample.jpg"));
    for (const auto& d : ddets) {
        assert(d.mask.empty());
    }
    std::printf("detect routing ok: %zu dets, masks empty\n", ddets.size());
    return 0;
}
