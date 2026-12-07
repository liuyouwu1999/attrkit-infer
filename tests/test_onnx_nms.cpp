// 回归测试：NMS 按类别分组 + 属性置信度 softmax 语义（0–1，双后端一致）。
// 背景：早期 ONNX 路径的 NMS 不分品类、属性 confidence 是原始 logit（可 >1），
// 与 TensorRT 后端语义不一致；本测试锁住修复后的行为。
#include "onnx_yolo26_attr.h"
#include "sha1.hpp"

#include <cassert>
#include <cstdio>
#include <vector>

using namespace yolo26_attr;

int main() {
    // 1) 同类别高重叠（IoU ≈ 0.82 > 0.5）→ 低分框被抑制
    {
        std::vector<Detection> dets(2);
        dets[0].box = cv::Rect(0, 0, 100, 100);
        dets[0].confidence = 0.9f;
        dets[0].class_id = 0;
        dets[1].box = cv::Rect(5, 5, 100, 100);
        dets[1].confidence = 0.8f;
        dets[1].class_id = 0;
        std::vector<Detection> out;
        YOLO26AttrProcessor::nms(dets, 0.5f, out);
        assert(out.size() == 1);
        assert(out[0].confidence == 0.9f);
        printf("nms same-class suppression: PASS\n");
    }

    // 2) 跨类别高重叠（同框不同类别）→ 两个都保留（不同类别不互相抑制）
    {
        std::vector<Detection> dets(2);
        dets[0].box = cv::Rect(0, 0, 100, 100);
        dets[0].confidence = 0.9f;
        dets[0].class_id = 0;
        dets[1].box = cv::Rect(5, 5, 100, 100);
        dets[1].confidence = 0.8f;
        dets[1].class_id = 1;
        std::vector<Detection> out;
        YOLO26AttrProcessor::nms(dets, 0.5f, out);
        assert(out.size() == 2);
        printf("nms cross-class no suppression: PASS\n");
    }

    // 3) 属性置信度 = 组内 softmax 概率：argmax 与原始 logit 一致，数值落在 (0, 1]
    {
        float logits[3] = {0.2f, 3.7f, 1.1f};
        int best = -1;
        float prob = 0.0f;
        YOLO26AttrProcessor::softmax_argmax(logits, 3, best, prob);
        assert(best == 1);  // argmax(logit) == argmax(softmax)
        assert(prob > 0.0f && prob <= 1.0f);
        // 原始 logit 3.7 对应的组内概率显著小于 1 的极端多值场景
        float tight[2] = {3.7f, 3.7f};
        YOLO26AttrProcessor::softmax_argmax(tight, 2, best, prob);
        assert(best == 0);
        assert(prob > 0.49f && prob < 0.51f);  // 平票 → 0.5
        printf("attr confidence softmax semantics (0-1): PASS\n");
    }

    // 4) blob 指纹用 SHA-1：FIPS 180-1 标准测试向量
    assert(sha1_hex("abc", 3) == "a9993e364706816aba3e25717850c26c9cd0d89d");
    printf("sha1 known answer: PASS\n");

    printf("ONNX_NMS_TEST_ALL_PASS\n");
    return 0;
}
