#pragma once

/**
 * @author liuyouwu1999
 * @brief YOLO26 分割 + 逐实例属性 TensorRT 推理最小封装（seg spike）。
 * @details 预处理/解码与 onnx_yolo26_seg_attr（ONNX seg 引擎）逐行同口径，
 *          仅运行时换成 TensorRT：TRT 10/11 走 setTensorAddress + enqueueV3；
 *          同一份源码对 TRT 8 SDK 编译时自动走 enqueueV2 传统路径（桩验证）。
 *          四路输出 output0/attr_topk/mask_coeff/proto 按张量名绑定。
 */

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace yolo26_seg_trt {

struct AttrItem {
    std::string name;
    int value = -1;
    std::string value_name;
    float confidence = 0.0f;
};

struct SegDetection {
    cv::Rect box;
    float confidence = 0.0f;
    int class_id = -1;
    std::string class_name;
    std::vector<AttrItem> attributes;
    cv::Mat mask;
};

struct ProfileInfo {
    double preprocess_ms = 0.0;
    double h2d_ms = 0.0;
    double infer_ms = 0.0;
    double d2h_ms = 0.0;
    double post_ms = 0.0;
};

class YOLO26SegTrtEngine {
public:
    YOLO26SegTrtEngine();
    ~YOLO26SegTrtEngine();

    /// 反序列化 engine；labels 为类别名；INI 约定与 ONNX 引擎相同
    /// （显式路径打不开抛 std::runtime_error；留空按 YOLO26_ATTR_INI / cfg/attr.ini 兜底）。
    bool init(const std::string& engine_path,
              const std::string& labels_path,
              int device_id,
              const std::string& attr_ini_path);
    void set_thresholds(float conf, float nms) { conf_threshold_ = conf; nms_threshold_ = nms; }

    /// 单帧分割推理；profile 输出分段耗时（可为 nullptr）
    bool infer(const cv::Mat& frame_bgr, std::vector<SegDetection>& detections,
               ProfileInfo* profile = nullptr);

    /// 反序列化并检查是否为分割属性引擎（输出含 proto 张量）
    static bool looks_like_seg_engine(const std::string& engine_path, int device_id = 0);

    /// 数值稳定的组内 softmax（与 ONNX/TensorRT 检测引擎同语义）
    static void softmax_argmax(const float* logits, int n, int& best_idx, float& best_prob);

    /// 按类别分组的 NMS（与 ONNX seg 引擎同语义）
    static void nms(const std::vector<SegDetection>& detections,
                    float iou_threshold, std::vector<SegDetection>& out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    float conf_threshold_ = 0.25f;
    float nms_threshold_ = 0.45f;
};

}  // namespace yolo26_seg_trt
