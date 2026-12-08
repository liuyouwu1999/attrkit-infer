#pragma once

/**
 * @author liuyouwu1999
 * @brief YOLO26 分割 + 逐实例属性 ONNX 推理接口（seg spike）
 * @details 与 onnx_yolo26_attr（检测版）平行的分割引擎：模型为
 *          attrkit-train 的 SegmentWithAttributes 导出的四路输出
 *          output0 [1,300,6] / attr_topk [1,300,Dc] / mask_coeff [1,300,nm]
 *          / proto [1,nm,h,w]。检测行、属性解码（组内 softmax、分段 argmax）、
 *          letterbox 口径与检测版完全一致；mask = sigmoid(Σ coeff × proto)
 *          按检测行同一 letterbox 逆映射回原图，逐实例裁剪后返回。
 *          属性定义由 INI 文件驱动，约定与检测版相同（构造时显式传入路径，
 *          留空则按 YOLO26_ATTR_INI 环境变量、工作目录 cfg/attr.ini 兜底）。
 */

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace yolo26_seg_attr {

/** 单个类别的属性定义（INI 驱动，与检测版同格式）。 */
struct AttrDef {
    std::string name;
    std::vector<std::string> values;
};

/** 单个属性的解码结果（与检测版同语义）。 */
struct AttrItem {
    std::string name;
    int value = -1;
    std::string value_name;
    float confidence = 0.0f;
};

/** 单个分割检测结果：框 + 属性 + 二值掩码（原图尺寸，CV_8UC1，实例框内 0/255）。 */
struct SegDetection {
    cv::Rect box;
    float confidence = 0.0f;
    int class_id = -1;
    std::string class_name;
    std::vector<AttrItem> attributes;
    cv::Mat mask;  ///< 原图尺寸 CV_8UC1；框外与低置信区域为 0
};

/**
 * @brief YOLO26 分割 + 属性 ONNX 推理处理器
 */
class YOLO26SegAttrProcessor {
public:
    YOLO26SegAttrProcessor(const std::string& model_path,
                           const std::string& labels_path,
                           bool use_gpu = false,
                           const std::string& attr_ini_path = "");
    ~YOLO26SegAttrProcessor();

    /** 单帧分割：BGR 图像 → 检测行（已过置信度阈值与按类别分组 NMS）+ 掩码 + 属性 */
    std::vector<SegDetection> detectFrame(const cv::Mat& frame,
                                          float conf_threshold = 0.25f,
                                          float iou_threshold = 0.45f);

    /// 数值稳定的组内 softmax（与检测/TensorRT 后端同语义）
    static void softmax_argmax(const float* logits, int n, int& best_idx, float& best_prob);

    /// 按类别分组的 NMS（与检测版同语义）
    static void nms(const std::vector<SegDetection>& detections,
                    float iou_threshold,
                    std::vector<SegDetection>& out);

    /// 掩码叠加可视化：实例框内以 45% 透明度着类别色，叠加框/属性文本
    static void drawResults(cv::Mat& frame,
                            const std::vector<SegDetection>& detections,
                            float font_scale = 0.6f);

    bool isLoaded() const { return model_loaded_; }
    void setNMSThreshold(float value) { nms_threshold_ = value; }
    void setScoreThreshold(float value) { score_threshold_ = value; }

    /// 模型嗅探：ONNX 输出布局是否为分割属性模型（四路 output0/attr_topk/mask_coeff/proto）。
    /// 打不开的模型返回 false（由调用方决定报错方式）。
    static bool looks_like_seg_model(const std::string& model_path);

private:
    struct PreprocessResult {
        std::vector<float> chw;
        float scale = 1.0f;
        int pad_left = 0;
        int pad_top = 0;
        cv::Size input_size;
    };

    PreprocessResult preprocess(const cv::Mat& frame) const;
    /// mask 还原：coeff/proto → proto 网格掩码（框内）→ 双线性上采样 → letterbox 逆映射回原图
    static cv::Mat restore_mask(const float* coeff, int nm,
                                const float* proto, int ph, int pw,
                                float x1, float y1, float x2, float y2,
                                int input_w, int input_h,
                                float scale, int pad_left, int pad_top,
                                const cv::Size& original_size,
                                const cv::Rect& box);

    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Ort::MemoryInfo> memory_info_;

    std::vector<std::string> class_names_;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;

    cv::Size input_size_{416, 416};
    bool model_loaded_ = false;
    float nms_threshold_ = 0.5f;
    float score_threshold_ = 0.5f;

    std::map<int, std::vector<AttrDef>> attr_defs_;
};

}  // namespace yolo26_seg_attr
