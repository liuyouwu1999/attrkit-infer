#pragma once

#include <opencv2/core.hpp>

#include <functional>
#include <string>
#include <vector>

namespace yolo {

/**
 * @author liuyouwu1999
 * @date 2026/1/31
 * @brief YOLO26 检测 TensorRT 推理最小封装。
 * @details 仅依赖 TensorRT/CUDA/OpenCV，支持可插拔预处理与检测后处理。
 */
enum class ErrorCode {
    Ok = 0,
    Ng = 1,
    TryCatch = -101,
    LoadModelFailed = -98
};

struct Detection {
    cv::Rect box;
    float confidence = 0.0f;
    int class_id = -1;
    struct AttrItem {
        std::string name;
        int value = -1;
        std::string value_name;
        float confidence = 0.0f;
    };
    std::vector<AttrItem> attributes;
};

struct ProfileInfo {
    double preprocess_ms = 0.0;
    double h2d_ms = 0.0;
    double infer_ms = 0.0;
    double d2h_ms = 0.0;
    double post_ms = 0.0;
};

/**
 * @brief 预处理回调函数类型。
 * @param src 原始 BGR 图像
 * @param dst_height 模型输入高度
 * @param dst_width 模型输入宽度
 * @param dst 输出预处理图像（建议 CV_32FC3）
 * @param padding_rect letterbox 产生的 padding 区域（用于坐标还原）
 * @param resize_scale 原图到输入图的缩放比例
 * @return 0 表示成功，非 0 表示失败
 */
using DetectorTransform = std::function<int(const cv::Mat& src,
                                            int dst_height,
                                            int dst_width,
                                            cv::Mat& dst,
                                            cv::Rect& padding_rect,
                                            float& resize_scale)>;

/**
 * @brief YOLO26 检测 TensorRT 推理封装。
 * @note 仅依赖 TensorRT/CUDA/OpenCV，不依赖 RT 库。
 */
class Yolo26DetectEngine {
public:
    Yolo26DetectEngine();
    ~Yolo26DetectEngine();

    // 内部持裸 Impl*，禁止拷贝/赋值（避免 double-free）；按需可后续补移动语义
    Yolo26DetectEngine(const Yolo26DetectEngine&) = delete;
    Yolo26DetectEngine& operator=(const Yolo26DetectEngine&) = delete;

    /**
     * @brief 加载 TensorRT 引擎并初始化上下文。
     * @param engine_path TensorRT 引擎文件路径（*.engine）
     * @param input_w 输入宽度，0 表示从引擎读取
     * @param input_h 输入高度，0 表示从引擎读取
     * @param device_id CUDA 设备 ID
     * @param attr_ini_path 属性 INI 路径，按实例持有；留空则按
     *        YOLO26_ATTR_INI 环境变量、工作目录 cfg/attr.ini 兜底。
     *        显式路径打不开时抛 std::runtime_error
     * @return true 成功，false 失败
     */
    bool init(const std::string& engine_path,
              int input_w = 0,
              int input_h = 0,
              int device_id = 0,
              const std::string& attr_ini_path = "");

    /**
     * @brief 设置置信度与 NMS 阈值。
     * @param conf_threshold 置信度阈值
     * @param nms_threshold NMS 阈值（部分模型保持接口兼容）
     */
    void set_thresholds(float conf_threshold, float nms_threshold);

    /**
     * @brief 设置动态输入形状。
     * @param dims 形状向量，支持 {N,C,H,W} 或 {C,H,W}
     * @return true 成功，false 失败
     */
    bool set_input_shape(const std::vector<int>& dims);

    /**
     * @brief 注册自定义预处理函数。
     * @param transform 预处理回调
     * @return 0 表示成功
     */
    int register_image_transform(DetectorTransform transform);

    /**
     * @brief 单图推理（使用内部阈值）。
     * @param image_bgr BGR 输入图像
     * @param detections 输出检测结果
     * @return true 成功，false 失败
     */
    bool infer(const cv::Mat& image_bgr, std::vector<Detection>& detections);
    /**
     * @brief 单图推理（使用临时阈值）。
     * @param image_bgr BGR 输入图像
     * @param detections 输出检测结果
     * @param conf_threshold 置信度阈值
     * @param nms_threshold NMS 阈值
     * @return true 成功，false 失败
     */
    bool infer(const cv::Mat& image_bgr,
               std::vector<Detection>& detections,
               float conf_threshold,
               float nms_threshold);

    /**
     * @brief 批量推理。
     * @param images_bgr BGR 输入图像列表
     * @param detections 输出检测结果（按图像分组）
     * @return true 成功，false 失败
     */
    bool infer_batch(const std::vector<cv::Mat>& images_bgr,
                     std::vector<std::vector<Detection>>& detections);

    /**
     * @brief 获取最近一次推理的耗时统计。
     * @param profile 输出耗时信息
     * @return true 有记录，false 无记录
     */
    bool get_last_profile(ProfileInfo& profile) const;

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace yolo
