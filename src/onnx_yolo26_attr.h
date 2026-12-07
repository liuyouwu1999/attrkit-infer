#pragma once

/**
 * @author liuyouwu1999
 * @brief YOLO26 ONNX 推理接口声明
 * @details 提供模型加载、预处理、推理与结果绘制等对外接口。
 *          属性定义由 INI 文件驱动（构造时显式传入路径；留空则按
 *          YOLO26_ATTR_INI 环境变量、工作目录 cfg/attr.ini 兜底），
 *          与 attrkit-train 导出的属性模型配套使用。
 */

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace yolo26_attr {

/** 单个类别的属性定义（INI 驱动）。 */
struct AttrDef {
    std::string name;                 ///< 属性名，如 "helmet"
    std::vector<std::string> values;  ///< 属性值枚举，索引即属性值，如 ["no", "yes"]
};

/** 单个属性的解码结果。 */
struct AttrItem {
    std::string name;         ///< 属性名
    int value = -1;           ///< 属性值索引
    std::string value_name;   ///< 属性值名
    float confidence = 0.0f;  ///< 该属性组的置信度（组内 softmax 概率，0–1，双后端同语义）
};

/** 单个检测结果。 */
struct Detection {
    cv::Rect box;
    float confidence = 0.0f;
    int class_id = -1;
    std::string class_name;
    std::vector<AttrItem> attributes;  ///< 逐实例属性（INI 驱动解码）
};

/**
 * @brief YOLO26 ONNX 推理处理器
 */
class YOLO26AttrProcessor {
public:
    /**
     * @brief 构造函数，加载 ONNX 模型与类别标签文件
     * @param model_path 模型路径（.onnx）
     * @param labels_path 类别标签文件路径
     * @param use_gpu 是否启用 GPU
     * @param attr_ini_path 属性 INI 路径，按实例持有；留空则按
     *        YOLO26_ATTR_INI 环境变量、工作目录 cfg/attr.ini 兜底。
     *        显式路径打不开时构造抛 std::runtime_error
     */
    YOLO26AttrProcessor(const std::string& model_path,
                        const std::string& labels_path,
                        bool use_gpu = false,
                        const std::string& attr_ini_path = "");
    ~YOLO26AttrProcessor();

    /**
     * @brief 执行单帧检测
     * @param frame 输入 BGR 图像
     * @param confThreshold 置信度阈值
     * @param iouThreshold NMS 阈值
     * @return 检测结果列表
     */
    std::vector<Detection> detectFrame(const cv::Mat& frame,
                                       float confThreshold = 0.25f,
                                       float iouThreshold = 0.45f);

    /// 数值稳定的组内 softmax：argmax 不变，置信度取概率（双后端同语义）
    static void softmax_argmax(const float* logits, int n, int& best_idx, float& best_prob);

    /// 按类别分组的 NMS：不同类别高度重叠不互相抑制（与 TensorRT nms_by_class 同语义）
    static void nms(const std::vector<Detection>& detections,
                    float iou_threshold,
                    std::vector<Detection>& out);

    /**
     * @brief 绘制检测结果
     * @param frame 输入/输出图像（会被绘制）
     * @param detections 检测结果
     * @param fontScale 字体缩放
     */
    void drawResults(cv::Mat& frame,
                     const std::vector<Detection>& detections,
                     float fontScale = 0.6f) const;

    /**
     * @brief 查询模型是否加载成功
     */
    bool isLoaded() const { return model_loaded_; }

    /**
     * @brief 设置 NMS 阈值
     */
    void setNMSThreshold(float value) { nms_threshold_ = value; }

    /**
     * @brief 设置置信度阈值
     */
    void setScoreThreshold(float value) { score_threshold_ = value; }

    /**
     * @brief 统计落在 ROI 内的目标数并绘制 ROI 与命中框（通用计数，无业务语义）
     * @param frame 输入/输出图像（会被绘制）
     * @param detections 检测结果
     * @return ROI 内目标总数
     */
    int countInRoiAndDraw(cv::Mat& frame, const std::vector<Detection>& detections);

    /**
     * @brief 设置 ROI 多边形区域
     * @param points ROI 顶点
     */
    void setRoiArea(const std::vector<cv::Point>& points);
    /**
     * @brief 获取当前 ROI 区域
     */
    std::vector<cv::Point> getRoiArea() const { return roi_area_; }
    /**
     * @brief 启用/禁用 ROI
     */
    void enableRoi(bool enable) { use_roi_ = enable; }

private:
    struct PreprocessResult {
        std::vector<float> chw;
        float scale = 1.0f;
        int pad_left = 0;
        int pad_top = 0;
        cv::Size resized_shape;
    };

    PreprocessResult preprocess(const cv::Mat& frame) const;
    std::vector<Detection> postprocess(const cv::Size& original_size,
                                       const PreprocessResult& prep,
                                       const float* output,
                                       const std::vector<int64_t>& output_shape,
                                       const float* attr_output,
                                       const std::vector<int64_t>& attr_shape,
                                       float conf_threshold,
                                       float iou_threshold) const;

    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<Ort::MemoryInfo> memory_info_;

    std::vector<std::string> class_names_;
    std::vector<std::string> input_names_;
    std::vector<std::string> output_names_;

    cv::Size input_size_{1280, 1280};
    bool model_loaded_ = false;
    float nms_threshold_ = 0.5f;
    float score_threshold_ = 0.5f;

    std::vector<cv::Point> roi_area_;
    bool use_roi_ = false;

    /// 类别 id -> 属性定义（INI 驱动；无配置的类别不解码属性）
    std::map<int, std::vector<AttrDef>> attr_defs_;
};

}  // namespace yolo26_attr
