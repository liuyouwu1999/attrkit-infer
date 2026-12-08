#pragma once

/// attrkit 统一推理接口：ONNX Runtime / TensorRT 两套后端共用一个入口。
/// 集成方式：链接 attrkit 库 + 包含本头文件；后端由 DetectorOptions::backend 指定。
/// 属性定义由属性 INI 驱动：DetectorOptions::attr_ini_path 逐实例传入（显式路径
/// 打不开时构造抛错）；留空则由后端按 YOLO26_ATTR_INI 环境变量、工作目录
/// cfg/attr.ini 兜底。本库不修改进程环境，多实例可各持一份配置。格式见 docs/ini-format.md。

#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

namespace attrkit {

/// 推理后端。TensorRT 需以 -DATTRKIT_WITH_TENSORRT=ON 重新构建本库。
enum class Backend {
    OnnxRuntime,
    TensorRT,
};

/// 单个属性的解码结果。
struct AttrItem {
    std::string name;         ///< 属性名
    int value = -1;           ///< 属性值索引
    std::string value_name;   ///< 属性值名
    float confidence = 0.0f;  ///< 该属性组的置信度（组内 softmax 概率，0–1，双后端同语义）
};

/// 单个检测结果。
struct Detection {
    cv::Rect box;
    float confidence = 0.0f;
    int class_id = -1;
    std::string class_name;
    std::vector<AttrItem> attributes;
    /// 分割模型的逐实例掩码（原图尺寸 CV_8UC1，实例内 0/255）；检测模型为空
    cv::Mat mask;
};

struct DetectorOptions {
    Backend backend = Backend::OnnxRuntime;
    std::string model_path;      ///< ONNX：*.onnx；TensorRT：序列化引擎文件 *.engine
    std::string labels_path;     ///< labels.txt，一行一个类名
    std::string attr_ini_path;   ///< 属性 INI，按实例持有；留空则按 YOLO26_ATTR_INI / cfg/attr.ini 兜底
    int input_width = 0;         ///< 仅 TensorRT；0 = 从引擎读取
    int input_height = 0;        ///< 仅 TensorRT；0 = 从引擎读取
    int device_id = 0;           ///< 仅 TensorRT：CUDA 设备号
    float conf_threshold = 0.25f;
    float nms_threshold = 0.45f; ///< 按类别分组的 NMS
};

class Detector {
public:
    /// 模型/引擎加载失败时抛 std::runtime_error（消息含后端与路径）
    explicit Detector(const DetectorOptions& options);
    ~Detector();

    Detector(Detector&&) noexcept;
    Detector& operator=(Detector&&) noexcept;
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;

    /// 单图检测：输入 BGR 图像，返回 框 + 类别 + 逐实例属性
    std::vector<Detection> detect(const cv::Mat& frame_bgr);

    void set_conf_threshold(float value);
    void set_nms_threshold(float value);

    /// 绘制框、类别与属性标注（实现与后端无关，供输出标框图）
    static void draw(cv::Mat& frame, const std::vector<Detection>& detections, float font_scale = 0.6f);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace attrkit
