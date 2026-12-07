<div align="center">

<img src=".github/assets/logo.png" width="140" alt="attrkit logo"/>

# attrkit-infer — attr-YOLO

**C++ 推理端：每个检测框输出属性**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey)
![Language](https://img.shields.io/badge/C%2B%2B-17-00599C)
[![ci](https://github.com/liuyouwu1999/attrkit-infer/actions/workflows/ci.yml/badge.svg)](https://github.com/liuyouwu1999/attrkit-infer/actions/workflows/ci.yml)

简体中文 | [English](README.en.md)

一个 C++ 推理引擎：加载检测模型，每个检测框除类别外还输出属性（如 `helmet: no/yes`、`type: bus/car/truck`）。
属性定义由 INI 文件驱动，换属性体系不改代码、不重新编译。

[为什么要用属性](#为什么要用属性) · [推理流程](#推理流程) · [快速开始](#快速开始) · [属性 INI](#属性-ini) · [三方对拍](#三方对拍) · [License](#license)

</div>

## 与 attrkit 工具链

- [attrkit-train](https://github.com/liuyouwu1999/attrkit-train)（AGPL-3.0）：训练「检测+属性」模型并导出 ONNX（导出详情见其 `docs/export-format.md`）
- [attrkit-label](https://github.com/liuyouwu1999/attrkit-label)（GPL-3.0）：通用属性标注工具
- 本仓为推理端；三仓对接面只有属性标签格式、ONNX 模型、属性 INI 三种文件

## 支持范围

- 已验证支持：attrkit-train 导出的「检测+逐实例属性」模型（`output0 [1,300,6]` + `attr_topk [1,300,Dc]`，
  属性定义 INI 驱动），跨平台与双后端对拍见 [docs/parity_report.txt](docs/parity_report.txt)
- TensorRT 后端：单源码双路径，编译期按 `NV_TENSORRT_MAJOR` 自动适配——对 TRT 10/11 SDK 编译走
  `enqueueV3`（Blackwell 与 Ampere 两代架构 × TensorRT 11.5 / 10.16 两个版本真机对拍通过），
  对 TRT 8 SDK 编译自动回落 `enqueueV2` 传统路径
- 不在支持范围（roadmap）：非 attrkit 导出格式的 YOLO ONNX、动态输入尺寸、其他检测器格式

## 为什么要用属性

要判断「这个人有没有戴头盔」「这辆车是不是货车」，常见做法有两种：训一个检测模型，再串几个分类模型判状态；或者把状态直接编进类别，比如把 person_no_helmet 当作一个类别。在 attrkit 里，状态不占用类别：「人」是一个类别，戴没戴头盔、穿没穿反光衣、有没有拿危险物品，这些状态作为属性随检测框一起输出。好处有五条：

1. 状态编进类别时，类别数会随属性组合增加，标注规范也要跟着扩展；做成属性，新增状态时补一份属性标注，类别表不变。
2. 打电话和不打电话的人，画面上差别不大。拆成两个类别，模型容易在同一个人身上输出两个位置几乎重合、类别不同的框，两个结果还可能同时保留。做成属性后，同一个属性下的各选项互斥，解码时每个属性只取一个值，一个框上不会同时出现「打电话」和「没打电话」，框的数量也只由检测头决定。
3. 部署时只用一个模型，一次前向同时输出框和属性，不用串分类网络。内存占用和推理延迟都更低，适合边缘设备。
4. 新增属性时，补标注、微调属性头，检测主干不用重新训练。
5. 验证阶段输出逐属性 AP。级联方案里，状态由分类网络判定，指标是分类指标，与检测指标分开计算，某个状态出了问题要在多个模型之间排查；状态编进类别时，单个类别的 AP 混合了框准不准和状态判没判对两种误差，状态本身的效果拆不出来。属性方案按属性组算 AP，哪个属性值效果差，就针对哪个属性补数据。

## 推理流程

```mermaid
flowchart LR
    J["输入图像"] --> P["letterbox 至模型输入尺寸"]
    P --> F["ONNX Runtime 单次前向"]
    F --> O0["output0 [1,300,6]<br/>检测行"]
    F --> A0["attr_topk [1,300,Dc]"]
    O0 --> M["框映射回原图坐标"]
    A0 --> I["按类目查 INI，分组 argmax"]
    M --> R["JSON 结果"]
    I --> R
```

- 预处理：letterbox 缩放到模型输入尺寸（输入尺寸优先读模型元数据，异常时从 ORT 报错
  消息解析并重试），归一化后按 NCHW 输入
- 检测解码：`output0` 每行就是 end2end 检测结果，无需 NMS，坐标按 letterbox 逆映射回原图
- 属性解码：`attr_topk` 每行按 INI 的属性组顺序切分，组内 argmax 得到值索引和置信度；
  类目在 INI 里没有属性配置就不产出属性
- 输出：单图一个 JSON 数组（由 onnx_demo 打印），`box` 为原图像素坐标 `[x, y, w, h]`（cv::Rect 语义）

| 字段 | 含义 |
|---|---|
| `box` | `[x, y, w, h]`，原图像素坐标 |
| `confidence` | 检测置信度 |
| `class_id` / `class_name` | 类目索引 / 名称（`labels.txt` 行序） |
| `attributes[].name` / `value` / `value_name` / `confidence` | 属性名 / 值索引 / 值名 / 属性置信度（组内 softmax 概率，0–1，与 TensorRT 后端同语义） |

集成只需三步：链接 `attrkit` 库，包含 `attrkit/detector.hpp`，构造 `attrkit::Detector` 后调 `detect()`：

```cpp
attrkit::DetectorOptions opt;
opt.backend = attrkit::Backend::OnnxRuntime;   // TensorRT：改 Backend::TensorRT，模型传 *.engine
opt.model_path = "best.onnx";
opt.labels_path = "labels.txt";
opt.attr_ini_path = "attr.ini";
attrkit::Detector detector(opt);
auto detections = detector.detect(frame_bgr);  // 框 + 类别 + 逐实例属性
```

属性 INI 的读取约定：`attr_ini_path` 按实例传入、优先生效（路径打不开时构造抛错），留空则由后端回退
`YOLO26_ATTR_INI` 环境变量、工作目录 `cfg/attr.ini`。本库不修改进程环境，多实例可各持一份不同的属性配置。
模型输出布局参考
[attrkit-train 的 docs/export-format.md](https://github.com/liuyouwu1999/attrkit-train/blob/main/docs/export-format.md)。

![architecture](docs/architecture.png)

*项目全景：标注（attrkit-label）→ 训练（attrkit-train，双分支检测头 + 属性输出）→ 本仓推理。*

![head](docs/head_architecture_zh.svg)

*检测头放大图（attrkit-train 的 `DetectWithAttributes`）：本仓解码的就是 one2one 分支的端到端输出——`output0` 与 `attr_topk`，无 NMS。*

## 两个组件

| 组件 | 路径 | 运行时依赖 | 说明 |
|---|---|---|---|
| ONNX Runtime 处理器 | `src/onnx_yolo26_attr.{h,cpp}` | ONNX Runtime + OpenCV | 加载 `.onnx`、检测、通用 ROI 计数，`onnx_demo` 单图 demo |
| TensorRT 引擎 | `src/trt_yolo26_attr.{h,cpp}` | TensorRT/CUDA + OpenCV | `.engine` 加载、可插拔预处理、属性解码（不经 CMake 默认构建，手工编译见下） |

两个组件共用同一份属性 INI 格式（[docs/ini-format.md](docs/ini-format.md)）。

## 快速开始

```bash
# 依赖（macOS）：brew install opencv onnxruntime cmake
# 依赖（Linux/Ubuntu）：apt install libopencv-dev；onnxruntime 用官方 release tgz 或源码安装
cmake -B build -DONNXRUNTIME_ROOT="$(brew --prefix onnxruntime)"   # Linux 自定义安装时指向你的前缀
cmake --build build

# 单图推理（--ini 可选；缺省读 YOLO26_ATTR_INI 环境变量或 ./cfg/attr.ini）
./build/onnx_demo examples/best.onnx examples/labels.txt examples/sample.jpg \
    --ini examples/demo.ini --out annotated.jpg
# best.onnx/sample.jpg 亦可从 attrkit-train 的 Release assets（demo 资产）获取
```

输出（onnx_demo 打印的 JSON；库 API 返回 `std::vector<Detection>` 结构体）：

```text
[
  {"box": [97, 54, 401, 305], "confidence": 0.96, "class_id": 0, "class_name": "vehicle",
   "attributes": [{"name": "type", "value": 0, "value_name": "bus", "confidence": 0.9849}]}
]
```

`--out` 保存的标框图（demo ONNX 真实输出；one2one 分支、无 NMS）：

![demo](docs/demo_output.jpg)

## 属性 INI

属性体系由 INI 定义（完整格式见 [docs/ini-format.md](docs/ini-format.md)）：

```ini
[class_0]
attr0_name=type
attr0_values=bus,car,truck
```

模型属性输出张量的每行按属性组顺序、组内按值顺序拼接；引擎按类别查表、分段 argmax。
某类没有属性配置就如实不产出属性。

## 测试

```bash
bash tests/run_asan.sh          # TensorRT 内存/INI 解析回归（ASan，含手写最小桩，非 NVIDIA 头文件）
cmake --build build             # tensor_asan / onnx_nms / facade_onnx 三个回归均可经 CTest 运行
```

`onnx_nms` 锁住「NMS 按类别分组」与「属性置信度 softmax（0–1）」两处双后端同语义行为；
`facade_onnx` 在真实模型上走 `attrkit::Detector` 全链。CI（GitHub Actions）在每次 push 时
于干净 Ubuntu 环境重复同一流程。

> 本项目为独立实现（independent implementation），与任何雇主无关；面向 Ultralytics YOLO 系
> 导出格式，"YOLO" 为 Ultralytics 的商标，本项目与其无隶属或背书关系。

## TensorRT 引擎组件手工构建

TRT 组件默认不编入 `attrkit` 库；自备 TensorRT/CUDA 环境后两种方式二选一。源码含 TRT 8 与
TRT 10/11 双路径（编译期按 `NV_TENSORRT_MAJOR` 自动切换，无需改代码）：

```bash
# 方式 A：CMake 开关（推荐，库化接口自动带上 TRT 后端）
cmake -B build -DATTRKIT_WITH_TENSORRT=ON \
      -DTENSORRT_INCLUDE_DIR=<trt include> -DTENSORRT_LIB=<trt lib>

# 方式 B：直接编译单翻译单元

```bash
g++ -O2 -std=c++17 -Isrc -I<trt include> src/trt_yolo26_attr.cpp <你的 main> \
    -lopencv_* -lnvinfer -lcudart -o yolo26_engine
```

`tests/run_asan.sh` 使用 `tests/stubs/` 手写桩，可在无 TRT 环境验证内存/INI 解析逻辑。

## API 摘要（ONNX Runtime 处理器）

> 本节与 TensorRT 一节是后端内部 API；常规集成用上面的 `attrkit::Detector` 门面即可，两套后端的
> 内部能力（ROI、画框、批量推理等）仍然全量可用。

```cpp
namespace yolo26_attr {
struct AttrDef { std::string name; std::vector<std::string> values; };  // INI 驱动的属性定义
struct AttrItem { std::string name; int value; std::string value_name; float confidence; };
struct Detection { cv::Rect box; float confidence; int class_id; std::string class_name;
                   std::vector<AttrItem> attributes; };

class YOLO26AttrProcessor {
    YOLO26AttrProcessor(model_path, labels_path, use_gpu = false, attr_ini_path = "");
    // 构造即加载；INI 按实例持有，留空回退 YOLO26_ATTR_INI / cfg/attr.ini，显式路径打不开抛错
    std::vector<Detection> detectFrame(const cv::Mat&, float conf = 0.25f, float iou = 0.45f);
    void drawResults(cv::Mat&, const std::vector<Detection>&, float fontScale = 0.6f) const;
    int  countInRoiAndDraw(cv::Mat&, const std::vector<Detection>&);  // 通用 ROI 计数
    bool isLoaded() const;
    void setNMSThreshold(float); void setScoreThreshold(float);
    void setRoiArea(...); std::vector<cv::Point> getRoiArea() const; void enableRoi(bool);
};
}
```

## 模型输出布局

`output0 [1,300,6]`（end2end 检测行 x1,y1,x2,y2,conf,cls）+ `attr_topk [1,300,Dc]`
（逐检测行、按属性组顺序/组内值序拼接的 logits，Dc = 属性值总数）。
完整语义（含 reg_max、letterbox 预处理、one2one 头的输出布局）参考 attrkit-train 的
`docs/export-format.md`。

## 三方对拍

```bash
# leg1（patched ultralytics venv）：.pt 模型按引擎预处理 + one2one 头前向，产出参考
python tools/parity_check.py make-ref --weights best.pt --img sample.jpg \
    --values type=bus,car,truck --out py_ref.json
# leg2+leg3：.pt 参考 ↔ Python 解码 ↔ C++ 引擎
python tools/parity_check.py check --onnx best.onnx --img sample.jpg \
    --ref py_ref.json --values type=bus,car,truck \
    --engine-cmd "./build/onnx_demo best.onnx labels.txt sample.jpg --ini attr.ini"
```

参考不能取 `yolo predict` 的输出：它默认走 one2many + NMS，letterbox 也和引擎不同，而导出
ONNX 走的是 one2one 头。leg2 比的是 .pt 与 ONNX 在同一输入下的结果，conf / 属性置信度
atol 1e-3；换机器时 JPEG 解码与 resize 有像素级差异，脚本按输入指纹改用 0.05 并打印出来。
leg3 比同一 ONNX 的 Python 与 C++ 解码，atol 1e-3。任何一处不一致都判 FAIL。近期运行报告见
[docs/parity_report.txt](docs/parity_report.txt)。

## License

MIT — 见 [LICENSE](LICENSE)。
