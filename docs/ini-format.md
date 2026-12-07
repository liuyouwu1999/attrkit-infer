# 属性定义 INI 格式

本引擎从 INI 文件读取属性定义，并将属性输出解码为每个检测框的属性列表。

## 加载方式

按实例传入 INI 路径（`attrkit::Detector` 的 `attr_ini_path`，或后端
`YOLO26AttrProcessor` / `Yolo26DetectEngine::init` 的同名参数），本库不修改进程环境；
路径留空时后端按以下约定兜底：

- 环境变量 `YOLO26_ATTR_INI` 指向 INI 路径，或
- 工作目录下的 `cfg/attr.ini`

显式路径打不开时，构造/初始化直接报错；兜底路径找不到则不加属性、照常出框。
TensorRT 引擎路径与 ONNX Runtime 路径使用同一 INI 格式与加载约定。

## INI 格式

- 每个类别一个 section：`[class_<id>]`（id 与模型的类别索引一致）
- 每个属性使用 `attr<N>_name` 和 `attr<N>_values`
- `attr<N>_values` 为逗号分隔字符串，**索引位置即属性值**
- 模型属性输出张量的每行按属性组顺序、组内按值顺序拼接（分段 argmax 解码）
- 没有属性的类别可以不写或保留空 section

## 完整示例

```ini
; 类别 0：person —— 属性 1：helmet（no / yes）
[class_0]
attr0_name=helmet
attr0_values=no,yes

; 类别 1：vehicle —— 属性 1：type（bus / car / truck）
[class_1]
attr0_name=type
attr0_values=bus,car,truck

; 类别 2（dog）没有属性组：不写 section 或保留空 section，
; 推理端会如实不产出该类别的属性
[class_2]
```

## 解码结果

每个检测结果包含 `attributes` 列表：

```text
{
  box: (x, y, w, h),
  confidence: 0.92,
  class_id: 0,
  attributes: [
    {name: "type", value: 0, value_name: "bus", confidence: 0.9849}
  ]
}
```

要点：

- 属性输出张量的列数必须等于该类别所有属性组的值数之和，否则该框不产出属性（如实留空）；
- 属性值顺序以 `attr<N>_values` 为准，模型训练时的属性值序需要与之一致
  （见 attrkit-train 的 data yaml `attributes` 定义与导出详情）。
