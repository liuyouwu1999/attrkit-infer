<div align="center">

<img src=".github/assets/logo.png" width="140" alt="attrkit logo"/>

# attrkit-infer

**C++ inference: per-box attribute outputs**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey)
![Language](https://img.shields.io/badge/C%2B%2B-17-00599C)

[简体中文](README.md) | English

A C++ inference engine: load a detection model and output attributes per detection box
(e.g. `helmet: no/yes`, `type: bus/car/truck`), driven by an INI file — changing the schema
requires no code change and no rebuild.

[What it solves](#what-problem-it-solves) · [Inference flow](#inference-flow) · [Quick start](#quick-start) · [Attribute INI](#attribute-ini) · [Parity](#three-way-parity) · [License](#license)

</div>

## The attrkit toolkit

- [attrkit-train](https://github.com/liuyouwu1999/attrkit-train) (AGPL-3.0): train "detection + attributes" models and export ONNX (export format documented in its `docs/export-format.md`)
- [attrkit-label](https://github.com/liuyouwu1999/attrkit-label) (GPL-3.0): generic attribute annotation tool
- This repo is the inference side; the three repos connect only through three file types: attribute label format, ONNX model, attribute INI

## What problem it solves

When handling multi-state or fine-grained type recognition, existing approaches follow two
paradigms: a detection network locates targets and cascaded classifiers judge the state; or the
state is encoded directly as detection classes and trained jointly. This engine models states
as attributes attached to the subject: "person" is the subject class, while helmet on/off,
reflective vest on/off, dangerous item carried, etc. are attributes of that subject. Target
class and target state are decoupled, with these advantages:

1. Stable class space: if states become class enums, the class count grows with attribute
   combinations; with attribute modeling, a new state only needs new attribute labels while the
   class table stays unchanged.
2. No duplicate boxes: some states differ only slightly from the subject's features; as separate
   classes the detector tends to output several boxes on one target with different classes but
   heavily overlapping locations. With attribute modeling each subject outputs one box carrying
   one set of attributes — duplicates cannot happen by construction.
3. Efficient deployment: a single model in a single forward pass performs detection and
   attribute recognition together, no cascaded classifiers — lower memory and latency, edge
   friendly.
4. Cheap state extension: a new attribute state means new labels plus fine-tuning the attribute
   head; the detector body is untouched.
5. Observable weak spots: validation reports per-attribute AP, so weak states are easy to
   locate and optimize.

## Inference flow

```mermaid
flowchart LR
    J["image"] --> P["letterbox to model input size"]
    P --> F["ONNX Runtime forward (once)"]
    F --> O0["output0 [1,300,6]<br/>detection rows"]
    F --> A0["attr_topk [1,300,Dc]"]
    O0 --> M["map boxes back to image coords"]
    A0 --> I["INI lookup per class, per-group argmax"]
    M --> R["JSON result"]
    I --> R
```

- Preprocessing: letterbox to the model input size (input size comes from model metadata when
  available, parsed from the ORT error message and retried otherwise), normalized, NCHW input
- Detection decode: each `output0` row is an end2end detection result, no NMS; coordinates are
  mapped back through the inverse letterbox
- Attribute decode: each `attr_topk` row is split by INI attribute-group order; per-group argmax
  gives the value index and confidence; classes without INI config produce no attributes
- Output: one JSON array per image, `box` in image pixel coordinates `[x, y, w, h]` (cv::Rect
  semantics)

| field | meaning |
|---|---|
| `box` | `[x, y, w, h]`, image pixel coordinates |
| `confidence` | detection confidence |
| `class_id` / `class_name` | class index / name (`labels.txt` order) |
| `attributes[].name` / `value` / `value_name` / `confidence` | attribute name / value index / value name / attribute confidence (raw pre-softmax logit, can exceed 1) |

Integration is four steps: construct `YOLO26AttrProcessor(model, labels)` → `detectFrame(frame)`
for structured results → `drawResults` / `countInRoiAndDraw` for visualization and ROI counting
(optional) → consume the JSON. The output layout is documented in
[attrkit-train's docs/export-format.md](https://github.com/liuyouwu1999/attrkit-train/blob/main/docs/export-format.md).

![architecture](docs/architecture_en.png)

*Project at a glance: annotation (attrkit-label) → training (attrkit-train, dual-branch head + attribute outputs) → this repo's inference side.*

![head](docs/head_architecture.svg)

*Zoom-in on the `DetectWithAttributes` head in attrkit-train: this repo decodes exactly that branch's
end-to-end outputs — `output0` and `attr_topk`, no NMS.*

## Two components

| Component | Path | Runtime deps | Notes |
|---|---|---|---|
| ONNX Runtime processor | `src/onnx_yolo26_attr.{h,cpp}` | ONNX Runtime + OpenCV | Loads `.onnx`, detection, generic ROI counting; `onnx_demo` single-image demo |
| TensorRT engine | `src/trt_yolo26_attr.{h,cpp}` | TensorRT/CUDA + OpenCV | `.engine` loading, pluggable preprocessing, attribute decode (not built by CMake by default; manual build below) |

Both components share the same attribute INI format ([docs/ini-format.md](docs/ini-format.md)).

## Quick start

```bash
# deps (macOS): brew install opencv onnxruntime cmake
# deps (Linux/Ubuntu): apt install libopencv-dev; install onnxruntime from the official release tgz or source
cmake -B build -DONNXRUNTIME_ROOT="$(brew --prefix onnxruntime)"   # point to your prefix on Linux
cmake --build build

# single image (--ini optional; falls back to YOLO26_ATTR_INI env or ./cfg/attr.ini)
./build/onnx_demo examples/best.onnx examples/labels.txt examples/sample.jpg \
    --ini examples/demo.ini --out annotated.jpg
# best.onnx/sample.jpg are also available from attrkit-train Release assets (demo bundle)
```

Output (JSON printed by onnx_demo; the library API returns `std::vector<Detection>`):

```text
[
  {"box": [97, 54, 401, 305], "confidence": 0.96, "class_id": 0, "class_name": "vehicle",
   "attributes": [{"name": "type", "value": 0, "value_name": "bus", "confidence": 3.71}]}
]
```

Annotated output saved via `--out` (real run of the demo ONNX + sample image; one2one head, no NMS):

![demo](docs/demo_output.jpg)

## Attribute INI

The attribute schema is defined by an INI file (full format in [docs/ini-format.md](docs/ini-format.md)):

```ini
[class_0]
attr0_name=type
attr0_values=bus,car,truck
```

Rows of the model's attribute output tensor are concatenated in attribute-group order, values in
group order; the engine looks the schema up per class and decodes with per-group argmax. A class
without INI config honestly produces no attributes.

## Tests

```bash
bash tests/run_asan.sh          # TensorRT memory/INI parser regression (ASan; hand-written minimal stubs, not NVIDIA headers)
cmake --build build             # test_tensor_asan is also runnable via CTest
```

> This project is an independent implementation, unaffiliated with any employer. It targets the
> Ultralytics YOLO export format; "YOLO" is a trademark of Ultralytics — no affiliation or
> endorsement is implied.

## TensorRT engine component (manual build)

The TRT component is not built by CMake: with your own TensorRT/CUDA environment, compile the
single translation unit directly:

```bash
g++ -O2 -std=c++17 -Isrc -I<trt include> src/trt_yolo26_attr.cpp <your main> \
    -lopencv_* -lnvinfer -lcudart -o yolo26_engine
```

`tests/run_asan.sh` uses the hand-written stubs in `tests/stubs/` and validates memory/INI logic
without TensorRT installed.

## API summary (ONNX Runtime processor)

```cpp
namespace yolo26_attr {
struct AttrDef { std::string name; std::vector<std::string> values; };
struct AttrItem { std::string name; int value; std::string value_name; float confidence; };
struct Detection { cv::Rect box; float confidence; int class_id; std::string class_name;
                   std::vector<AttrItem> attributes; };

class YOLO26AttrProcessor {
    YOLO26AttrProcessor(model_path, labels_path, use_gpu = false);
    std::vector<Detection> detectFrame(const cv::Mat&, float conf = 0.25f, float iou = 0.45f);
    void drawResults(cv::Mat&, const std::vector<Detection>&, float fontScale = 0.6f) const;
    int  countInRoiAndDraw(cv::Mat&, const std::vector<Detection>&);
    bool isLoaded() const;
    void setNMSThreshold(float); void setScoreThreshold(float);
    void setRoiArea(...); std::vector<cv::Point> getRoiArea() const; void enableRoi(bool);
};
}
```

## Model output layout

`output0 [1,300,6]` (end2end rows x1,y1,x2,y2,conf,cls) + `attr_topk [1,300,Dc]`
(per-detection logits concatenated in attribute-group/value order, Dc = total value count).
Full semantics (reg_max, letterbox preprocessing, one2one head output layout) are documented in
attrkit-train's `docs/export-format.md`.

## Three-way parity

```bash
# leg1 (patched ultralytics venv): the .pt model on the engine's preprocessing with the one2one head
python tools/parity_check.py make-ref --weights best.pt --img sample.jpg \
    --values type=bus,car,truck --out py_ref.json
# leg2+leg3: .pt reference ↔ Python decode ↔ C++ engine
python tools/parity_check.py check --onnx best.onnx --img sample.jpg \
    --ref py_ref.json --values type=bus,car,truck \
    --engine-cmd "./build/onnx_demo best.onnx labels.txt sample.jpg --ini attr.ini"
```

The reference cannot come from `yolo predict`: it defaults to one2many + NMS with a different
letterbox, while the exported ONNX runs the one2one head. leg2 compares .pt and ONNX on the same
input — conf / attribute logits atol 1e-3; on another machine JPEG decoding and resize differ at
the pixel level, so the script switches to 0.05 by input fingerprint and says so. leg3 compares
the Python and C++ decode of the same ONNX at atol 1e-3. Any inconsistency is a FAIL. A recent
run is archived at [docs/parity_report.txt](docs/parity_report.txt).

## License

MIT — see [LICENSE](LICENSE).
