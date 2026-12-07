<div align="center">

<img src=".github/assets/logo.png" width="140" alt="attrkit logo"/>

# attrkit-infer — attr-YOLO

**C++ inference: per-box attribute outputs**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey)
![Language](https://img.shields.io/badge/C%2B%2B-17-00599C)
[![ci](https://github.com/liuyouwu1999/attrkit-infer/actions/workflows/ci.yml/badge.svg)](https://github.com/liuyouwu1999/attrkit-infer/actions/workflows/ci.yml)

[简体中文](README.md) | English

A C++ inference engine: load a detection model and output attributes per detection box
(e.g. `helmet: no/yes`, `type: bus/car/truck`), driven by an INI file — changing the schema
requires no code change and no rebuild.

[Why attributes](#why-attributes-instead-of-splitting-classes) · [Inference flow](#inference-flow) · [Quick start](#quick-start) · [Attribute INI](#attribute-ini) · [Parity](#three-way-parity) · [License](#license)

</div>

## The attrkit toolkit

- [attrkit-train](https://github.com/liuyouwu1999/attrkit-train) (AGPL-3.0): train "detection + attributes" models and export ONNX (export format documented in its `docs/export-format.md`)
- [attrkit-label](https://github.com/liuyouwu1999/attrkit-label) (GPL-3.0): generic attribute annotation tool
- This repo is the inference side; the three repos connect only through three file types: attribute label format, ONNX model, attribute INI

## Supported scope

- Verified: models exported by attrkit-train in the detection + per-instance-attribute format
  (`output0 [1,300,6]` + `attr_topk [1,300,Dc]`, INI-driven attribute schema), cross-platform and
  dual-backend parity at [docs/parity_report.txt](docs/parity_report.txt)
- TensorRT backend: one source, two paths — selected at compile time via `NV_TENSORRT_MAJOR`.
  Building against TRT 10/11 SDKs uses `enqueueV3` (real-machine parity passed on two NVIDIA GPU generations —
  Blackwell and Ampere — across TensorRT 11.5 and 10.16); building against
  TRT 8 SDKs falls back to the legacy `enqueueV2` path automatically
- Not supported (roadmap): arbitrary YOLO ONNX files outside the attrkit export format, dynamic
  input sizes, other detector output formats

## Why attributes instead of splitting classes?

To tell whether a person wears a helmet or whether a car is a truck, the common approaches
are: a detection model plus cascaded classifiers for the state, or encoding the state into
classes, treating `person_no_helmet` as one class. In attrkit, the state does not occupy the
class table: "person" remains one class, and helmet on/off, reflective vest on/off and
dangerous item carried are output as attributes together with each detection box. Five
benefits:

1. With states as classes, the class count grows with attribute combinations; with attributes,
   a new state only needs one more set of attribute labels, and the class table stays
   unchanged.
2. A person on the phone differs little in appearance from one who isn't. As separate classes,
   the detector tends to output two heavily overlapping boxes with different classes on the
   same person, and both boxes can survive. With attributes, the options within one attribute
   are mutually exclusive — decoding picks exactly one value per attribute, so a box never
   carries both "on the phone" and "not on the phone", and the number of boxes is decided by
   the detection head alone.
3. Deployment uses a single model: one forward pass outputs boxes and attributes together,
   without cascaded classifiers. Memory usage and latency are lower, which suits edge devices.
4. Adding an attribute means adding one set of labels and fine-tuning the attribute head; the
   detector backbone is not retrained.
5. Validation reports per-attribute AP. In the cascade approach, the state is judged by a
   classifier whose metrics are separate from the detection metrics, so a failing state means
   checking several models. With states as classes, a single class AP mixes localization error
   with state error, and the state's own accuracy cannot be separated out. Attributes are
   evaluated per group, so a weak attribute value can be found directly and targeted with more
   data.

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
| `attributes[].name` / `value` / `value_name` / `confidence` | attribute name / value index / value name / attribute confidence (in-group softmax probability, 0–1, same semantics as the TensorRT backend) |

Integration is three steps: link the `attrkit` library, include `attrkit/detector.hpp`, construct
`attrkit::Detector` and call `detect()`:

```cpp
attrkit::DetectorOptions opt;
opt.backend = attrkit::Backend::OnnxRuntime;   // TensorRT: use Backend::TensorRT and pass a *.engine
opt.model_path = "best.onnx";
opt.labels_path = "labels.txt";
opt.attr_ini_path = "attr.ini";
attrkit::Detector detector(opt);
auto detections = detector.detect(frame_bgr);  // boxes + classes + per-instance attributes
```

Attribute INI lookup order: `attr_ini_path` is passed per instance and wins when set (the
constructor throws if the path cannot be opened); when left empty the backend falls back to the
`YOLO26_ATTR_INI` environment variable, then `cfg/attr.ini` in the working directory. The library
never modifies the process environment, so multiple instances can each hold their own configuration.
The output layout is documented in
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
   "attributes": [{"name": "type", "value": 0, "value_name": "bus", "confidence": 0.9849}]}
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
cmake --build build             # tensor_asan / onnx_nms / facade_onnx regressions, all runnable via CTest
```

`onnx_nms` locks the two dual-backend semantics: class-grouped NMS and softmax attribute
confidence (0-1). `facade_onnx` runs the `attrkit::Detector` facade on the real model. CI
(GitHub Actions) repeats the same flow on a clean Ubuntu environment on every push.

> This project is an independent implementation, unaffiliated with any employer. It targets the
> Ultralytics YOLO export format; "YOLO" is a trademark of Ultralytics — no affiliation or
> endorsement is implied.

## TensorRT engine component (manual build)

The TRT backend is not compiled into the `attrkit` library by default. Two options once you have
a TensorRT/CUDA environment. The source contains both TRT 8 and TRT 10/11 paths, switched
automatically at compile time via `NV_TENSORRT_MAJOR` (no code changes needed):

```bash
# Option A: CMake switch (recommended - the facade picks up the TRT backend automatically)
cmake -B build -DATTRKIT_WITH_TENSORRT=ON \
      -DTENSORRT_INCLUDE_DIR=<trt include> -DTENSORRT_LIB=<trt lib>

# Option B: compile the single translation unit directly

```bash
g++ -O2 -std=c++17 -Isrc -I<trt include> src/trt_yolo26_attr.cpp <your main> \
    -lopencv_* -lnvinfer -lcudart -o yolo26_engine
```

`tests/run_asan.sh` uses the hand-written stubs in `tests/stubs/` and validates memory/INI logic
without TensorRT installed.

## API summary (ONNX Runtime processor)

> This section and the next document the backend-internal API; for normal integration the
> `attrkit::Detector` facade above is enough. The full internal capabilities of both backends
> (ROI, drawing, batch inference) remain available directly.

```cpp
namespace yolo26_attr {
struct AttrDef { std::string name; std::vector<std::string> values; };
struct AttrItem { std::string name; int value; std::string value_name; float confidence; };
struct Detection { cv::Rect box; float confidence; int class_id; std::string class_name;
                   std::vector<AttrItem> attributes; };

class YOLO26AttrProcessor {
    YOLO26AttrProcessor(model_path, labels_path, use_gpu = false, attr_ini_path = "");
    // INI is held per instance; empty falls back to YOLO26_ATTR_INI / cfg/attr.ini,
    // an explicit path that cannot be opened throws at construction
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
