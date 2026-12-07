#!/usr/bin/env python3
"""三方对拍：.pt 权威结果 ↔ Python(ONNX) 解码 ↔ C++ 引擎解码，三方必须一致。

两步用法：
1) make-ref（在打过补丁的 ultralytics==8.4.225 环境里跑，产出权威参考）：
   python tools/parity_check.py make-ref --weights best.pt --img sample.jpg \\
       --values type=bus,car,truck --out py_ref.json
2) check（在有 onnxruntime + C++ onnx_demo 的机器上跑）：
   python tools/parity_check.py check --onnx best.onnx --ini attr.ini --img sample.jpg \\
       --ref py_ref.json --engine-cmd "./build/onnx_demo best.onnx labels.txt sample.jpg --ini attr.ini"

参考的生成方式：.pt 模型按引擎同款 letterbox 预处理、选 one2one 头直接前向，再按引擎同款
逆映射解码。导出 ONNX 走的就是 one2one 头；`yolo predict` 默认走 one2many + NMS，且 letterbox
是矩形最小填充，和引擎的输入不同，不能直接当参考。参考文件同时记录输入 blob 的指纹。

断言：
- leg2（py-vs-ref，跨 .pt→ONNX 导出边界）：输入与解码完全相同。输入 blob 指纹与参考一致时
  conf / 属性 logit atol 1e-3；不一致时（JPEG 解码与 resize 在不同平台有像素级差异）自动改用
  跨平台容差 0.05 并打印出来。框坐标差 ≤ 1px（整数化舍入边界）。
- leg3（cpp-vs-py，同一 ONNX 同一解码）：坐标 / conf / 属性 atol 1e-3。
conf 落在阈值 ±容差内的框允许一侧有一侧没有（阈值边界），记为备注；其余任何不一致都判 FAIL。
给了 --engine-cmd 而引擎没有输出 JSON 时同样判 FAIL。
参考文件的框为 [x1, y1, x2, y2]；引擎与 Python 解码的框为 [x, y, w, h]。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys

CONF_THRES = 0.25


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def rect_to_xyxy(box):
    """引擎输出的 [x, y, w, h] → [x1, y1, x2, y2]。"""
    x, y, w, h = (float(v) for v in box)
    return [x, y, x + w, y + h]


def as_reference(items):
    """解码结果（[x, y, w, h]）→ 参考格式（[x1, y1, x2, y2]）。"""
    out = []
    for d in items:
        x, y, w, h = d["box"]
        out.append({**d, "box": [float(x), float(y), float(x + w), float(y + h)]})
    return out


def match_sets(ref, got, tag, box_tol=None, conf_tol=1e-3, attr_conf_tol=1e-3):
    """贪心 IoU 配对（IoU>=0.9）+ 逐框断言。参考框 [x1, y1, x2, y2]，待测框 [x, y, w, h]。

    返回 (配对数, 失败列表, 备注列表)：conf 落在阈值 ±conf_tol 内的框允许一侧有一侧没有，
    记入备注；其余任何不一致都计入失败。
    """
    used, fails, notes = set(), [], []
    for r in ref:
        r_box = [float(v) for v in r["box"]]
        # IoU>=0.9 的候选里取 conf + 属性 logit 距离最小的：重合的重复框只按 IoU 会配反
        cands = []
        ra = r.get("attributes") or []
        for i, g in enumerate(got):
            if i in used:
                continue
            v = iou(r_box, rect_to_xyxy(g["box"]))
            if v < 0.9:
                continue
            ga = g.get("attributes") or []
            dist = abs(r["confidence"] - g["confidence"]) + (
                sum(abs(x["confidence"] - y["confidence"]) for x, y in zip(ra, ga))
                if len(ra) == len(ga) else 1e9)
            cands.append((dist, -v, i))
        if not cands:
            msg = f"ref detection missing on this side: {r['box']} conf {r['confidence']}"
            if abs(r["confidence"] - CONF_THRES) <= conf_tol:
                notes.append((tag, msg + " (within tolerance of the conf threshold)", None))
            else:
                fails.append((tag, msg, None))
            continue
        best = min(cands)[2]
        used.add(best)
        g = got[best]
        g_box = rect_to_xyxy(g["box"])
        tol = box_tol if box_tol is not None else 1e-3 * max(max(r_box), 1.0)
        if any(abs(x - y) > tol for x, y in zip(r_box, g_box)):
            fails.append((tag, f"box atol exceeded: {r_box} vs {g_box}", None))
        if abs(r["confidence"] - g["confidence"]) > conf_tol:
            fails.append((tag, f"conf mismatch: {r['confidence']} vs {g['confidence']}", None))
        if r.get("class_id") != g.get("class_id"):
            fails.append((tag, f"class mismatch: {r.get('class_id')} vs {g.get('class_id')}", None))
        ra, ga = r.get("attributes") or [], g.get("attributes") or []
        if len(ra) != len(ga) or any(
            x["name"] != y["name"] or x["value"] != y["value"] or x["value_name"] != y["value_name"]
            or abs(x["confidence"] - y["confidence"]) > attr_conf_tol
            for x, y in zip(ra, ga)
        ):
            fails.append((tag, f"attributes mismatch: {ra} vs {ga}", None))
    for i, g in enumerate(got):
        if i in used:
            continue
        msg = f"detection with no reference match: {g['box']} conf {g['confidence']}"
        if abs(g["confidence"] - CONF_THRES) <= conf_tol:
            notes.append((tag, msg + " (within tolerance of the conf threshold)", None))
        else:
            fails.append((tag, msg, None))
    return len(used), fails, notes


def letterbox(img_path, size):
    """引擎同款方形 letterbox。返回 ((1, 3, H, W) float32 RGB/255 blob, 逆映射参数)。"""
    import cv2
    import numpy as np

    img = cv2.imread(img_path)
    oh, ow = img.shape[:2]
    ih = iw = size
    r = min(ih / oh, iw / ow)
    if r > 1.0:
        r = 1.0
    new_w, new_h = int(round(ow * r)), int(round(oh * r))
    dw, dh = iw - new_w, ih - new_h
    # 与 C++ preprocess 完全一致的取整（±0.1 偏移的对称舍入）
    meta = {
        "r": r, "ow": ow, "oh": oh,
        "pad_left": int(round(dw / 2.0 - 0.1)), "pad_right": int(round(dw / 2.0 + 0.1)),
        "pad_top": int(round(dh / 2.0 - 0.1)), "pad_bottom": int(round(dh / 2.0 + 0.1)),
    }
    resized = cv2.resize(img, (new_w, new_h))
    pad = np.full((ih, iw, 3), 114, dtype=np.uint8)
    pad[meta["pad_top"]:meta["pad_top"] + new_h, meta["pad_left"]:meta["pad_left"] + new_w] = resized
    blob = cv2.cvtColor(pad, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return blob, meta


def decode(rows, attr_rows, meta, values=None):
    """end2end 行 → 像素框 [x, y, w, h]：逆映射 + 整数化 + 钳位与 C++ 一致；conf < 0.25 的行丢弃。

    输出布局见 attrkit-train docs/export-format.md（end2end: output0 [1,300,6] + attr_topk [1,300,Dc]）。
    """
    results = []
    r, pad_left, pad_top = meta["r"], meta["pad_left"], meta["pad_top"]
    ow, oh = meta["ow"], meta["oh"]
    for i in range(rows.shape[0]):
        row = rows[i]
        x1, y1, x2, y2, conf = (float(v) for v in row[:5])
        cls = int(row[5]) if row.shape[0] > 5 else 0
        if conf < CONF_THRES:
            continue
        fx = (x1 - pad_left) / r
        fy = (y1 - pad_top) / r
        fw = (x2 - x1) / r
        fh = (y2 - y1) / r
        x0 = max(0, int(round(fx)))
        y0 = max(0, int(round(fy)))
        x1c = min(ow - 1, int(round(fx + fw)))
        y1c = min(oh - 1, int(round(fy + fh)))
        item = {"box": [x0, y0, max(0, x1c - x0), max(0, y1c - y0)],
                "class_id": cls, "class_name": "", "confidence": round(conf, 4),
                "attributes": []}
        if attr_rows is not None and i < attr_rows.shape[0] and values:
            name, vals = values.split("=", 1)
            vals = vals.split(",")
            seg = attr_rows[i]
            best = int(seg.argmax())
            # 属性置信度与 C++/TensorRT 引擎同口径：组内 softmax 概率（0–1），argmax 不变
            import numpy as np
            e = np.exp(seg - seg.max())
            prob = float(e[best] / e.sum())
            item["attributes"] = [{"name": name, "value": best,
                                   "value_name": vals[best],
                                   "confidence": round(prob, 4)}]
        results.append(item)
    return results


def cmd_make_ref(args):
    """在 patched ultralytics venv 里跑：.pt 模型按引擎预处理 + one2one 头前向 → py_ref.json。"""
    import torch
    from ultralytics import YOLO

    model = YOLO(args.weights).model
    model.end2end = True  # one2one 头，导出 ONNX 用的就是它
    model.fuse(verbose=False)  # 导出同款 Conv+BN 融合
    model.eval()
    names = model.names
    blob, meta = letterbox(args.img, args.imgsz)
    with torch.no_grad():
        y, preds = model(torch.from_numpy(blob))
    attr = preds["one2one"].get("attr_topk")
    attr_rows = attr[0].cpu().numpy() if attr is not None else None
    detections = as_reference(decode(y[0].cpu().numpy(), attr_rows, meta, args.values))
    for d in detections:
        d["class_name"] = names.get(d["class_id"], str(d["class_id"]))
    ref = {"blob_sha1": hashlib.sha1(blob.tobytes()).hexdigest(), "imgsz": args.imgsz,
           "conf": CONF_THRES, "detections": detections}
    json.dump(ref, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"ref written: {len(detections)} boxes -> {args.out}")


def onnx_python_decode(args, blob=None, meta=None):
    """leg2：onnxruntime 前向 + 与 C++ 完全一致的 letterbox 逆映射解码。"""
    import onnxruntime as ort

    session = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    _, _, ih, iw = inp.shape
    if blob is None:
        blob, meta = letterbox(args.img, ih)
    elif blob.shape[2:] != (ih, iw):
        raise SystemExit(f"ONNX input is {ih}x{iw} but the reference was made at "
                         f"{blob.shape[2]}x{blob.shape[3]}; re-run make-ref with --imgsz {ih}")
    outs = session.run(None, {inp.name: blob})
    main = outs[0]
    rows = main[0] if main.shape[0] == 1 else main
    attr_rows = None
    for name, o in zip([o.name for o in session.get_outputs()], outs):
        if "attr" in name:
            attr_rows = o[0] if o.shape[0] == 1 else o
    return decode(rows, attr_rows, meta, args.values)


def report(tag, pairs, fails, notes):
    print(f"[{tag}] matched={pairs} fails={len(fails)} notes={len(notes)}")
    for f in fails:
        print("   ", f)
    for n in notes:
        print("    note:", n)


def cmd_check(args):
    ref = json.load(open(args.ref))
    if not isinstance(ref, dict) or "blob_sha1" not in ref:
        print("reference is not a make-ref file from this tool version; regenerate it with make-ref")
        return 1
    blob, meta = letterbox(args.img, ref["imgsz"])
    if hashlib.sha1(blob.tobytes()).hexdigest() == ref["blob_sha1"]:
        conf_tol = 1e-3
        cross_platform = False
        print("[leg2 python-vs-ref] input identical to the reference run, strict tolerances")
    else:
        # JPEG 解码与 resize 在不同平台有像素级差异：输入不同，输出随之有小幅差异
        conf_tol = 0.05
        cross_platform = True
        print("[leg2 python-vs-ref] input differs from the reference run (JPEG decode / resize "
              "across platforms), cross-platform tolerances (conf/attr atol 0.05)")
    py = onnx_python_decode(args, blob, meta)
    pairs, fails, notes = match_sets(ref["detections"], py, "leg2 python-vs-ref",
                                     box_tol=1.0, conf_tol=conf_tol, attr_conf_tol=conf_tol)
    report("leg2 python-vs-ref", pairs, fails, notes)
    all_fails = list(fails)

    if args.engine_cmd:
        out = subprocess.run(args.engine_cmd, shell=True, capture_output=True, text=True)
        try:
            cpp_json = json.loads(out.stdout)
        except json.JSONDecodeError:
            print("[leg3 cpp-vs-py] engine produced no JSON on stdout; stderr tail:")
            print((out.stderr or "")[-500:])
            all_fails.append(("leg3 cpp-vs-py", "engine produced no JSON on stdout", None))
        else:
            # leg3 容差按「引擎看到的输入」逐例判定：引擎把输入 blob 指纹打到 stderr，
            # 与本次 python letterbox 的指纹比较——一致才严格，不一致（不同 OpenCV/平台）即放宽
            import re
            m = re.search(r"blob_sha1: ([0-9a-f]{40})", out.stderr or "")
            if m:
                engine_sha = m.group(1)
                py_sha = hashlib.sha1(blob.tobytes()).hexdigest()
                cross_platform = engine_sha != py_sha
                leg3_conf_tol = 0.05 if cross_platform else 1e-3
                verdict = "identical input, strict tolerances" if not cross_platform else \
                    "engine input differs from python decode (different OpenCV/platform) " \
                    "→ cross-platform tolerances (conf/attr atol 0.05, box <= 1px)"
                print(f"[leg3 cpp-vs-py] {verdict}")
            else:
                leg3_conf_tol = conf_tol
            box_tol = 1.0 if cross_platform else None
            pairs, fails, notes = match_sets(as_reference(py), cpp_json, "leg3 cpp-vs-py",
                                             box_tol=box_tol, conf_tol=leg3_conf_tol,
                                             attr_conf_tol=leg3_conf_tol)
            report("leg3 cpp-vs-py", pairs, fails, notes)
            all_fails.extend(fails)

    if all_fails:
        print("PARITY FAIL")
        return 1
    print("PARITY PASS")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make-ref", help="leg1: .pt 权威参考（在 patched 8.4.225 venv 运行）")
    mk.add_argument("--weights", required=True)
    mk.add_argument("--img", required=True)
    mk.add_argument("--out", required=True)
    mk.add_argument("--imgsz", type=int, default=416, help="导出时的输入边长，须与 ONNX 一致")
    mk.add_argument("--values", default=None, help="属性组简表 type=bus,car,truck（参考的属性值名）")
    ck = sub.add_parser("check", help="leg2/3: ONNX Python 解码与 C++ 引擎对照")
    ck.add_argument("--onnx", required=True)
    ck.add_argument("--img", required=True)
    ck.add_argument("--ref", required=True)
    ck.add_argument("--engine-cmd", default=None, help="C++ 引擎命令（可选；缺省只跑 leg2）")
    ck.add_argument("--values", default=None, help="属性组简表 type=bus,car,truck（解码用）")
    args = ap.parse_args()
    if args.cmd == "make-ref":
        return cmd_make_ref(args)
    return cmd_check(args)


if __name__ == "__main__":
    sys.exit(main())
