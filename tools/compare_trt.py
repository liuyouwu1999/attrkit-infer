#!/usr/bin/env python3
"""TRT 引擎 JSON 与 py_ref.json（py/ONNX 参考输出）逐框对拍。
容差：box 1px、conf/attr 0.05（TRT GPU fp32 与 ORT CPU fp32 的跨后端精度差）。"""
import json
import sys

ref = json.load(open(sys.argv[1]))["detections"]
got = json.load(open(sys.argv[2]))

# py_ref 的框是 x1y1x2y2（像素），引擎 JSON 是 x,y,w,h —— 统一成 x,y,w,h 再比
for r in ref:
    x1, y1, x2, y2 = r["box"]
    r["box"] = [x1, y1, x2 - x1, y2 - y1]

def close_box(a, b, tol=1):
    return all(abs(x - y) <= tol for x, y in zip(a, b))

fails = []
matched = 0
used = set()
for r in ref:
    hit = None
    for i, g in enumerate(got):
        if i in used:
            continue
        if r["class_id"] == g["class_id"] and close_box(r["box"], g["box"]):
            hit = i
            break
    if hit is None:
        if abs(r["confidence"] - 0.25) <= 0.05:
            continue  # 阈值边界单侧允许
        fails.append("ref box missing on TRT side: %s conf %s" % (r["box"], r["confidence"]))
        continue
    used.add(hit)
    g = got[hit]
    d_conf = abs(r["confidence"] - g["confidence"])
    ra = r.get("attributes") or []
    ga = g.get("attributes") or []
    d_attr = max((abs(x["confidence"] - y["confidence"]) for x, y in zip(ra, ga)), default=0.0)
    if d_conf > 0.05 or d_attr > 0.05:
        fails.append("conf/attr diff too large: conf %.4f attr %.4f @ %s" % (d_conf, d_attr, r["box"]))
    else:
        matched += 1
        print("  matched %s: d_conf=%.4f d_attr=%.4f" % (r["box"], d_conf, d_attr))

for i, g in enumerate(got):
    if i not in used:
        if abs(g["confidence"] - 0.25) <= 0.05:
            continue
        fails.append("TRT-only box: %s conf %s" % (g["box"], g["confidence"]))

print("TRT-vs-ref: matched=%d fails=%d" % (matched, len(fails)))
if fails:
    for f in fails:
        print("   ", f)
    sys.exit(1)
print("TRT PARITY PASS (tolerance conf/attr 0.05, box 1px)")
