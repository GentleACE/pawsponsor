# -*- coding: utf-8 -*-
"""Deployment bundle budget check（预注册预算，防资产膨胀）。

预算为产品判断（非实测拟合）：阶段一（首屏阻塞）gzip <= 1.5MB 是 3G 网络 ~2s 原则；
全部非 M2 资产 gzip <= 6MB 是"按需精化不绑架首屏"；M2 原始 <= 12MB 是手机流量上限。
超预算 -> exit 1。写 tests/budget.json 供 Writeup 引用。
"""
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "mvp"

GROUPS = {
    "stage1_first_paint_blocking": ["ort/ort.wasm.min.js", "demo_data.json",
                                    "m2_ridge_head.json", "m1_triage.onnx"],
    "stage2_text_photo_refine": ["text_vocab.json", "text_proj.f16.bin",
                                 "img_proj.f32.bin", "img_mean.f32.bin"],
    "ort_wasm_runtime": ["ort/ort-wasm-simd-threaded.wasm", "ort/ort-wasm-simd-threaded.mjs"],
    "stage3_m2_on_demand": ["m2_feature_b0_384_fp16.onnx"],
}
# 预注册预算（gzip 口径；stage3 用原始字节口径，ONNX 已压缩过再 gzip 无意义）
BUDGET_GZIP = {"stage1_first_paint_blocking": 1.5 * 1024**2,
               "stage2_text_photo_refine": 3.0 * 1024**2,
               "ort_wasm_runtime": 3.5 * 1024**2}
TOTAL_NON_M2_GZIP = 6.0 * 1024**2
BUDGET_RAW = {"stage3_m2_on_demand": 12.0 * 1024**2}

report = {}
ok = True
total_non_m2 = 0
for g, files in GROUPS.items():
    rows, gz_sum, raw_sum = [], 0, 0
    for f in files:
        p = APP / f
        if not p.exists():
            print(f"MISSING: {f}"); ok = False; continue
        raw = p.stat().st_size
        gz = len(gzip.compress(p.read_bytes()))
        rows.append({"file": f, "bytes": raw, "gzip_bytes": gz})
        gz_sum += gz; raw_sum += raw
    limit_gz = BUDGET_GZIP.get(g)
    limit_raw = BUDGET_RAW.get(g)
    passed = (limit_gz is None or gz_sum <= limit_gz) and (limit_raw is None or raw_sum <= limit_raw)
    ok &= passed
    if g != "stage3_m2_on_demand":
        total_non_m2 += gz_sum
    report[g] = {"files": rows, "gzip_total": gz_sum, "raw_total": raw_sum,
                 "budget": {"gzip": limit_gz, "raw": limit_raw}, "pass": passed}
    print(f"{g:30s} gzip={gz_sum/1024:8.1f}KB raw={raw_sum/1024:8.1f}KB  "
          f"{'PASS' if passed else 'FAIL'}", flush=True)

print(f"{'TOTAL non-M2 (gzip)':30s} gzip={total_non_m2/1024:8.1f}KB  budget<=6MB  "
      f"{'PASS' if total_non_m2 <= TOTAL_NON_M2_GZIP else 'FAIL'}", flush=True)
ok &= total_non_m2 <= TOTAL_NON_M2_GZIP
report["_total_non_m2_gzip"] = total_non_m2
report["_pass"] = ok
(ROOT / "tests" / "budget.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("saved tests/budget.json |", "ALL PASS" if ok else "BUDGET VIOLATED")
sys.exit(0 if ok else 1)
