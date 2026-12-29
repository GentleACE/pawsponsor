# -*- coding: utf-8 -*-
"""技术 spike：LightGBM → ONNX → 浏览器端推理可行性验证。

步骤:
  1. exp006 胜者特征集（20 特征）全量训练 LGBM multiclass
  2. onnxmltools 转 ONNX（zipmap=False → 概率为 [N,5] 张量）
  3. Python onnxruntime 与 LGBM 原生 predict_proba 对齐校验（max|Δp|)
  4. 生成 app/spike/index.html：base64 内嵌模型 + 5 个样本行，
     CDN 加载 onnxruntime-web，浏览器内推理并按 E[speed] 排序展示
"""
import base64
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from features import load_train  # noqa: E402

CACHE = ROOT / "experiments" / "exp006_feature_ablation" / "features_cache_best.csv"
OUT = ROOT / "app" / "spike"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42


def main():
    df = load_train()
    X = pd.read_csv(CACHE, index_col=0)
    y = df["AdoptionSpeed"].values
    feats = list(X.columns)
    print(f"features({len(feats)}): {feats}")

    # spike 用轻量配置验证浏览器端可行性（600 树版 13.9MB 过重）；
    # 体积/精度权衡在 W5 用 P@100 一起测
    model = lgb.LGBMClassifier(objective="multiclass", num_class=5, n_estimators=200,
                               learning_rate=0.05, num_leaves=31, feature_fraction=0.9,
                               bagging_fraction=0.9, bagging_freq=1, min_child_samples=30,
                               reg_alpha=0.1, reg_lambda=0.1, random_state=SEED, verbose=-1)
    t0 = time.time()
    model.fit(X, y)
    print(f"trained in {time.time()-t0:.1f}s")

    # ---- 转 ONNX ----
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType
    booster = model.booster_
    onnx_model = convert_lightgbm(
        booster,
        initial_types=[("float_input", FloatTensorType([None, len(feats)]))],
        zipmap=False,
        target_opset=15,
    )
    onnx_path = OUT / "triage_lgbm.onnx"
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())
    print(f"onnx saved: {onnx_path.stat().st_size/1024:.0f} KB")

    # ---- Python 端校验 ----
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    print("onnx outputs:", out_names)
    sample = X.iloc[:5].values.astype(np.float32)
    logits = sess.run(None, {"float_input": sample})
    probs_map = dict(zip(out_names, logits))
    # 找概率输出（shape [5,5] 的那个）
    probs = None
    for name, arr in probs_map.items():
        if getattr(arr, "shape", None) and arr.shape[-1] == 5 and arr.ndim == 2 and arr.dtype in (np.float32, np.float64):
            probs = arr
    if probs is None:
        probs = probs_map[out_names[-1]]
    ref = model.predict_proba(X.iloc[:5])
    diff = float(np.abs(probs - ref).max())
    print(f"python ort vs lgbm proba max|diff| = {diff:.2e}")
    assert diff < 1e-4, "ONNX 与 LightGBM 概率未对齐"

    # ---- 演示样本（5 行，含真值）----
    rows = []
    for i, (idx, r) in enumerate(X.iloc[:5].iterrows()):
        rows.append({"name": f"样本{i+1} (PetID {df['PetID'].iloc[i]})",
                     "true_speed": int(y[i]),
                     "values": [float(v) for v in r.values]})
    b64 = base64.b64encode(onnx_path.read_bytes()).decode("ascii")

    html = HTML_TEMPLATE.replace("__MODEL_B64__", b64).replace("__ROWS__", json.dumps(rows)) \
        .replace("__FEATS__", json.dumps(feats))
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(f"demo page: {OUT/'index.html'} ({(OUT/'index.html').stat().st_size/1024:.0f} KB)")
    print("SPIKE_EXPORT_OK")


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>triage ONNX 浏览器端推理 spike</title>
<style>
  body { font-family: -apple-system, 'Segoe UI', 'Microsoft YaHei', sans-serif; max-width: 680px; margin: 24px auto; padding: 0 16px; color: #1a1a1a; }
  h1 { font-size: 18px; } .muted { color: #6b7280; font-size: 13px; }
  .card { border: 1px solid #e5e7eb; border-radius: 10px; padding: 12px 14px; margin: 10px 0; background: #fafafa; }
  .row { display: flex; justify-content: space-between; align-items: center; padding: 6px 4px; border-bottom: 1px solid #f0f0f0; }
  .row:last-child { border-bottom: none; }
  .tag { font-size: 12px; padding: 2px 8px; border-radius: 999px; background: #eef2ff; color: #3730a3; }
  .bar { height: 8px; border-radius: 4px; background: #4C78A8; }
  #status { font-weight: 600; }
  table { border-collapse: collapse; font-size: 12px; margin-top: 8px; }
  td, th { border: 1px solid #e5e7eb; padding: 3px 8px; text-align: right; }
</style>
</head>
<body>
<h1>triage 浏览器端推理 spike</h1>
<p class="muted">LightGBM(20特征) → ONNX(<span id="msize"></span>) → onnxruntime-web(wasm)。无服务端推理：模型内嵌本页，全程本地计算。</p>
<p>状态：<span id="status">加载 runtime…</span></p>
<div class="card"><b>按紧迫度排序（E[speed] 高 = 等待更久 = 优先展示）</b><div id="list"></div></div>
<div class="card" id="detail"></div>
<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js"></script>
<script>
const MODEL_B64 = "__MODEL_B64__";
const ROWS = __ROWS__;
const FEATS = __FEATS__;
const CLASS_NAMES = ["0 当天被领养", "1 1-7天", "2 8-30天", "3 31-100天", "4 未领养"];
document.getElementById("msize").textContent = Math.round(MODEL_B64.length * 3 / 4 / 1024) + " KB";

function b64ToU8(b64) {
  const bin = atob(b64);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return u8;
}

async function main() {
  ort.env.wasm.proxy = false;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  const t0 = performance.now();
  const session = await ort.InferenceSession.create(b64ToU8(MODEL_B64), { executionProviders: ["wasm"] });
  const loadMs = (performance.now() - t0).toFixed(0);
  document.getElementById("status").textContent = "session 就绪(" + loadMs + "ms)，推理中…";

  const t1 = performance.now();
  const results = [];
  for (const row of ROWS) {
    const t = new ort.Tensor("float32", Float32Array.from(row.values), [1, row.values.length]);
    const out = await session.run({ "float_input": t });
    const names = Object.keys(out);
    let probs = null;
    for (const n of names) {
      const v = out[n];
      if (v.dims && v.dims.length === 2 && v.dims[1] === 5) probs = Array.from(v.data);
    }
    if (!probs) probs = Array.from(Object.values(out[names[names.length-1]].data));
    const espeed = probs.reduce((s, p, k) => s + p * k, 0);
    results.push({ ...row, probs, espeed });
  }
  const inferMs = (performance.now() - t1).toFixed(1);
  results.sort((a, b) => b.espeed - a.espeed);
  document.getElementById("status").textContent =
    "5 行推理完成，单页加载 " + loadMs + "ms / 全部推理 " + inferMs + "ms（每行约 " + (inferMs/5).toFixed(1) + "ms，纯浏览器端，服务端成本 $0）";

  const list = document.getElementById("list");
  const maxE = results[0].espeed, minE = results[results.length-1].espeed;
  results.forEach((r, i) => {
    const div = document.createElement("div");
    div.className = "row";
    const w = 100 * (r.espeed - minE) / Math.max(maxE - minE, 1e-9);
    div.innerHTML = "<span>" + (i+1) + ". " + r.name + "</span>" +
      "<span class='tag'>真值: " + CLASS_NAMES[r.true_speed] + "</span>" +
      "<span>E[speed]=" + r.espeed.toFixed(3) + "</span>" +
      "<span class='bar' style='width:" + Math.max(8, w) + "px'></span>";
    list.appendChild(div);
  });
  const top = results[0];
  document.getElementById("detail").innerHTML = "<b>首位展示: " + top.name + "</b>" +
    "<table><tr><th>类别</th>" + CLASS_NAMES.map(n => "<th>" + n.split(" ")[0] + "</th>").join("") + "</tr>" +
    "<tr><td>概率</td>" + top.probs.map(p => "<td>" + p.toFixed(3) + "</td>").join("") + "</tr></table>";
}
main().catch(e => { document.getElementById("status").textContent = "失败: " + e.message; });
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
