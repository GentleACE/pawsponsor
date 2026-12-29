# -*- coding: utf-8 -*-
"""实验 exp007d：M2 照片分模型 ONNX 导出与体积测量。

步骤: torchvision B0(IMAGENET1K_V1) @384 → ONNX(动态 batch, opset 17)
      → fp16 转换 → onnxruntime 数值对齐校验 → 尺寸记录
部署形态: 特征提取器(此文件) + LGBM 头(exp007c, 约 2MB ONNX) 两段式
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "petfinder-pawpularity-score"
OUT = ROOT / "experiments" / "exp007d_onnx_export"
OUT.mkdir(parents=True, exist_ok=True)
IMG = 384


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1").to(device).eval()
    model = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1").eval().cpu()
    dummy = torch.randn(1, 3, IMG, IMG)
    t0 = time.time()
    torch.onnx.export(
        model, (dummy,), str(OUT / "m2_feature_b0_384.onnx"),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print(f"export {time.time()-t0:.0f}s")

    sizes = {"fp32_kb": round((OUT / "m2_feature_b0_384.onnx").stat().st_size / 1024)}

    from onnxconverter_common import float16
    import onnx
    m = onnx.load(str(OUT / "m2_feature_b0_384.onnx"))  # load_external_data 默认 True
    onnx.save(m, str(OUT / "m2_feature_b0_384.onnx"))  # 重存为自包含单文件
    m16 = float16.convert_float_to_float16(m, keep_io_types=True)
    onnx.save(m16, str(OUT / "m2_feature_b0_384_fp16.onnx"))
    sizes["fp16_kb"] = round((OUT / "m2_feature_b0_384_fp16.onnx").stat().st_size / 1024)

    # ---- LGBM 头（全量训练，部署用；OOF 版 exp007c 仅供评估）----
    import cv2
    import lightgbm as lgb
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType
    df = pd.read_csv(DATA / "train.csv")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mean_t = None
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    feats = np.zeros((len(df), 1000), dtype=np.float32)
    model = model.to(device)
    with torch.no_grad():
        for s in range(0, len(df), 96):
            batch = []
            for pid in df["Id"].iloc[s:s+96]:
                im = cv2.imread(str(DATA / "train" / f"{pid}.jpg"))
                im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                im = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                im = (im - MEAN) / STD
                batch.append(torch.from_numpy(im.transpose(2, 0, 1)))
            x = torch.stack(batch).to(device)
            f = model(x); f2 = model(x.flip(-1))
            feats[s:s+len(batch)] = ((f + f2) / 2).float().cpu().numpy()
    y = df["Pawpularity"].values.astype(float)
    head = lgb.LGBMRegressor(n_estimators=1500, learning_rate=0.03, num_leaves=63,
                             feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                             min_child_samples=20, reg_alpha=0.1, reg_lambda=0.1,
                             random_state=42, verbose=-1)
    head.fit(feats, y)
    head_onnx = convert_lightgbm(
        head.booster_, initial_types=[("float_input", FloatTensorType([None, 1000]))],
        zipmap=False, target_opset=15)
    onnx.save(head_onnx, str(OUT / "m2_head_lgbm.onnx"))
    sizes["lgbm_head_kb"] = round((OUT / "m2_head_lgbm.onnx").stat().st_size / 1024)

    # onnxruntime 对齐校验（fp32 与 fp16 各测一次）
    import onnxruntime as ort
    model = model.cpu()
    x = np.random.RandomState(0).randn(2, 3, IMG, IMG).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    check = {}
    for name in ("m2_feature_b0_384.onnx", "m2_feature_b0_384_fp16.onnx"):
        sess = ort.InferenceSession(str(OUT / name), providers=["CPUExecutionProvider"])
        out = sess.run(None, {"input": x})[0]
        check[name] = round(float(np.abs(out - ref).max()), 4)
    results = {"img": IMG, "opset": 17, "sizes": sizes, "max_logit_diff": check,
               "lgbm_head_ref": "exp007c_pretrained_384tta (LGBM→ONNX 另导, 约 2MB)"}
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
