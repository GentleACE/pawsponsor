# -*- coding: utf-8 -*-
"""实验 exp008：Pawpularity 泄漏探测与划分定稿（复核门 1 补丁二）。

协议（预注册）:
  - 动机: Pawpularity 无 RescuerID 字段，但存在"同一主体多张照片/近重复图"的隐性
    分组泄漏风险（2021 原赛社区讨论过）。把 exp003 的 GroupKFold 教训主动迁移过来。
  - 探测方法: 每张图算 md5（精确重复）+ dHash/aHash 64bit（感知哈希）；
    近重复判定 = md5 相同 OR min(dHash, aHash) 汉明距离 ≤ 6
    （64bit 随机图对均值距离约 32，≤6 为保守近重复阈值）
  - 分组: union-find 合并近重复对
  - 预注册决策规则: 覆盖率 = 属于多图组的图片占比；
    ≥ 1% → 划分改为按组 GroupKFold(5)；< 1% → 保持 KFold(5, seed 42)，
    无论哪种结果，探测过程与本决策规则写入 writeup
  - 产出: results.json（距离分布/组分布/覆盖率）、groups.csv（Id→组）
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "petfinder-pawpularity-score"
OUT = ROOT / "experiments" / "exp008_pawpularity_leakage"
OUT.mkdir(parents=True, exist_ok=True)
NEAR_DUP_THRESH = 6  # 64bit 汉明距离
COVERAGE_RULE = 0.01  # 预注册: 覆盖率≥1% 改分组划分


def dhash(im: np.ndarray) -> int:
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    d = g[:, 1:] > g[:, :-1]
    return int(np.packbits(d.flatten()).tobytes().hex(), 16)


def ahash(im: np.ndarray) -> int:
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (8, 8), interpolation=cv2.INTER_AREA)
    d = g.flatten() > g.mean()
    return int(np.packbits(d.flatten()).tobytes().hex(), 16)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def main():
    df = pd.read_csv(DATA / "train.csv")
    ids = df["Id"].tolist()
    paths = [str(DATA / "train" / f"{i}.jpg") for i in ids]
    n = len(ids)
    print(f"images: {n}")

    import hashlib
    dh, ah, md5s = [], [], []
    for i, p in enumerate(paths):
        raw = Path(p).read_bytes()
        md5s.append(hashlib.md5(raw).hexdigest())
        im = cv2.imread(p)
        dh.append(dhash(im))
        ah.append(ahash(im))
        if (i + 1) % 2000 == 0:
            print(f"  hashed {i+1}/{n}")
    dh = np.array(dh, dtype=object)
    ah = np.array(ah, dtype=object)

    # 精确重复
    exact_pairs = 0
    md5_to_idx = {}
    uf = UF(n)
    for i, m in enumerate(md5s):
        if m in md5_to_idx:
            uf.union(md5_to_idx[m], i)
            exact_pairs += 1
        else:
            md5_to_idx[m] = i

    # 感知近重复: 桶化 dHash 加速（同前 12bit 才细比）
    from collections import defaultdict
    buckets = defaultdict(list)
    for i in range(n):
        buckets[dh[i] >> 52].append(i)
    near_pairs = []
    dist_all = []
    for i in range(n):
        b = dh[i] >> 52
        cands = set()
        for k in (b - 1, b, b + 1):
            cands.update(buckets.get(k, []))
        for j in cands:
            if j <= i:
                continue
            dd = hamming(dh[i], dh[j])
            da = hamming(ah[i], ah[j])
            dist_all.append(dd)
            if min(dd, da) <= NEAR_DUP_THRESH:
                near_pairs.append((i, j, min(dd, da)))
                uf.union(i, j)
    print(f"exact dup pairs: {exact_pairs}, near-dup pairs: {len(near_pairs)}")

    groups = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    sizes = sorted((len(v) for v in groups.values()), reverse=True)
    multi = [g for g in groups.values() if len(g) >= 2]
    coverage = sum(len(g) for g in multi) / n

    results = {
        "n_images": n,
        "n_groups": len(groups),
        "exact_dup_pairs": exact_pairs,
        "near_dup_pairs": len(near_pairs),
        "near_pairs_detail": [(ids[i], ids[j], d) for i, j, d in near_pairs[:50]],
        "group_size_top20": sizes[:20],
        "n_multi_image_groups": len(multi),
        "coverage_multi_image": round(coverage, 4),
        "decision_rule": f"coverage >= {COVERAGE_RULE} -> GroupKFold by group; else KFold(5, seed 42)",
        "decision": "GroupKFold by group" if coverage >= COVERAGE_RULE else "KFold(5, seed 42) plain",
    }
    if dist_all:
        arr = np.array(dist_all)
        results["hamming_dist_percentiles"] = {str(q): float(np.percentile(arr, q)) for q in (1, 5, 25, 50, 75, 95, 99)}

    pd.DataFrame({"Id": ids, "group": [uf.find(i) for i in range(n)]}).to_csv(OUT / "groups.csv", index=False)
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in results.items() if k != "near_pairs_detail"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
