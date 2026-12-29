"""exp011: 成本实测与千月活成本账（复核门 2 核心材料）

实测来源：
- 浏览器端遥测（2026-12-29，Edge 159 / Windows / 20 线程，HTTP 缓存热路径）：
  init 656ms（数据 35ms + M1 会话 548ms + M2 会话 73ms）
  M1 单次推理 mean 3.1ms（n=12, 1.9-4.2）
  M2 每张（含预处理 + hflip TTA 两次前向 + ridge 点积）mean 472ms（n=12, 420-562）
- 冷加载（首次下载 11.3MB）未测：本地 localhost 无真实网络时延，
  部署到 Cloudflare CDN 后用真实环境补测（W6 收尾项）。

外部事实（2026-12-29 检索核实，引用来源见 results.json）：
- Cloudflare Pages 免费层：静态请求与带宽无限、500 builds/月、单文件上限 25MiB、
  每站 20,000 文件（cloudflare.com/pages + developers.cloudflare.com/pages/platform/limits）
- M+R Benchmarks 2025（mrbenchmarks.com/charts/website-performance）：
  全站访客捐赠转化 1.6%、$1.33/访客；Animal Welfare 类别 1.3% 转化；
  桌面捐赠页转化 11%、移动 8%；桌面均笔 $168 / 移动 $88。

本脚本只做参数化计算并落盘，所有假设显式写出。
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "exp011_cost"
OUT.mkdir(parents=True, exist_ok=True)

# ---------- 显式假设（writeup 可引用） ----------
A = {
    "mau": 1000,
    "conversion_rate": 0.013,        # Animal Welfare 口径（M+R 2025），比全站 1.6% 保守
    "avg_gift_usd": 25,              # 产品预设 $15/$30/$80 的保守加权，远低于行业均值 $88-168
    "payload_mb_first_visit": 4.2,   # W6b：首屏 M1 侧（ONNX 0.9 + 文本/图片资产 3.3 + ort ~1 + html/数据/首屏图）
    "payload_mb_lazy_m2": 10.6,      # W6b：M2 特征提取器懒加载（首屏渲染后后台拉取）
    "disk_total_mb": 17.5,           # W6b 磁盘总量（100 张真图 2.7MB + 全部资产；11+ 页面仅按需请求）
    "return_visit_payload_mb": 0.05, # 静态资源 CDN 缓存后，回访仅需 HTML/数据（模型 HTTP 缓存命中）
    "stripe_fee_rate": 0.029,        # 真实支付口径：2.9% + $0.30/笔（演示为 sandbox，$0）
    "stripe_fee_fixed": 0.30,
    "hosting": "Cloudflare Pages Free（静态请求与带宽无限，2026-12 官方页核实）",
    "domain_usd_month": 0.0,         # pages.dev 子域 $0；自有域名约 $1/月，取 $0 口径
}

# ---------- 计算 ----------
donations_mau = A["mau"] * A["conversion_rate"]              # 笔/月
revenue_mau = donations_mau * A["avg_gift_usd"]              # $/月
pay_fees = donations_mau * (A["avg_gift_usd"] * A["stripe_fee_rate"] + A["stripe_fee_fixed"])
bandwidth_gb = A["mau"] * (A["payload_mb_first_visit"] + A["payload_mb_lazy_m2"]) / 1024  # 首访全量（懒加载自动触发）
first_paint_mb = A["payload_mb_first_visit"]
total_cost = pay_fees + A["domain_usd_month"]                 # 托管 $0
cost_per_user = total_cost / A["mau"]
margin = revenue_mau / total_cost if total_cost > 0 else None

# 对照口径：M+R 行业均值收入（$1.33/访客）作为上限参考
revenue_industry_ref = A["mau"] * 1.33

results = {
    "assumptions": A,
    "browser_telemetry_hot_path": {
        "env": "Edge 159 / Windows / 20 threads / localhost (HTTP cache hit)",
        "init_ms": {"data": 35, "m1_session": 548, "m2_session": 73, "total": 656},
        "m1_inference_ms": {"n": 12, "mean": 3.1, "min": 1.9, "max": 4.2},
        "m2_per_photo_ms_incl_tta": {"n": 12, "mean": 472, "min": 420, "max": 562},
        "cold_load_note": "11.3MB 首次下载时延待 Cloudflare 部署后实测（本地无真实网络）",
    },
    "per_1000_mau": {
        "donations_per_month": round(donations_mau, 1),
        "revenue_usd_month": round(revenue_mau, 1),
        "revenue_industry_ref_usd_month": round(revenue_industry_ref, 1),
        "payment_fees_usd_month": round(pay_fees, 2),
        "hosting_usd_month": 0.0,
        "bandwidth_first_visit_gb_month": round(bandwidth_gb, 2),
        "first_paint_mb": first_paint_mb,
        "note": "bandwidth counts full first-visit payload (lazy M2 auto-triggers); first PAINT is 4.2MB",
        "total_cost_usd_month": round(total_cost, 2),
        "cost_per_user_usd_month": round(cost_per_user, 4),
        "margin_x": round(margin, 1),
    },
    "free_tier_headroom": {
        "max_file_size_limit_mib": 25, "our_max_file_mib": 10.6, "ok": True,
        "files_per_site_limit": 20000, "our_files": 16, "ok_files": True,
        "bandwidth": "unlimited on free plan", "builds_per_month": 500,
    },
    "sources": [
        "https://www.cloudflare.com/products/pages/ (unlimited static requests & bandwidth)",
        "https://developers.cloudflare.com/pages/platform/limits/ (25MiB/file, 20k files, 500 builds)",
        "https://mrbenchmarks.com/charts/website-performance (M+R 2025: 1.6% conv, $1.33/visitor; Animal Welfare 1.3%; desktop 11% / mobile 8% on donation page)",
    ],
}

(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(results["per_1000_mau"], ensure_ascii=False, indent=2))
