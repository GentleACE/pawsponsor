# -*- coding: utf-8 -*-
"""og_card.jpg 生成器：1200x630 手账风分享卡（WhatsApp/FB 预览图）。可复现：python src/make_og_card.py"""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

W, H = 1200, 630
PAPER, LINE, INK, MUT = "#FFF9EF", "#5B3A29", "#3E2A1E", "#8B6B4F"
TANG, TANG2, MINT, PINK = "#FFA94D", "#FFD8A8", "#B2F2BB", "#FFC9C9"
FB = "C:/Windows/Fonts/arialbd.ttf"
FR = "C:/Windows/Fonts/arial.ttf"

im = Image.new("RGB", (W, H), PAPER)
d = ImageDraw.Draw(im)
# 手账网格
for x in range(0, W, 28):
    d.line([(x, 0), (x, H)], fill="#FFE9CF")
for y in range(0, H, 28):
    d.line([(0, y), (W, y)], fill="#FFE9CF")
# 顶部胶带
d.rectangle([480, 26, 720, 64], fill=TANG2, outline=(91, 58, 41, 60))
# 右上角简易爪印（主垫 + 三趾）
def paw(cx, cy, s, col):
    d.ellipse([cx - s, cy - s * 0.5 + s * 0.3, cx + s, cy + s * 0.9], fill=col)
    for i, (ox, oy) in enumerate([(-s * 0.75, -s * 0.5), (0, -s * 0.75), (s * 0.75, -s * 0.5)]):
        r = s * 0.32
        d.ellipse([cx + ox - r, cy + oy - r, cx + ox + r, cy + oy + r], fill=col)
paw(1080, 120, 46, TANG)
paw(980, 200, 26, "#F4B98A")
# 标题区
f_title = ImageFont.truetype(FB, 96)
f_sub = ImageFont.truetype(FR, 40)
f_small = ImageFont.truetype(FR, 30)
f_card_t = ImageFont.truetype(FB, 34)
f_card_s = ImageFont.truetype(FR, 26)
d.text((90, 110), "PawSponsor", font=f_title, fill=INK)
d.text((94, 230), "AI puts the pets who've been waiting", font=f_sub, fill=MUT)
d.text((94, 280), "too long in front of donors first.", font=f_sub, fill=MUT)
d.text((94, 350), "All models run in your browser - zero server cost.", font=f_small, fill="#B9835A")
# 三张费用卡
cards = [("$15", "One week of food", MINT), ("$30", "One vaccine shot", PINK), ("$80", "Spay/neuter surgery", TANG2)]
x0 = 90
for i, (amt, label, col) in enumerate(cards):
    x = x0 + i * 350
    d.rounded_rectangle([x, 430, x + 320, 560], radius=26, fill="#FFFFFF", outline=LINE, width=3)
    d.rounded_rectangle([x + 24, 452, x + 110, 500], radius=14, fill=col, outline=LINE, width=2)
    tw = d.textlength(amt, font=f_card_t)
    d.text((x + 24 + (86 - tw) / 2, 458), amt, font=f_card_t, fill=LINE)
    d.text((x + 24, 516), label, font=f_card_s, fill=MUT)
# 底部进度条示意
d.rounded_rectangle([90, 590, 620, 612], radius=10, fill="#FFFFFF", outline=LINE, width=2)
for i in range(0, int((530 - 0) // 9)):
    xx = 94 + i * 9
    if xx + 9 <= 560:
        d.polygon([(xx, 612), (xx + 9, 612), (xx + 4, 590), (xx - 5, 590)], fill=TANG if i % 2 == 0 else TANG2)
d.text((640, 590), "fundraising progress, tracked per pet", font=f_small, fill=MUT)

out = Path(__file__).resolve().parents[1] / "app" / "mvp" / "og_card.jpg"
im.save(out, quality=88)
print("saved", out, out.stat().st_size, "bytes")
