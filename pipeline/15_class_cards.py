#!/usr/bin/env python3
"""每类一张独立大图(PPT 第 3 页「六类目标」用,6 张并排或 2 行):
裁到目标 1.6 倍上下文,大字中文名 + 一行说明 + 典型像素尺寸。
用法(pipeline/ 下): python 15_class_cards.py → ../slides/figs/cls_<name>.jpg
"""
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from utils.common import DATASETS

OUT = DATASETS.parent / "slides" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
U = DATASETS / "unified_6cls"

META = {
    "hand":                ("手", "操作者的手(戴手套)", "常遮挡器械,运动快", (0, 200, 0)),
    "scope_control_body":  ("内镜操控部", "内镜的握持/旋钮段", "与中段同属一根镜体", (0, 160, 255)),
    "scope_mid_section":   ("内镜中段", "内镜的插入管中段", "细长形,长宽比极端", (230, 140, 0)),
    "syringe":             ("注射器", "冲洗/注射用注射器", "中-小目标,在手里频繁移动", (200, 0, 200)),
    "scope_distal_end":    ("内镜头端", "内镜最前端的弯曲段", "全数据集最小目标,中位 0.34% 面积", (255, 80, 0)),
    "short_brush":         ("短毛刷", "清洗钳道的短刷", "最少样本(3.8k 框),细杆状", (150, 80, 220)),
}
NAMES = list(META)

def font(sz):
    for fp in [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
        if Path(fp).exists():
            return ImageFont.truetype(fp, sz)
    return ImageFont.load_default()

def load(img):
    lbl = img.parents[2] / "labels" / img.parent.name / (img.stem + ".txt")
    gts = []
    if lbl.exists():
        with Image.open(img) as im:
            W, H = im.size
        for line in lbl.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 5: continue
            c = int(p[0]); cx, cy, w, h = (float(v) for v in p[1:5])
            gts.append((c, (cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H))
    return gts

def square(im, box, pad):
    x1, y1, x2, y2 = box
    s = max(x2-x1, y2-y1) * pad
    cx, cy = (x1+x2)/2, (y1+y2)/2
    x0 = max(0, min(im.width - s, cx - s/2)); y0 = max(0, min(im.height - s, cy - s/2))
    return (int(x0), int(y0), int(x0+s), int(y0+s))

def main():
    rng = random.Random(21)
    imgs = sorted((U / "images" / "val").glob("*.jpg")); rng.shuffle(imgs)
    picked = {}
    for img in imgs:
        gts = load(img)
        with Image.open(img) as im: W, H = im.size
        for c in {g[0] for g in gts}:
            if c in picked: continue
            a = [((g[2]-g[0])*(g[3]-g[1]))/(W*H) for g in gts if g[0] == c]
            if a and 0.003 < max(a) < 0.2:
                picked[c] = img
        if len(picked) == 6: break
    S = 640
    for c in range(6):
        if c not in picked: continue
        name = NAMES[c]; cn, desc, note, col = META[name]
        g = [x for x in load(picked[c]) if x[0] == c]
        g_sel = max(g, key=lambda t: (t[2]-t[0])*(t[3]-t[1]))
        im = Image.open(picked[c]).convert("RGB")
        box = square(im, g_sel[1:], 1.7)
        cr = im.crop(box).resize((S, S))
        sx = S / (box[2]-box[0])
        d = ImageDraw.Draw(cr)
        bw = max(3, int(6 * (sx / 0.5)) ) if sx > 0.5 else 6
        d.rectangle([(g_sel[1]-box[0])*sx, (g_sel[2]-box[1])*sx, (g_sel[3]-box[0])*sx, (g_sel[4]-box[1])*sx], outline=col, width=7)
        # 底部信息带
        band = Image.new("RGB", (S, 150), (20, 20, 20))
        bd = ImageDraw.Draw(band)
        bd.text((18, 12), cn, font=font(44), fill=col)
        bd.text((18, 68), desc, font=font(24), fill=(230, 230, 230))
        bd.text((18, 104), note, font=font(20), fill=(160, 160, 160))
        out = Image.new("RGB", (S, S + 150), (20, 20, 20))
        out.paste(cr, (0, 0)); out.paste(band, (0, S))
        out.save(OUT / f"cls_{name}.jpg", quality=92)
        print("card:", name, f"{int(g_sel[3]-g_sel[1])}x{int(g_sel[4]-g_sel[2])}px")

if __name__ == "__main__":
    main()