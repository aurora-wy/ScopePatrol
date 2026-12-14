#!/usr/bin/env python3
"""
论文图片生成(本机可跑,纯 PIL,不需要 GPU):
  fig1_dataset.jpg     数据集样例:6 类各 1 张,GT 框 + 类名(数据集介绍图)
  fig2_keyframe.jpg    创新点②证据:同一视频连续帧,关键帧(绿)vs 插值帧(红)的 GT 框对比,
                       展示插值框在目标运动时的偏移
  fig3_scale.jpg       难点①证据:一帧里同时含最大类(hand)和最小类(distal_end),标注像素尺寸

用法(pipeline/ 下): python 12_paper_figures.py
输出: ../paper/figs/
"""
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from utils.common import DATASETS

NAMES = ["hand", "scope_control_body", "scope_mid_section",
         "syringe", "scope_distal_end", "short_brush"]
U = DATASETS / "unified_6cls"
FLAGS = DATASETS / "keyflags"
OUT = DATASETS.parent / "paper" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = [(0, 200, 0), (0, 160, 255), (200, 120, 0),
          (200, 0, 200), (255, 80, 0), (160, 80, 200)]
FONT = None
for fp in [r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"]:
    if Path(fp).exists():
        FONT = ImageFont.truetype(fp, 22)
        break
if FONT is None:
    FONT = ImageFont.load_default()


def load(img_path):
    lbl = img_path.parents[2] / "labels" / img_path.parent.name / (img_path.stem + ".txt")
    gts = []
    if lbl.exists():
        with Image.open(img_path) as im:
            W, H = im.size
        for line in lbl.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            c = int(p[0])
            cx, cy, w, h = (float(v) for v in p[1:5])
            gts.append((c, (cx - w / 2) * W, (cy - h / 2) * H,
                        (cx + w / 2) * W, (cy + h / 2) * H))
    return gts


def flags_of(img_path):
    f = FLAGS / img_path.parent.name / (img_path.stem + ".txt")
    return [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()] if f.exists() else []


def draw(img, gts, dst, title=None, flags=None, size_label=False):
    im = Image.open(img).convert("RGB")
    # 仅尺度图:顶部加高作标签带(leader labels),行数=框数,原图不被遮挡
    BAND = (36 + 30 * len(gts)) if size_label else 0
    if BAND:
        band = Image.new("RGB", (im.width, im.height + BAND), (0, 0, 0))
        band.paste(im, (0, BAND))
        im = band
        gts = [(c, x1, y1 + BAND, x2, y2 + BAND) for c, x1, y1, x2, y2 in gts]
    d = ImageDraw.Draw(im)
    for i, (c, x1, y1, x2, y2) in enumerate(gts):
        col = COLORS[c] if flags is None else ((0, 200, 0) if flags[i] == "1" else (230, 0, 0))
        d.rectangle([x1, y1, x2, y2], outline=col, width=4)
        tag = NAMES[c].replace("_", " ")
        if size_label:
            tag += f" {int(x2 - x1)}x{int(y2 - y1)}px"
        if flags is not None:
            tag += " key" if flags[i] == "1" else " interp"
        tw = d.textlength(tag, font=FONT)
        if size_label:
            # 尺度图:每框独占一行;框在左半图则标签左对齐,否则右对齐;引线连到框中心
            ty = 36 + i * 30
            left = (x1 + x2) / 2 < im.width / 2
            tx = 8 if left else im.width - tw - 8
            d.line([(tx + (tw if not left else 0), ty + 12), ((x1 + x2) / 2, y1)], fill=col, width=2)
            d.text((tx, ty), tag, fill=col, font=FONT)
        else:
            ty = y1 - 26 if y1 > 40 else y1 + 6
            ty += (i % 2) * 28
            tx = x1 + 4 if x1 + tw < im.width - 8 else im.width - tw - 6
            d.text((tx, ty), tag, fill=col, font=FONT)
    if title:
        d.rectangle([0, 0, im.width, 34], fill=(0, 0, 0))
        d.text((8, 5), title, fill=(255, 255, 255), font=FONT)
    im.save(dst, quality=92)


def grid(paths, dst, cols=3, cell_w=640):
    ims = [Image.open(p).convert("RGB") for p in paths]
    rows = (len(ims) + cols - 1) // cols
    ratio = ims[0].height / ims[0].width
    cell_h = int(cell_w * ratio)
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (20, 20, 20))
    for k, im in enumerate(ims):
        im = im.resize((cell_w, cell_h))
        canvas.paste(im, ((k % cols) * cell_w, (k // cols) * cell_h))
    canvas.save(dst, quality=90)


def frame_idx(stem):
    m = re.search(r"(?:cli_|t\d+_)(\d+)", stem)
    return int(m.group(1)) if m else 0


def fig_dataset():
    tmp = OUT / "_tmp"
    tmp.mkdir(exist_ok=True)
    rng = random.Random(7)
    imgs = sorted((U / "images" / "val").glob("*.jpg"))
    rng.shuffle(imgs)
    # 每类挑一张:目标框面积适中(不太小、不太满),只画该类的框
    picked = {}
    for img in imgs:
        gts = load(img)
        for c in {g[0] for g in gts}:
            if c in picked:
                continue
            with Image.open(img) as im:
                W, H = im.size
            areas = [((g[2]-g[0])*(g[3]-g[1]))/(W*H) for g in gts if g[0] == c]
            if areas and 0.002 < max(areas) < 0.25:
                picked[c] = img
        if len(picked) == 6:
            break
    paths = []
    for c in range(6):
        if c in picked:
            p = tmp / f"cls{c}.jpg"
            draw(picked[c], [g for g in load(picked[c]) if g[0] == c], p,
                 title=f"{NAMES[c].replace('_', ' ')}  (green = ground truth)")
            paths.append(p)
    grid(paths, OUT / "fig1_dataset.jpg", cols=3, cell_w=560)


def fig_keyframe():
    # 找一段连续帧:某类在相邻帧里既有 key 又有 interp,且目标在动
    by_video = {}
    for img in sorted((U / "images" / "train").glob("*.jpg"))[:6000]:
        key = img.stem.split("-cli")[0] if "-cli" in img.stem else img.stem.rsplit("_", 1)[0]
        by_video.setdefault(key, []).append(img)
    for key, frames in by_video.items():
        frames.sort(key=lambda p: frame_idx(p.stem))
        if len(frames) < 6:
            continue
        for a, b in zip(frames, frames[1:]):
            ga, fa = load(a), flags_of(a)
            gb, fb = load(b), flags_of(b)
            if not ga or len(ga) != len(fa) or len(gb) != len(fb):
                continue
            if any(x == "1" for x in fa) and any(x == "0" for x in fb):
                pa, pb = OUT / "_tmp" / "ka.jpg", OUT / "_tmp" / "kb.jpg"
                draw(a, ga, pa, title=f"{a.stem}  green = human keyframe box, red = interpolated", flags=fa)
                draw(b, gb, pb, title=f"{b.stem}  (next sampled frame; note 'hand interp' has drifted)", flags=fb)
                grid([pa, pb], OUT / "fig2_keyframe.jpg", cols=2, cell_w=720)
                print("keyframe pair:", a.stem, b.stem)
                return
    print("no keyframe pair found")


def fig_scale():
    rng = random.Random(3)
    imgs = sorted((U / "images" / "val").glob("*.jpg"))
    rng.shuffle(imgs)
    for img in imgs[:3000]:
        gts = load(img)
        cs = {g[0] for g in gts}
        if 0 in cs and 4 in cs:
            gts = sorted(gts, key=lambda g: g[0])
            draw(img, gts, OUT / "fig3_scale.jpg",
                 title="Intra-image scale gap: sizes at native resolution", size_label=True)
            print("scale frame:", img.stem)
            return
    print("no scale frame")


if __name__ == "__main__":
    fig_dataset()
    fig_keyframe()
    fig_scale()
    print("figs ->", OUT)
