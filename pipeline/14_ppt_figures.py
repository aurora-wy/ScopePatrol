#!/usr/bin/env python3
"""
PPT 专用配图(paper 版图的 PPT 化:更大字号、中文、去长标题):
  ppt_dataset.jpg      6 类样例 3x2,大字中文类名
  ppt_keyframe.jpg     关键帧 vs 插值帧,裁到 hand 区域放大,突出漂移
  ppt_scale.jpg        尺度差,只标 hand 与 distal 两个框,大字标注
  ppt_divergence.png   P2 分化:syringe ↑ vs distal ↓ 的哑铃图
  ppt_spectrum.png     解耦谱系示意:B0 / D / B1 / E1 四种结构
用法:python 14_ppt_figures.py → ../slides/figs/
"""
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from utils.common import DATASETS

OUT = DATASETS.parent / "slides" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
U = DATASETS / "unified_6cls"
FLAGS = DATASETS / "keyflags"

CN = {"hand": "手", "scope_control_body": "内镜操控部", "scope_mid_section": "内镜中段",
      "syringe": "注射器", "scope_distal_end": "内镜头端", "short_brush": "短毛刷"}
COLORS = {"hand": (0, 200, 0), "scope_control_body": (0, 160, 255), "scope_mid_section": (230, 140, 0),
          "syringe": (200, 0, 200), "scope_distal_end": (255, 80, 0), "short_brush": (150, 80, 220)}
NAMES = list(CN)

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
            if len(p) < 5:
                continue
            c = int(p[0]); cx, cy, w, h = (float(v) for v in p[1:5])
            gts.append((c, (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return gts

def flags_of(img):
    f = FLAGS / img.parent.name / (img.stem + ".txt")
    return [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip()] if f.exists() else []

def fit(im, box, pad=1.25, min_w=260):
    """以 box 为中心裁 pad 倍区域(方形),不越界。"""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    s = max(w, h, min_w) * pad
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x0 = max(0, min(im.width - s, cx - s / 2)); y0 = max(0, min(im.height - s, cy - s / 2))
    return (int(x0), int(y0), int(x0 + s), int(y0 + s))

def tag(d, xy, text, col, sz, anchor="la"):
    f = font(sz)
    bb = d.textbbox(xy, text, font=f, anchor=anchor)
    d.rectangle([bb[0] - 4, bb[1] - 3, bb[2] + 4, bb[3] + 3], fill=(0, 0, 0))
    d.text(xy, text, fill=col, font=f, anchor=anchor)


def ppt_dataset():
    import random
    rng = random.Random(11)
    imgs = sorted((U / "images" / "val").glob("*.jpg")); rng.shuffle(imgs)
    picked = {}
    for img in imgs:
        gts = load(img)
        with Image.open(img) as im:
            W, H = im.size
        for c in {g[0] for g in gts}:
            if c in picked: continue
            a = [((g[2]-g[0])*(g[3]-g[1]))/(W*H) for g in gts if g[0] == c]
            if a and 0.002 < max(a) < 0.25:
                picked[c] = img
        if len(picked) == 6: break
    cell = 560; cols = 3
    canvas = Image.new("RGB", (cols * cell, 2 * cell), (25, 25, 25))
    for c in range(6):
        if c not in picked: continue
        g = [x for x in load(picked[c]) if x[0] == c]
        im = Image.open(picked[c]).convert("RGB")
        g_sel = max(g, key=lambda t: (t[2]-t[0])*(t[3]-t[1]))
        crop_box = fit(im, g_sel[1:])
        cr = im.crop(crop_box)
        d = ImageDraw.Draw(cr)
        ox, oy = crop_box[0], crop_box[1]
        for (cc, x1, y1, x2, y2) in g:
            d.rectangle([x1-ox, y1-oy, x2-ox, y2-oy], outline=COLORS[NAMES[c]], width=7)
        cr = cr.resize((cell, cell))
        d = ImageDraw.Draw(cr)
        tag(d, (16, 14), CN[NAMES[c]], COLORS[NAMES[c]], 40)
        canvas.paste(cr, ((c % cols) * cell, (c // cols) * cell))
    canvas.save(OUT / "ppt_dataset.jpg", quality=92)
    print("ppt_dataset")


def frame_idx(stem):
    m = re.search(r"(?:cli_|t\d+_)(\d+)", stem)
    return int(m.group(1)) if m else 0


def ppt_keyframe():
    by_video = {}
    for img in sorted((U / "images" / "train").glob("*.jpg"))[:8000]:
        key = img.stem.split("-cli")[0] if "-cli" in img.stem else img.stem.rsplit("_", 1)[0]
        by_video.setdefault(key, []).append(img)
    for key, frames in by_video.items():
        frames.sort(key=lambda p: frame_idx(p.stem))
        if len(frames) < 6: continue
        for a, b in zip(frames, frames[1:]):
            ga, fa = load(a), flags_of(a); gb, fb = load(b), flags_of(b)
            if len(ga) != len(fa) or len(gb) != len(fb) or not ga: continue
            # 找 hand 在 a 为关键帧、b 为插值,且框位移明显
            for i, (c, *_r) in enumerate(ga):
                if NAMES[c] != "hand" or fa[i] != "1": continue
                j = next((k for k, g in enumerate(gb) if g[0] == c and fb[k] == "0"), None)
                if j is None: continue
                ha, hb = ga[i][1:], gb[j][1:]
                dx = abs((ha[0]+ha[2])/2 - (hb[0]+hb[2])/2)
                if dx < 0.08 * Image.open(a).width: continue
                ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
                box = fit(ia, ha, pad=1.6, min_w=320)
                ca, cb = ia.crop(box), ib.crop(box)
                for cr, g, flag in ((ca, ha, "1"), (cb, hb, "0")):
                    d = ImageDraw.Draw(cr)
                    col = (0, 220, 0) if flag == "1" else (240, 40, 40)
                    d.rectangle([g[0]-box[0], g[1]-box[1], g[2]-box[0], g[3]-box[1]], outline=col, width=8)
                    label = "人工关键帧框" if flag == "1" else "插值框(已漂移到手腕)"
                    tag(d, (16, 14), label, col, 38)
                ca = ca.resize((700, 700)); cb = cb.resize((700, 700))
                canvas = Image.new("RGB", (1400, 700), (25, 25, 25))
                canvas.paste(ca, (0, 0)); canvas.paste(cb, (700, 0))
                canvas.save(OUT / "ppt_keyframe.jpg", quality=92)
                print("ppt_keyframe:", a.stem, b.stem)
                return
    print("keyframe: no pair")


def ppt_scale():
    import random
    rng = random.Random(3)
    imgs = sorted((U / "images" / "val").glob("*.jpg")); rng.shuffle(imgs)
    for img in imgs[:4000]:
        gts = load(img)
        with Image.open(img) as im0:
            W, H = im0.size
        hands = [g for g in gts if g[0] == 0 and (g[2]-g[0])*(g[3]-g[1]) > 0.03 * W * H]
        dists = [g for g in gts if g[0] == 4]
        if not (hands and dists):
            continue
        dd = dists[0]
        # 头端在画面左下区、手在右上区,放大镜放左上角不冲突;且两者相距远
        dcx, dcy = (dd[1] + dd[3]) / 2, (dd[2] + dd[4]) / 2
        if not (0.05 * W < dcx < 0.5 * W and 0.45 * H < dcy < 0.9 * H):
            continue
        h0 = max(hands, key=lambda g: (g[3]-g[1])*(g[4]-g[2]))
        hcx, hcy = (h0[1] + h0[3]) / 2, (h0[2] + h0[4]) / 2
        if ((hcx - dcx) ** 2 + (hcy - dcy) ** 2) ** 0.5 < 0.3 * W:
            continue
        if (h0[3]-h0[1])*(h0[4]-h0[2]) < 0.06 * W * H:
            continue
        raw = Image.open(img).convert("RGB")
        h = max(hands, key=lambda g: (g[3]-g[1])*(g[4]-g[2]))
        hw, hh = h[3]-h[1], h[4]-h[2]
        dw, dh = dd[3]-dd[1], dd[4]-dd[2]
        # 先从原图裁放大区域(无标注),再合成
        bx = fit(raw, dd[1:], pad=4.0, min_w=120)
        zoom = raw.crop(bx).resize((300, 300))
        BAND = 230
        im = Image.new("RGB", (W, H + BAND), (20, 20, 20))
        im.paste(raw, (0, BAND))
        d = ImageDraw.Draw(im)
        d.rectangle([h[1], h[2]+BAND, h[3], h[4]+BAND], outline=COLORS["hand"], width=8)
        d.rectangle([dd[1], dd[2]+BAND, dd[3], dd[4]+BAND], outline=COLORS["scope_distal_end"], width=8)
        # 放大镜左上
        zx, zy = 30, BAND + 20
        d.rectangle([zx-6, zy-6, zx+306, zy+306], outline=(255,255,255), width=5)
        im.paste(zoom, (zx, zy))
        dz = ImageDraw.Draw(im)
        dz.rectangle([dd[1]-bx[0], dd[2]-bx[1], dd[3]-bx[0], dd[4]-bx[1]], outline=COLORS["scope_distal_end"], width=6) if False else None
        # 放大镜里重画头端框(按比例)
        sx = 300 / (bx[2]-bx[0]); sy = 300 / (bx[3]-bx[1])
        dz.rectangle([zx+(dd[1]-bx[0])*sx, zy+(dd[2]-bx[1])*sy, zx+(dd[3]-bx[0])*sx, zy+(dd[4]-bx[1])*sy], outline=COLORS["scope_distal_end"], width=7)
        dz.line([((dd[1]+dd[3])/2, (dd[2]+dd[4])/2+BAND), (zx, zy+150)], fill=(255,255,255), width=3)
        # 顶部标签带
        tag(d, (20, 14), f"手  {int(hw)}×{int(hh)} px", COLORS["hand"], 44)
        tag(d, (20, 78), f"内镜头端  {int(dw)}×{int(dh)} px", COLORS["scope_distal_end"], 44)
        tag(d, (20, 148), f"→ 同一帧内,面积相差 {int((hw*hh)/(dw*dh))} 倍", (255, 255, 255), 40)
        im.save(OUT / "ppt_scale.jpg", quality=92)
        print("ppt_scale:", img.stem, f"hand {int(hw)}x{int(hh)} distal {int(dw)}x{int(dh)} ratio {(hw*hh)/(dw*dh):.0f}")
        return
    print("scale: none")


def ppt_divergence():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    RED = "#C00000"; GREEN = "#2E8B57"
    classes = ["手", "操控部", "中段", "注射器", "内镜头端", "短毛刷"]
    b0 = [0.802, 0.577, 0.415, 0.352, 0.112, 0.006]
    e1 = [0.805, 0.488, 0.462, 0.483, 0.066, 0.004]
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=200)
    for i, (a, b) in enumerate(zip(b0, e1)):
        col = GREEN if b >= a else RED
        ax.plot([a, b], [i, i], color=col, lw=3, zorder=2)
        ax.scatter(a, i, s=70, color="#999", zorder=3, label="B0 基线" if i == 0 else None)
        ax.scatter(b, i, s=90, color=col, zorder=4, label="E1 (+P2)" if i == 0 else None)
        delta = b - a
        ax.text(max(a, b) + 0.02, i, f"{delta:+.3f}", va="center", fontsize=10, color=col, fontweight="bold")
    ax.set_yticks(range(6)); ax.set_yticklabels(classes, fontsize=12)
    ax.invert_yaxis()                                   # 手在上
    ax.set_ylim(5.6, -0.8)
    ax.set_xlim(0, 1.0); ax.set_xlabel("AP@0.5(val)", fontsize=11)
    ax.axvline(0.377, ls="--", lw=0.8, color="#aaa")
    ax.text(0.385, -0.62, "B0 mAP 0.377", fontsize=9, color="#888")
    ax.set_title("P2 头的分化效应:注射器 +0.131,内镜头端 −0.046(逐层分布早已预测)", fontsize=11, pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower right", fontsize=10, frameon=False, bbox_to_anchor=(1.0, -0.02))
    fig.tight_layout(); fig.savefig(OUT / "ppt_divergence.png")
    print("ppt_divergence")


def ppt_spectrum():
    """解耦谱系示意:四种结构(共享程度递减),纯 PIL 画。"""
    W, H = 1600, 620
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    f_t, f_l = font(30), font(24)
    def box(x, y, w, h, text, col, tc=(255,255,255), f=None):
        d.rounded_rectangle([x, y, x+w, y+h], radius=12, fill=col)
        d.text((x+w/2, y+h/2), text, fill=tc, font=f or f_l, anchor="mm")
    def arrow(x1, y1, x2, y2, col=(60,60,60)):
        d.line([(x1,y1),(x2,y2)], fill=col, width=4)
        d.polygon([(x2,y2),(x2-14,y2-8),(x2-14,y2+8)], fill=col)
    designs = [
        ("B0 单模型", "共享 100%", [(0,0,0,0,0,0)], "mAP 0.377"),
        ("D 双检测头", "共享 backbone", "DUAL", "… 进行中"),
        ("B1 双模型", "共享 0%", [(0,0,0),(1,1,1)], "mAP 0.338"),
    ]
    # 三列示意
    colw = W // 3
    for k, (title, sub, _, score) in enumerate(designs):
        x0 = k * colw + 30
        d.text((x0, 20), title, fill=(0,0,0), font=f_t)
        d.text((x0, 60), sub, fill=(120,120,120), font=f_l)
        cy = 150
        if k == 0:  # 单模型:backbone+neck+1 head
            box(x0+20, cy, 120, 90, "backbone", (70,130,180))
            arrow(x0+140, cy+45, x0+200, cy+45)
            box(x0+200, cy, 90, 90, "neck", (100,160,120))
            arrow(x0+290, cy+45, x0+350, cy+45)
            box(x0+350, cy, 70, 90, "head\n6 类", (200,60,60), f=font(20))
        elif k == 1:  # 双头
            box(x0+20, cy, 120, 90, "backbone", (70,130,180))
            arrow(x0+140, cy+45, x0+200, cy+45)
            box(x0+200, cy, 90, 90, "neck", (100,160,120))
            arrow(x0+290, cy+30, x0+350, cy-10)
            arrow(x0+290, cy+60, x0+350, cy+100)
            box(x0+350, cy-40, 75, 55, "大头", (200,60,60), f=font(18))
            box(x0+350, cy+80, 75, 55, "小头", (220,120,40), f=font(18))
        else:  # 双模型
            for r in range(2):
                yy = cy - 20 + r * 110
                box(x0+20, yy, 100, 70, "backbone", (70,130,180), f=font(18))
                arrow(x0+120, yy+35, x0+170, yy+35)
                box(x0+170, yy, 70, 70, "head", (200,60,60), f=font(18))
            d.text((x0+60, cy+205), "两套独立权重", fill=(120,120,120), font=f_l)
        d.text((x0, 430), score, fill=(192,0,0) if "0.3" in score else (150,150,150), font=font(34))
    # 箭头带:共享程度递减
    d.line([(60, 540), (W-60, 540)], fill=(192,0,0), width=4)
    d.polygon([(W-60,540),(W-80,530),(W-80,550)], fill=(192,0,0))
    d.text((W/2, 575), "解耦程度递增 →", fill=(192,0,0), font=f_t, anchor="ma")
    im.save(OUT / "ppt_spectrum.png")
    print("ppt_spectrum")


if __name__ == "__main__":
    ppt_dataset(); ppt_keyframe(); ppt_scale(); ppt_divergence(); ppt_spectrum()