#!/usr/bin/env python3
"""
可视化套件(答辩 §6 / 论文定性分析):
  (1) 逐类检测画廊:每类挑最好/最差各几张,画 GT(绿)与预测(红)框存图;
  (2) 混淆矩阵:val 预测与 GT 在 IoU>=0.5 下匹配后的类别混淆计数;
  (3) 尺度-召回曲线:GT 框按面积分桶,逐桶算召回(检测难度的直观展示)。

用法(pipeline/ 下,卡上跑;依赖 torch/ultralytics/PIL/matplotlib):
    python 06_visualize.py runs/B0/weights/best.pt unified_6cls --limit 800
输出:runs/<exp>/vis/{gallery,confusion.md,scale_recall.md,...}
"""
import argparse
from collections import defaultdict
from pathlib import Path

from utils.common import DATASETS, RUNS

NAMES = ["hand", "scope_control_body", "scope_mid_section",
         "syringe", "scope_distal_end", "short_brush"]
COLORS = {}          # matplotlib 色板按类分配


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(img_path):
    lbl = (img_path.parent.parent / "labels" / img_path.parent.name /
           (img_path.stem + ".txt"))
    out = []
    if lbl.exists():
        from PIL import Image
        with Image.open(img_path) as im:
            W, H = im.size
        for line in lbl.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            c = int(p[0])
            cx, cy, w, h = (float(v) for v in p[1:5])
            out.append((c, (cx - w / 2) * W, (cy - h / 2) * H,
                        (cx + w / 2) * W, (cy + h / 2) * H))
    return out


def draw_boxes(img, gts, preds, dst):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(img).convert("RGB")
    d = ImageDraw.Draw(im)
    for c, x1, y1, x2, y2 in gts:
        d.rectangle([x1, y1, x2, y2], outline=(0, 200, 0), width=3)
        d.text((x1 + 2, y1 + 2), NAMES[c], fill=(0, 200, 0))
    for x1, y1, x2, y2, s, c in preds:
        d.rectangle([x1, y1, x2, y2], outline=(230, 0, 0), width=2)
        d.text((x1 + 2, y2 - 10), f"{NAMES[c]} {s:.2f}", fill=(230, 0, 0))
    im.save(dst)


def match(gts, preds, thr=0.5):
    """返回 (混淆计数, 每桶命中/总数, 每类最佳/最差图)。"""
    conf = defaultdict(lambda: defaultdict(int))
    used = [False] * len(preds)
    area_buckets = {"<0.2%": 0, "0.2-0.5%": 0, "0.5-2%": 0, ">2%": 0}
    area_hit = {k: 0 for k in area_buckets}
    for c, x1, y1, x2, y2 in gts:
        area = (x2 - x1) * (y2 - y1) / (im_W * im_H)
        b = ("<0.2%" if area < 0.002 else "0.2-0.5%" if area < 0.005
             else "0.5-2%" if area < 0.02 else ">2%")
        area_buckets[b] += 1
        best, bi = thr, -1
        for i, (px1, py1, px2, py2, s, pc) in enumerate(preds):
            if used[i]:
                continue
            v = _iou((x1, y1, x2, y2), (px1, py1, px2, py2))
            if v >= best:
                best, bi = v, i
        if bi >= 0:
            used[bi] = True
            conf[c][preds[bi][5]] += 1
            area_hit[b] += 1
        else:
            conf[c]["<miss>"] += 1
    return conf, (area_buckets, area_hit)


im_W = im_H = 1        # 画 GT 时由调用方按图设置


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("group")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=600)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    imgs = sorted((DATASETS / args.group / "images" / args.split).glob("*.jpg"))[:args.limit]
    exp = Path(args.weights).parent.parent.name
    out = RUNS / exp / "vis"
    (out / "gallery").mkdir(parents=True, exist_ok=True)

    global im_W, im_H
    total_conf = defaultdict(lambda: defaultdict(int))
    buckets = defaultdict(int)
    hits = defaultdict(int)
    per_img_score = defaultdict(list)      # 类 -> [(ap-ish 分数, img, preds, gts)]
    for i, img in enumerate(imgs):
        gts = load_gt(img)
        if not gts:
            continue
        from PIL import Image
        with Image.open(img) as im:
            im_W, im_H = im.size
        r = model.predict(str(img), verbose=False)[0]
        preds = [(float(b.xyxy[0][0]), float(b.xyxy[0][1]), float(b.xyxy[0][2]),
                  float(b.xyxy[0][3]), float(b.conf), int(b.cls)) for b in r.boxes]
        conf, (bk, ht) = match(gts, preds)
        for c, row in conf.items():
            for k, v in row.items():
                total_conf[c][k] += v
        for k in buckets:
            buckets[k] += bk[k]
            hits[k] += ht[k]
        for c, *_ in gts:
            tp = conf[c].get(c, 0)
            per_img_score[c].append((tp / max(1, sum(1 for gc, *_ in gts if gc == c)),
                                     img, preds, gts))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(imgs)}")

    # 画廊:每类最好/最差
    for c, items in per_img_score.items():
        items.sort(key=lambda t: -t[0])
        for tag, (score, img, preds, gts) in zip(("best", "worst"),
                                                 (items[0], items[-1]) if items else ()):
            draw_boxes(img, [g for g in gts if g[0] == c], preds,
                       out / "gallery" / f"{NAMES[c]}_{tag}.jpg")

    # 混淆矩阵
    keys = list(range(len(NAMES))) + ["<miss>"]
    lines = ["# 混淆矩阵(GT 行 / 预测列,IoU>=0.5 匹配后计数)", "",
             "| GT vs Pred | " + " | ".join(str(NAMES[k]) if k != "<miss>" else k for k in keys) + " |",
             "|" + "---|" * (len(keys) + 1)]
    for g in range(len(NAMES)):
        row = total_conf[g]
        cells = [str(row.get(k, 0)) for k in keys]
        lines.append(f"| {NAMES[g]} | " + " | ".join(cells) + " |")
    (out / "confusion.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 尺度-召回
    lines = ["# 尺度-召回(GT 面积分桶)", "", "| 桶 | GT 数 | 命中 | 召回 |", "|---|---|---|---|"]
    for k in buckets:
        n, h = buckets[k], hits[k]
        lines.append(f"| {k} | {n} | {h} | {h / n:.1%} |" if n else f"| {k} | 0 | 0 | - |")
    (out / "scale_recall.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\nwritten: {out}(confusion.md / scale_recall.md / gallery/)")


if __name__ == "__main__":
    main()
