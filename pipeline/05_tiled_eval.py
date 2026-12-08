#!/usr/bin/env python3
"""
切片推理评测(实验 E3,SAHI 式,无 sahi 依赖):训练 @640 的 B0 权重,
推理时把大图切块重叠滑窗,各块预测坐标还原到全图后合并 NMS,
与整图推理对比 —— 论文核心问题之一:切片能否救回小目标。

用法(pipeline/ 下,卡上跑):
    python 05_tiled_eval.py runs/B0/weights/best.pt unified_6cls \
        --tile 640 --overlap 0.25 --split val --limit 1000
输出:runs/tiled_eval/<exp>/report.md(逐类 AP@0.5 对比表)

AP 实现为 IoU 0.5 的逐类 PR-AP(与 ultralytics 口径略有差异,仅用于
整图 vs 切片的同尺对比,论文主表仍以 02_validate 为准)。
"""
import argparse
from collections import defaultdict
from pathlib import Path

from utils.common import DATASETS, RUNS

NAMES = ["hand", "scope_control_body", "scope_mid_section",
         "syringe", "scope_distal_end", "short_brush"]


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def nms(dets, thr=0.5):
    """dets: [(x1,y1,x2,y2,score,cls)]"""
    dets = sorted(dets, key=lambda d: -d[4])
    keep = []
    while dets:
        d = dets.pop(0)
        keep.append(d)
        dets = [x for x in dets if x[5] != d[5] or iou(x[:4], d[:4]) < thr]
    return keep


def load_gt(img_path):
    lbl = (img_path.parent.parent / "labels" / img_path.parent.name /
           (img_path.stem + ".txt"))
    out = []
    if lbl.exists():
        W = H = None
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


def predict_full(model, img, imgsz):
    r = model.predict(str(img), imgsz=imgsz, verbose=False)[0]
    return [(float(b.xyxy[0][0]), float(b.xyxy[0][1]), float(b.xyxy[0][2]),
             float(b.xyxy[0][3]), float(b.conf), int(b.cls)) for b in r.boxes]


def predict_tiled(model, img, imgsz, tile, overlap, conf=0.10):
    from PIL import Image
    import numpy as np
    im = Image.open(img)
    W, H = im.size
    step = max(1, int(tile * (1 - overlap)))
    dets = []
    ys = list(range(0, max(1, H - tile + 1), step)) + ([H - tile] if H > tile else [0])
    xs = list(range(0, max(1, W - tile + 1), step)) + ([W - tile] if W > tile else [0])
    for y0 in ys:
        for x0 in xs:
            crop = im.crop((x0, y0, x0 + tile, y0 + tile))
            rs = model.predict(crop, imgsz=tile, verbose=False, conf=conf)
            if not rs:
                continue
            r = rs[0]
            for b in r.boxes:
                bx1, by1, bx2, by2 = (float(v) for v in b.xyxy[0])
                dets.append((bx1 + x0, by1 + y0, bx2 + x0, by2 + y0,
                             float(b.conf), int(b.cls)))
    return nms(dets)


def ap_per_class(preds_by_img, gts_by_img, iou_thr=0.5):
    """逐类 AP@0.5(preds_by_img/gts_by_img: {img: [(...)...]})"""
    scores = defaultdict(list)          # 类 -> [(score, is_tp, img)]
    n_gt = defaultdict(int)
    for img, gts in gts_by_img.items():
        used = [False] * len(gts)
        n_gt_per = defaultdict(int)
        for c, *_ in gts:
            n_gt_per[c] += 1
        for c, v in n_gt_per.items():
            n_gt[c] += v
        preds = sorted(preds_by_img.get(img, []), key=lambda d: -d[4])
        for p in preds:
            x1, y1, x2, y2, s, c = p
            best, bi = 0.0, -1
            for i, (gc, gx1, gy1, gx2, gy2) in enumerate(gts):
                if gc != c or used[i]:
                    continue
                v = iou((x1, y1, x2, y2), (gx1, gy1, gx2, gy2))
                if v > best:
                    best, bi = v, i
            tp = best >= iou_thr and bi >= 0
            if tp:
                used[bi] = True
            scores[c].append((s, tp))
    aps = {}
    for c, sc in scores.items():
        sc.sort(key=lambda t: -t[0])
        tp = fp = 0
        recs, precs = [], []
        for s, is_tp in sc:
            tp += is_tp
            fp += not is_tp
            recs.append(tp / n_gt[c] if n_gt[c] else 0)
            precs.append(tp / (tp + fp))
        ap = 0.0
        for i in range(len(recs)):
            if i + 1 < len(recs) and recs[i + 1] == recs[i]:
                continue
            ap += precs[i] * (recs[i] - (recs[i - 1] if i else 0))
        aps[NAMES[c] if c < len(NAMES) else c] = ap
    for c, n in n_gt.items():
        aps.setdefault(NAMES[c] if c < len(NAMES) else c, 0.0)
    return aps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("group")
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    imgs = sorted((DATASETS / args.group / "images" / args.split).glob("*.jpg"))[:args.limit]
    print(f"eval {len(imgs)} images ({args.split})")

    full_p, tiled_p, gts = {}, {}, {}
    for i, img in enumerate(imgs):
        gts[img] = load_gt(img)
        full_p[img] = predict_full(model, img, args.imgsz)
        tiled_p[img] = predict_tiled(model, img, args.imgsz, args.tile, args.overlap)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(imgs)}")

    ap_full = ap_per_class(full_p, gts)
    ap_tiled = ap_per_class(tiled_p, gts)

    exp = Path(args.weights).parent.parent.name
    out_dir = RUNS / "tiled_eval" / exp
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# 切片推理对比(E3)· {exp}",
             f"tile={args.tile} overlap={args.overlap} split={args.split} n={len(imgs)}", "",
             "| 类别 | 整图 AP50 | 切片 AP50 | Δ |", "|---|---|---|---|"]
    for c in NAMES:
        f, t = ap_full.get(c, 0.0), ap_tiled.get(c, 0.0)
        lines.append(f"| {c} | {f:.3f} | {t:.3f} | {t - f:+.3f} |")
    mf = sum(ap_full.values()) / max(1, len(ap_full))
    mt = sum(ap_tiled.values()) / max(1, len(ap_tiled))
    lines.append(f"| **mAP50** | **{mf:.3f}** | **{mt:.3f}** | **{mt - mf:+.3f}** |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
