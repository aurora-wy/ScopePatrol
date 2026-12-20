#!/usr/bin/env python3
"""
切片推理评测(实验 E3,SAHI 式,无 sahi 依赖):训练 @640 的 B0 权重,
推理时把大图切块重叠滑窗,各块预测坐标还原到全图后合并 NMS,
与整图推理对比 —— 论文核心问题之一:切片能否救回小目标。

用法(pipeline/ 下,卡上跑):
    python 05_tiled_eval.py runs/B0/weights/best.pt unified_6cls \
        --tile 640 --overlap 0.25 --split val --limit 1000
输出:runs/tiled_eval/<exp>/report.md

主流程:conf=0.001,用 Ultralytics 的 mAP50 / mAP50-95 / 逐类 AP@0.5,
AP_small 为 COCO area<32²。ap_per_class / load_gt / nms / iou 仍是原来的
辅助函数,09_viewpoint_stats.py 与 10_roi_rescue.py 继续用它们。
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
    lbl = (img_path.parents[2] / "labels" / img_path.parent.name /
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


def predict_full(model, img, imgsz, conf=None, return_time=False):
    """默认不传 conf,与原先的 predict 行为一致。E3 主流程会传入 0.001。"""
    kw = {"verbose": False}
    if conf is not None:
        kw.update(conf=conf, iou=0.7, max_det=300)
    r = model.predict(str(img), imgsz=imgsz, **kw)[0]
    boxes = [(float(b.xyxy[0][0]), float(b.xyxy[0][1]), float(b.xyxy[0][2]),
              float(b.xyxy[0][3]), float(b.conf), int(b.cls)) for b in r.boxes]
    if not return_time:
        return boxes
    return boxes, float((getattr(r, "speed", None) or {}).get("inference") or 0.0)


def predict_tiled(model, img, imgsz, tile, overlap, conf=0.10, nms_thr=0.5,
                  max_det=None, return_time=False):
    from PIL import Image
    import numpy as np
    im = Image.open(img)
    W, H = im.size
    step = max(1, int(tile * (1 - overlap)))
    dets = []
    infer_ms = 0.0
    ys = list(range(0, max(1, H - tile + 1), step)) + ([H - tile] if H > tile else [0])
    xs = list(range(0, max(1, W - tile + 1), step)) + ([W - tile] if W > tile else [0])
    for y0 in ys:
        for x0 in xs:
            crop = im.crop((x0, y0, x0 + tile, y0 + tile))
            # 裁片边长和网络输入分开。Ultralytics 把框还原到裁片像素，再加回全图偏移。
            rs = model.predict(crop, imgsz=imgsz, verbose=False, conf=conf, iou=0.7, max_det=300)
            if not rs:
                continue
            r = rs[0]
            infer_ms += float((getattr(r, "speed", None) or {}).get("inference") or 0.0)
            for b in r.boxes:
                bx1, by1, bx2, by2 = (float(v) for v in b.xyxy[0])
                if min(bx1, by1) < -1 or max(bx2, by2) > tile + 1:
                    raise RuntimeError(
                        f"裁片框超出裁片坐标: {(bx1, by1, bx2, by2)} tile={tile} imgsz={imgsz}")
                dets.append((bx1 + x0, by1 + y0, bx2 + x0, by2 + y0,
                             float(b.conf), int(b.cls)))
    kept = nms(dets, nms_thr)
    if max_det is not None:
        kept = sorted(kept, key=lambda d: -d[4])[:max_det]
    if return_time:
        return kept, infer_ms
    return kept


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
        # 召回率不变时不能跳过当前点，否则高分 TP 后面的低分 FP 会把 AP 算成 0。
        # 用召回率右侧的最大精确率做包络积分。
        ap = 0.0
        mrec = [0.0] + recs + [1.0]
        mpre = [0.0] + precs + [0.0]
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        for i in range(1, len(mrec)):
            if mrec[i] != mrec[i - 1]:
                ap += (mrec[i] - mrec[i - 1]) * mpre[i]
        aps[NAMES[c] if c < len(NAMES) else c] = ap
    for c, n in n_gt.items():
        aps.setdefault(NAMES[c] if c < len(NAMES) else c, 0.0)
    return aps


def val_metrics(preds_by_img, gts_by_img):
    """与 model.val() 相同的 mAP50、mAP50-95、逐类 AP@0.5,外加 COCO AP_small。"""
    import numpy as np
    from PIL import Image
    from ultralytics.utils.metrics import DetMetrics, _match_iou, box_iou

    metrics = DetMetrics({i: n for i, n in enumerate(NAMES)})
    coco_images, coco_anns, coco_preds = [], [], []
    ann_id = 1
    for image_id, img in enumerate(gts_by_img, start=1):
        gts = gts_by_img[img]
        preds = sorted(preds_by_img.get(img, []), key=lambda d: -d[4])
        n_pred = len(preds)
        if n_pred == 0 or len(gts) == 0:
            tp = np.zeros((n_pred, 10), dtype=bool)
        else:
            import torch
            gt_xyxy = torch.tensor([[*g[1:]] for g in gts], dtype=torch.float32)
            pr_xyxy = torch.tensor([p[:4] for p in preds], dtype=torch.float32)
            iou = box_iou(gt_xyxy, pr_xyxy).numpy()
            same = np.array([g[0] for g in gts])[:, None] == np.array([p[5] for p in preds])[None, :]
            tp = _match_iou(iou * same, np.linspace(0.5, 0.95, 10))
        target_cls = np.array([g[0] for g in gts], dtype=float)
        metrics.update_stats({
            "tp": tp,
            "conf": np.array([p[4] for p in preds], dtype=float),
            "pred_cls": np.array([p[5] for p in preds], dtype=float),
            "target_cls": target_cls,
            "target_img": np.unique(target_cls) if target_cls.size else np.zeros(0),
            "im_name": str(img),
        })
        with Image.open(img) as im:
            w, h = im.size
        coco_images.append({"id": image_id, "file_name": img.name, "width": w, "height": h})
        for c, x1, y1, x2, y2 in gts:
            bw, bh = x2 - x1, y2 - y1
            coco_anns.append({
                "id": ann_id, "image_id": image_id, "category_id": c + 1,
                "bbox": [x1, y1, bw, bh], "area": bw * bh, "iscrowd": 0,
            })
            ann_id += 1
        for x1, y1, x2, y2, score, c in preds:
            coco_preds.append({
                "image_id": image_id, "category_id": int(c) + 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score),
            })
    metrics.process()
    ap50 = {n: 0.0 for n in NAMES}
    for i, cidx in enumerate(list(metrics.box.ap_class_index)):
        ap50[NAMES[int(cidx)]] = float(metrics.box.ap50[i])
    return {
        "map50": float(metrics.box.map50),
        "map": float(metrics.box.map),
        "ap50": ap50,
        "ap_small": _coco_ap_small(coco_images, coco_anns, coco_preds),
    }


def _coco_ap_small(images, annotations, preds):
    if not annotations or not preds:
        return None
    from faster_coco_eval import COCO, COCOeval_faster

    gt = {
        "images": images, "annotations": annotations,
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(NAMES)],
    }
    coco = COCO(gt)
    ev = COCOeval_faster(coco, coco.loadRes(preds), iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    raw = float(ev.stats_as_dict.get("AP_small", -1))
    if raw < 0:
        return None
    return raw / 100.0 if raw > 1 else raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("group")
    ap.add_argument("--tile", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--imgsz", type=int, default=640,
                    help="整图和裁片送入网络的边长。裁片边长由 --tile 决定")
    ap.add_argument("--out", default="",
                    help="报告目录名，默认 tiled_eval/<权重实验名>")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)
    imgs = sorted((DATASETS / args.group / "images" / args.split).glob("*.jpg"))[:args.limit]
    print(f"eval {len(imgs)} images ({args.split})")

    import time
    full_p, tiled_p, gts = {}, {}, {}
    full_ms = tiled_ms = 0.0
    wall0 = time.perf_counter()
    for i, img in enumerate(imgs):
        gts[img] = load_gt(img)
        full_p[img], dt = predict_full(model, img, args.imgsz, conf=0.001, return_time=True)
        tiled_p[img], dt_t = predict_tiled(
            model, img, args.imgsz, args.tile, args.overlap,
            conf=0.001, nms_thr=0.7, max_det=300, return_time=True)
        full_ms += dt
        tiled_ms += dt_t
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(imgs)}")
    wall_s = time.perf_counter() - wall0

    scored = {
        "full": val_metrics(full_p, gts),
        "tiled": val_metrics(tiled_p, gts),
    }
    n = max(1, len(imgs))
    scored["full"]["fps"] = 1000.0 * n / full_ms if full_ms else None
    scored["tiled"]["fps"] = 1000.0 * n / tiled_ms if tiled_ms else None

    exp = Path(args.weights).parent.parent.name
    out_dir = RUNS / "tiled_eval" / (args.out or exp)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# 切片推理对比(E3)· {exp}",
             f"tile={args.tile} imgsz={args.imgsz} overlap={args.overlap} "
             f"split={args.split} n={len(imgs)}",
             "conf=0.001,AP 用 Ultralytics 公式;AP_small 为 COCO area<32²;FPS 只计推理。",
             f"完整耗时 {wall_s:.1f}s，含整图与切片推理、读图和写报告前的评测。",
             "",
             "| 指标 | 整图 | 切片 | Δ |", "|---|---|---|---|"]
    for key, label, spec in (("map50", "mAP50", ".3f"), ("map", "mAP50-95", ".3f"),
                             ("ap_small", "AP_small", ".3f"), ("fps", "FPS", ".0f")):
        f, t = scored["full"].get(key), scored["tiled"].get(key)
        fv = "—" if f is None else format(f, spec)
        tv = "—" if t is None else format(t, spec)
        dv = "—" if f is None or t is None else format(t - f, "+" + spec)
        lines.append(f"| {label} | {fv} | {tv} | {dv} |")
    lines += ["", "| 类别 | 整图 AP50 | 切片 AP50 | Δ |", "|---|---|---|---|"]
    for c in NAMES:
        f, t = scored["full"]["ap50"][c], scored["tiled"]["ap50"][c]
        lines.append(f"| {c} | {f:.3f} | {t:.3f} | {t - f:+.3f} |")
    lines += ["", "边界框：没有任何一块裁片完整包含该真实框。命中：同类预测 IoU≥0.5。",
              "", "| 类别 | 边界框 | 边界命中 | 内部框 | 内部命中 |",
              "|---|---|---|---|---|"]
    for ci, name in enumerate(NAMES):
        edge_n = edge_hit = in_n = in_hit = 0
        for img in imgs:
            from PIL import Image
            with Image.open(img) as im:
                W, H = im.size
            step = max(1, int(args.tile * (1 - args.overlap)))
            ys = list(range(0, max(1, H - args.tile + 1), step)) + (
                [H - args.tile] if H > args.tile else [0])
            xs = list(range(0, max(1, W - args.tile + 1), step)) + (
                [W - args.tile] if W > args.tile else [0])
            tiles = [(x0, y0, x0 + args.tile, y0 + args.tile) for y0 in ys for x0 in xs]
            for c, x1, y1, x2, y2 in gts[img]:
                if c != ci:
                    continue
                inside = any(x1 >= tx1 and y1 >= ty1 and x2 <= tx2 and y2 <= ty2
                             for tx1, ty1, tx2, ty2 in tiles)
                hit = any(p[5] == c and iou(p[:4], (x1, y1, x2, y2)) >= 0.5
                          for p in tiled_p[img])
                if inside:
                    in_n += 1
                    in_hit += hit
                else:
                    edge_n += 1
                    edge_hit += hit
        lines.append(f"| {name} | {edge_n} | {edge_hit} | {in_n} | {in_hit} |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
