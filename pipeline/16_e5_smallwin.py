#!/usr/bin/env python3
"""E5 小滑窗对照。推理网格与训练裁片分开，不改 10_roi_rescue 的训练常量。

先对验证集做全量网格覆盖，再按 sorted_imgs[i * N // 300] 均匀抽 300 帧。
64/64 或 64/16 有真实框能到 IoU 0.5 才加载现有 ResNet18，比较外接框合并与同类 NMS。
报告写到 runs/E5_rescue/smallwin/，不覆盖 report.md。几何覆盖率不是检测召回率。
"""
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from utils.common import DATASETS, RUNS

NAMES = ["hand", "scope_control_body", "scope_mid_section",
         "syringe", "scope_distal_end", "short_brush"]
RESCUE = [3, 4, 5]
CLS_NAMES = ["syringe", "scope_distal_end", "short_brush", "background"]
GRIDS = [(192, 64), (64, 64), (64, 16)]
OUT = RUNS / "E5_rescue" / "smallwin"
THR = 0.6


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def grid(W, H, window, stride):
    return [(x0, y0, x0 + window, y0 + window)
            for y0 in range(0, max(1, H - window + 1), stride)
            for x0 in range(0, max(1, W - window + 1), stride)]


def load_gt(img):
    from PIL import Image
    lbl = img.parents[2] / "labels" / img.parent.name / (img.stem + ".txt")
    out = []
    if not lbl.exists():
        return out
    with Image.open(img) as im:
        W, H = im.size
    for line in lbl.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c = int(p[0])
        cx, cy, w, h = (float(v) for v in p[1:5])
        out.append((c, (cx - w / 2) * W, (cy - h / 2) * H,
                    (cx + w / 2) * W, (cy + h / 2) * H, W, H))
    return out


def cover(imgs):
    rows = []
    passed = []
    for window, stride in GRIDS:
        per = {c: [] for c in RESCUE}
        right = bottom = outside = n = 0
        for img in imgs:
            gts = [g for g in load_gt(img) if g[0] in RESCUE]
            if not gts:
                continue
            wins = grid(gts[0][5], gts[0][6], window, stride)
            right_edge = max(w[2] for w in wins)
            bottom_edge = max(w[3] for w in wins)
            for c, x1, y1, x2, y2, W, H in gts:
                n += 1
                best = max((iou((x1, y1, x2, y2), w) for w in wins), default=0.0)
                per[c].append(best)
                if best == 0:
                    outside += 1
                if x2 > right_edge:
                    right += 1
                if y2 > bottom_edge:
                    bottom += 1
        lines = [f"## {window}/{stride}", ""]
        any_hit = False
        for c in RESCUE:
            vals = per[c]
            hit = sum(v >= 0.5 for v in vals)
            med = statistics.median(vals) if vals else 0
            if hit:
                any_hit = True
            if not vals:
                lines.append(f"- {NAMES[c]}: n=0，无法评估")
            else:
                lines.append(f"- {NAMES[c]}: n={len(vals)} median maxIoU={med:.3f} "
                             f"几何覆盖 IoU≥0.5 {hit}/{len(vals)}")
        lines.append(f"- 无重叠 {outside}/{n}; 框伸出网格右侧 {right}; 伸出底部 {bottom}")
        lines.append("")
        rows.extend(lines)
        if window == 64 and any_hit:
            passed.append((window, stride))
    return rows, passed


def hits(preds, gts):
    used = [False] * len(gts)
    n = 0
    for x1, y1, x2, y2, s, c in sorted(preds, key=lambda d: -d[4]):
        best, bi = 0.0, -1
        for i, (gc, gx1, gy1, gx2, gy2, *_) in enumerate(gts):
            if gc != c or used[i]:
                continue
            v = iou((x1, y1, x2, y2), (gx1, gy1, gx2, gy2))
            if v > best:
                best, bi = v, i
        if best >= 0.5 and bi >= 0:
            used[bi] = True
            n += 1
    return n


def components(windows, mask, stride):
    cells = defaultdict(list)
    for i, w in enumerate(windows):
        if mask[i]:
            cells[(w[1] // stride, w[0] // stride)].append(i)
    seen, comps = set(), []
    for cell in cells:
        if cell in seen:
            continue
        stack, comp = [cell], []
        seen.add(cell)
        while stack:
            cur = stack.pop()
            comp.extend(cells[cur])
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nxt = (cur[0] + dy, cur[1] + dx)
                    if nxt in cells and nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
        comps.append(comp)
    return comps


def union_boxes(windows, probs, stride, ci, cls_id):
    mask = probs[:, ci] > THR
    boxes = []
    for comp in components(windows, mask, stride):
        ws = [windows[i] for i in comp]
        boxes.append((min(w[0] for w in ws), min(w[1] for w in ws),
                      max(w[2] for w in ws), max(w[3] for w in ws),
                      float(probs[[i for i in comp], ci].mean()), cls_id))
    return boxes, [windows[i] for i, m in enumerate(mask) if m]


def raw_boxes(windows, probs, ci, cls_id):
    return [(w[0], w[1], w[2], w[3], float(probs[i, ci]), cls_id)
            for i, w in enumerate(windows) if probs[i, ci] > THR]


def eval_grids(imgs, grids):
    import numpy as np
    import torch
    import torch.nn as nn
    from PIL import Image
    from torchvision import models, transforms
    from ultralytics import YOLO
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    tiled = __import__("05_tiled_eval")

    weights = RUNS / "E5_rescue" / "model.pt"
    if not weights.exists():
        raise SystemExit(f"缺少分类器权重 {weights}")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLS_NAMES))
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval()
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    b0 = YOLO(str(RUNS / "B0" / "weights" / "best.pt"))
    dev_name = torch.cuda.get_device_name(0) if dev == "cuda" else dev

    large = {}
    t0 = time.perf_counter()
    for img in imgs:
        large[img] = [p for p in tiled.predict_full(b0, img, 640, conf=0.001)
                      if p[5] not in RESCUE]
    print(f"B0 large-class preds {time.perf_counter() - t0:.1f}s")

    for window, stride in grids:
        union_p, nms_p, gts = {}, {}, {}
        n_win = cls_hit = cls_n = raw_hit = union_hit = nms_hit = 0
        t0 = time.perf_counter()
        for k, img in enumerate(imgs):
            im = Image.open(img).convert("RGB")
            W, H = im.size
            windows = grid(W, H, window, stride)
            n_win += len(windows)
            batch = torch.stack([
                tf(im.crop(w).resize((128, 128))) for w in windows]).to(dev)
            with torch.no_grad():
                probs = torch.softmax(model(batch), 1).cpu().numpy()
            gt = load_gt(img)
            gts[img] = [(c, x1, y1, x2, y2) for c, x1, y1, x2, y2, *_ in gt]
            raw, unions = [], []
            for ci, cls_id in enumerate(RESCUE):
                raw.extend(raw_boxes(windows, probs, ci, cls_id))
                boxes, _ = union_boxes(windows, probs, stride, ci, cls_id)
                unions.extend(boxes)
                for c, x1, y1, x2, y2, *_ in gt:
                    if c != cls_id:
                        continue
                    covered = [i for i, w in enumerate(windows)
                               if iou((x1, y1, x2, y2), w) >= 0.5]
                    if not covered:
                        continue
                    cls_n += 1
                    if any(probs[i, ci] > THR for i in covered):
                        cls_hit += 1
            raw_hit += hits(raw, gt)
            union_hit += hits(unions, gt)
            kept = tiled.nms(raw, 0.5)
            nms_hit += hits(kept, gt)
            union_p[img] = tiled.nms(unions + large[img], 0.5)
            nms_p[img] = tiled.nms(kept + large[img], 0.5)
            if (k + 1) % 50 == 0:
                print(f"  {window}/{stride} {k + 1}/{len(imgs)}")
        elapsed = time.perf_counter() - t0
        write_eval(window, stride, imgs, union_p, nms_p, gts, tiled,
                   n_win, cls_hit, cls_n, raw_hit, union_hit, nms_hit,
                   elapsed, dev_name)


def write_eval(window, stride, imgs, union_p, nms_p, gts, tiled,
               n_win, cls_hit, cls_n, raw_hit, union_hit, nms_hit,
               elapsed, dev_name):
    au = tiled.ap_per_class(union_p, gts)
    an = tiled.ap_per_class(nms_p, gts)
    lines = [
        f"# E5 小滑窗 {window}/{stride}",
        "",
        f"均匀抽样 {len(imgs)} 帧，sorted_imgs[i * N // {len(imgs)}]; "
        f"分类输入 128; 阈值 {THR}; 大类=B0 conf 0.001",
        "AP50 使用修正后的 ap_per_class 包络积分。下表是检测 AP，不是几何覆盖率。",
        f"设备 {dev_name}; 窗口数 {n_win}; 耗时 {elapsed:.1f}s; "
        f"每帧 {elapsed / max(1, len(imgs)) * 1000:.0f} ms",
        f"IoU≥0.5 的真实框中，真类概率>{THR}: {cls_hit}/{cls_n}",
        f"救援类命中数 合并前 {raw_hit} / 外接框后 {union_hit} / 同类 NMS 后 {nms_hit}",
        "",
        "| 类别 | 外接框 AP50 | 同类 NMS AP50 |",
        "|---|---|---|",
    ]
    for name in NAMES:
        lines.append(f"| {name} | {au.get(name, 0):.3f} | {an.get(name, 0):.3f} |")
    path = OUT / f"report_win{window}_stride{stride}_uniform{len(imgs)}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"written: {path}")


def write_coverage(path, title, sample_note, rows, passed):
    text = ["# E5 小滑窗网格覆盖", "", title, sample_note,
            "只统计 syringe / distal / brush。",
            "IoU≥0.5 的比例是几何覆盖率，不是检测召回率。零样本类别无法评估。", ""]
    text.extend(rows)
    text.append(f"进入 GPU 的网格: {passed or '无'}")
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    print(f"written: {path}")


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    all_imgs = sorted((DATASETS / "unified_6cls" / "images" / "val").glob("*.jpg"))
    if limit <= 0 or limit >= len(all_imgs):
        imgs = all_imgs
        sample_note = f"全量验证集 {len(all_imgs)} 帧。"
    else:
        imgs = [all_imgs[i * len(all_imgs) // limit] for i in range(limit)]
        sample_note = (f"均匀抽样 {limit}/{len(all_imgs)}，"
                       f"sorted_imgs[i * {len(all_imgs)} // {limit}]，i=0..{limit - 1}。")
    OUT.mkdir(parents=True, exist_ok=True)
    full_rows, full_passed = cover(all_imgs)
    write_coverage(OUT / "coverage_full.md",
                   f"全量验证集 {len(all_imgs)} 帧。",
                   "取样方式：按文件名排序后的全部验证图。",
                   full_rows, full_passed)
    rows, passed = cover(imgs)
    write_coverage(OUT / f"coverage_uniform{len(imgs)}.md",
                   f"验证集抽样 {len(imgs)} 帧。",
                   sample_note, rows, passed)
    (OUT / "coverage_limit300.md").write_text(
        "# E5 小滑窗网格覆盖\n\n"
        "旧报告按文件名取前 300 帧，这批只有内镜头端，注射器和短毛刷为 0，"
        "不能用来判断 64 像素网格。改看 coverage_full.md 和 coverage_uniform300.md。\n",
        encoding="utf-8")
    if not passed:
        print("抽样上没有 64 像素网格能达到 IoU 0.5，停止，不上 GPU。")
        if full_passed:
            print(f"全量覆盖已通过的网格待测: {full_passed}")
        return
    eval_grids(imgs, passed)


if __name__ == "__main__":
    main()
