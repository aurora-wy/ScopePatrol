#!/usr/bin/env python3
"""六类检测画廊、混淆矩阵和按 GT 相对面积统计的召回率。默认处理整个验证集。

在 pipeline/ 下使用权重或 02_validate.py 保存的预测：
    python 06_visualize.py runs/B0/weights/best.pt unified_6cls
    python 06_visualize.py runs/E1_val/predictions.json unified_6cls
"""
import argparse
import csv
import hashlib
import json
import math
import warnings
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from utils.common import DATASETS, RUNS

NAMES = ["hand", "scope_control_body", "scope_mid_section",
         "syringe", "scope_distal_end", "short_brush"]
BINS = ("<0.2%", "0.2-0.5%", "0.5-2%", "≥2%")
EDGES = (0.002, 0.005, 0.02)


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(label, width, height):
    """统一数据集的空标签文件代表背景。缺少文件或标注损坏时停止统计。"""
    out = []
    for line in label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cls, cx, cy, w, h = line.split()
        c = int(cls)
        cx, cy, w, h = map(float, (cx, cy, w, h))
        if not (c in range(len(NAMES)) and 0 <= cx <= 1 and 0 <= cy <= 1
                and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"无效标注 {label}: {line}")
        out.append((c, (cx - w / 2) * width, (cy - h / 2) * height,
                    (cx + w / 2) * width, (cy + h / 2) * height))
    return out


def draw_boxes(img, gts, preds, dst):
    im = Image.open(img).convert("RGB")
    d = ImageDraw.Draw(im)
    for c, x1, y1, x2, y2 in gts:
        d.rectangle([x1, y1, x2, y2], outline=(0, 200, 0), width=3)
        d.text((x1 + 2, y1 + 2), NAMES[c], fill=(0, 200, 0))
    for x1, y1, x2, y2, s, c in preds:
        d.rectangle([x1, y1, x2, y2], outline=(230, 0, 0), width=2)
        d.text((x1 + 2, y2 - 10), f"{NAMES[c]} {s:.2f}", fill=(230, 0, 0))
    im.save(dst)


def match(gts, preds, width, height, thr=0.5):
    """预测按置信度降序一对一匹配同类 GT，再将剩余跨类匹配记入混淆矩阵。"""
    conf = defaultdict(Counter)
    assigned, used, correct = set(), set(), set()
    ordered = sorted(enumerate(preds), key=lambda item: -item[1][4])
    for same_class in (True, False):
        for j, pred in ordered:
            if j in used:
                continue
            pc = pred[5]
            overlap, i = max(
                ((_iou(gt[1:], pred[:4]), i) for i, gt in enumerate(gts)
                 if i not in assigned and (gt[0] == pc) == same_class),
                default=(0, -1))
            if i < 0 or overlap < thr:
                continue
            assigned.add(i)
            used.add(j)
            conf[gts[i][0]][pc] += 1
            if same_class:
                correct.add(i)

    counts = dict.fromkeys(BINS, 0)
    hits = dict.fromkeys(BINS, 0)
    for i, (c, x1, y1, x2, y2) in enumerate(gts):
        if i not in assigned:
            conf[c]["miss"] += 1
        area = (x2 - x1) * (y2 - y1) / (width * height)
        # 转换像素坐标时的浮点误差不应改变恰好落在边界上的框。
        bucket = BINS[bisect_right(EDGES, round(area, 12))]
        counts[bucket] += 1
        hits[bucket] += int(i in correct)
    for j, pred in enumerate(preds):
        if j not in used:
            conf["background"][pred[5]] += 1
    return conf, (counts, hits)


def validate_classes(path):
    """按类别 ID 校验 YOLO 的列表或映射，不依赖 YAML 键的书写顺序。"""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "names" not in data:
        raise ValueError(f"{path} 缺少类别映射 names")
    names = data["names"]
    if isinstance(names, dict):
        # 兼容整数 ID 和带引号的数字 ID，拒绝缺号和重复映射。
        if len(names) != len(NAMES) or any(type(k) not in (int, str) for k in names):
            raise ValueError(f"{path} 类别数量或 ID 不符合 unified_6cls")
        names = [names.get(i, names.get(str(i))) for i in range(len(NAMES))]
    if data.get("nc", len(NAMES)) != len(NAMES) or names != NAMES:
        raise ValueError(f"{path} 类别数量或顺序不符合 unified_6cls，按 ID 应为 {NAMES}，实际为 {names}")


def load_predictions(path, images, *, allow_empty=False):
    """读取本项目 val JSON 中的原图像素 xywh 和从 1 开始的类别 ID。"""
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path} 预测 JSON 顶层必须是数组")
    if not rows:
        if not allow_empty:
            raise ValueError(f"{path} 为 []，确认推理已完成且零检出后可加 --allow-empty-predictions")
        warnings.warn(f"{path} 为 []，按全程零检出统计，所有真实框计为 miss", stacklevel=2)
    by_name = defaultdict(list)
    names = {img.name for img in images}
    for index, row in enumerate(rows, 1):
        if (not isinstance(row, dict) or not (row.get("file_name") or "image_id" in row)
                or type(row.get("category_id")) is not int
                or not isinstance(row.get("bbox"), list) or len(row["bbox"]) != 4
                or not all(type(v) in (int, float) and math.isfinite(v)
                           for v in [*row["bbox"], row.get("score")])):
            raise ValueError(f"{path} 第 {index} 条预测结构或数值无效")
        name = row.get("file_name") or f"{row['image_id']}.jpg"
        c = row["category_id"] - 1
        if not isinstance(name, str) or name not in names or c not in range(len(NAMES)):
            raise ValueError(f"预测与数据集不匹配: {name}, category_id={c + 1}")
        x, y, w, h = row["bbox"]
        by_name[name].append((x, y, x + w, y + h, row["score"], c))
    return by_name


def select_images(images, limit):
    """限制数量时按文件名顺序等距取样，保证两个实验选取相同帧。"""
    if 0 < limit < len(images):
        return [images[i * len(images) // limit] for i in range(limit)]
    return images


def write_reports(out, info, matrix, counts, hits):
    columns = list(range(len(NAMES))) + ["miss"]
    lines = ["# 混淆矩阵", "", info, "",
             "行是真实类别，列是预测类别。background 行统计多余预测，miss 列统计未匹配标注。", "",
             "| GT vs Pred | " + " | ".join(NAMES + ["miss"]) + " |",
             "|" + "---|" * (len(columns) + 1)]
    for g, name in [*enumerate(NAMES), ("background", "background")]:
        lines.append(f"| {name} | " + " | ".join(str(matrix[g][k]) for k in columns) + " |")
    (out / "confusion.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = ["# 按真实框面积占比统计召回率", "", info, "",
             "区间左闭右开。仅同类匹配计为命中，每个标注和预测最多匹配一次。", "",
             "| 桶 | GT 数 | 命中 | 召回 |", "|---|---|---|---|"]
    for k in BINS:
        n, h = counts[k], hits[k]
        rate = f"{h / n:.1%}" if n else "-"
        lines.append(f"| {k} | {n} | {h} | {rate} |")
    (out / "scale_recall.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="runs/<exp>/weights/best.pt 或 runs/<exp>_val/predictions.json")
    ap.add_argument("group")
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--limit", type=int, default=0, help="0 表示全量，正数用于等距抽样预览")
    ap.add_argument("--conf", type=float, default=0.25, help="最低预测置信度")
    ap.add_argument("--iou", type=float, default=0.5, help="匹配 GT 的最低 IoU")
    ap.add_argument("--allow-empty-predictions", action="store_true",
                    help="仅在确认离线推理完成且全程零检出时，允许预测 JSON 为 []")
    args = ap.parse_args(argv)
    if args.limit < 0 or not 0 < args.iou <= 1 or not 0 <= args.conf <= 1:
        ap.error("要求 limit ≥ 0，0 < iou ≤ 1，0 ≤ conf ≤ 1")
    root = DATASETS / args.group
    try:
        validate_classes(root / "data.yaml")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        ap.error(str(exc))
    images = sorted((root / "images" / args.split).glob("*.jpg"))
    if not images:
        ap.error(f"找不到图片: {root / 'images' / args.split}")
    selected = select_images(images, args.limit)
    source = args.source
    if source.suffix == ".json":
        if args.split != "val" or not source.parent.name.endswith("_val"):
            ap.error("离线预测请使用 runs/<exp>_val/predictions.json 和 val 划分")
        exp = source.parent.name[:-4]
        cached = load_predictions(source, images, allow_empty=args.allow_empty_predictions)
        missing = sum(img.name not in cached for img in selected)
        mode = f"val JSON（{missing} 帧无记录，按无预测计）"
    else:
        if args.allow_empty_predictions:
            ap.error("--allow-empty-predictions 仅适用于离线预测 JSON")
        from ultralytics import YOLO
        exp = source.parent.parent.name
        model = YOLO(str(source))
        if [model.names[k] for k in range(len(model.names))] != NAMES:
            ap.error("权重类别顺序与 unified_6cls 不符")
        cached = None
        mode = "predict 640"

    if not exp or exp in {".", ".."}:
        ap.error("无法识别实验名，请使用 runs/<exp>/weights/best.pt 或 runs/<exp>_val/predictions.json")
    out = RUNS / exp / "vis"
    if len(selected) < len(images) or args.split != "val":
        out = out / f"{args.split}-{len(selected)}"
    if (args.conf, args.iou) != (0.25, 0.5):
        out = out / f"conf-{args.conf}-iou-{args.iou}"
    matrix = defaultdict(Counter)
    counts, hits = Counter(), Counter()
    examples = defaultdict(list)
    fingerprint = hashlib.sha256()
    for i, img in enumerate(selected, 1):
        with Image.open(img) as im:
            width, height = im.size
        gts = load_gt(root / "labels" / args.split / (img.stem + ".txt"), width, height)
        fingerprint.update(f"{img.name} {width} {height} {gts}\n".encode())
        if cached is None:
            result = model.predict(str(img), verbose=False, imgsz=640, conf=args.conf, iou=0.7)[0]
            preds = [(float(b.xyxy[0][0]), float(b.xyxy[0][1]), float(b.xyxy[0][2]),
                      float(b.xyxy[0][3]), float(b.conf), int(b.cls)) for b in result.boxes]
        else:
            preds = cached.get(img.name, [])
        preds = [p for p in preds if p[4] >= args.conf]
        conf, (bk, ht) = match(gts, preds, width, height, args.iou)
        for c, row in conf.items():
            matrix[c].update(row)
        counts.update(bk)
        hits.update(ht)
        for c, n in Counter(g[0] for g in gts).items():
            group_preds = [p for p in preds if p[5] == c]
            f1 = 2 * conf[c][c] / (n + len(group_preds))
            highest = max((p[4] for p in group_preds), default=0)
            examples[c].append((f1, highest, img, group_preds, [g for g in gts if g[0] == c]))
        if i % 100 == 0:
            print(f"  {i}/{len(selected)}")

    gallery = out / "gallery"
    gallery.mkdir(parents=True, exist_ok=True)
    with (gallery / "frames.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "selection", "source", "F1"])
        for c, items in sorted(examples.items()):
            items.sort(key=lambda item: (-item[0], -item[1], item[2].name))
            for tag, (score, _, img, preds, gts) in (("best", items[0]), ("worst", items[-1])):
                draw_boxes(img, gts, preds, gallery / f"{NAMES[c]}_{tag}.jpg")
                writer.writerow([NAMES[c], tag, img.name, score])

    info = (f"{exp} · {args.group}/{args.split} · {len(selected)}/{len(images)} 帧 · "
            f"{mode} · conf ≥ {args.conf:g} · IoU ≥ {args.iou:g} · "
            f"帧与标注指纹 {fingerprint.hexdigest()[:16]}")
    write_reports(out, info, matrix, counts, hits)
    print(f"{info}\nwritten: {out} (confusion.md / scale_recall.md / gallery/)")


if __name__ == "__main__":
    main()
