#!/usr/bin/env python3
"""
FPN 层级统计(论文 Fig.1 / §3 证据图):量化"大目标淹没小目标"。

  (1) GT 侧(无权重也能跑):逐类框尺寸(px @ imgsz)分桶到 FPN 层
      (P2=4,P3=8,P4=16,P5=32 stride)。
  (2) 预测侧(给权重后在卡上跑):逐类预测框同样分桶,与 GT 对照,
      展示小目标在 P2/P3 层的缺失(普通 yolo11 无 P2 层)。

用法(pipeline/ 下):
    python 04_fpn_stats.py unified_6cls                              # 仅 GT 侧
    python 04_fpn_stats.py unified_6cls runs/B0/weights/best.pt     # + 预测侧
输出:runs/fpn_stats/<组>/stats.md + level_counts.csv
"""
import sys
from collections import defaultdict
from pathlib import Path

from utils.common import DATASETS, load_config

NAMES = ["hand", "scope_control_body", "scope_mid_section",
         "syringe", "scope_distal_end", "short_brush"]
LEVELS = {"P2": 4, "P3": 8, "P4": 16, "P5": 32}
OUT = Path(__file__).resolve().parent / "runs" / "fpn_stats"


def bucket(w_px, h_px):
    """目标边长(sqrt 面积)与各层感受野的经验匹配。"""
    s = (w_px * h_px) ** 0.5
    if s < 16:
        return "P2"
    if s < 48:
        return "P3"
    if s < 128:
        return "P4"
    return "P5"


def gt_stats(group, imgsz):
    per_cls = defaultdict(lambda: defaultdict(int))     # 类 -> 层 -> 框数
    sizes = defaultdict(list)                           # 类 -> 边长列表
    for split in ("train", "val"):
        d = DATASETS / group / "labels" / split
        if not d.exists():
            continue
        for lbl in sorted(d.glob("*.txt")):
            for line in lbl.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                c = NAMES[int(p[0])]
                w, h = float(p[3]) * imgsz, float(p[4]) * imgsz
                per_cls[c][bucket(w, h)] += 1
                if len(sizes[c]) < 6000:
                    sizes[c].append((w * h) ** 0.5)
    return per_cls, sizes


def pred_stats(group, weights, imgsz, limit=800):
    """在 val 前若干张上推理,预测框同样分桶;返回 (per_cls, n_imgs)。"""
    from ultralytics import YOLO
    model = YOLO(weights)
    imgs = sorted((DATASETS / group / "images" / "val").glob("*.jpg"))[:limit]
    per_cls = defaultdict(lambda: defaultdict(int))
    for r in model.predict([str(i) for i in imgs], imgsz=imgsz, verbose=False):
        for b in r.boxes:
            c = NAMES[int(b.cls)]
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
            w = (x2 - x1) / r.orig_shape[1] * imgsz
            h = (y2 - y1) / r.orig_shape[0] * imgsz
            per_cls[c][bucket(w, h)] += 1
    return per_cls, len(imgs)


def render(rows, title):
    lines = [f"## {title}", "",
             "| 类别 | " + " | ".join(LEVELS) + " | 合计 |",
             "|" + "---|" * (len(LEVELS) + 2)]
    csv = ["class," + ",".join(LEVELS) + ",total"]
    for c in NAMES:
        row = rows[c]
        total = sum(row.values())
        lines.append(f"| {c} | " + " | ".join(str(row[l]) for l in LEVELS) + f" | {total} |")
        csv.append(f"{c}," + ",".join(str(row[l]) for l in LEVELS) + f",{total}")
    return lines, csv


def main():
    group = sys.argv[1] if len(sys.argv) > 1 else "unified_6cls"
    weights = sys.argv[2] if len(sys.argv) > 2 else None
    imgsz = load_config().get("train", {}).get("imgsz", 640)
    per_cls, sizes = gt_stats(group, imgsz)

    out_dir = OUT / group
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# FPN 层级统计 · {group}  (imgsz={imgsz})", ""]
    g_lines, csv = render(per_cls, "GT 框的层级分布(本该在哪一层)")
    lines += g_lines
    (out_dir / "level_counts.csv").write_text("\n".join(csv), encoding="utf-8")

    lines += ["", "各类 GT 目标边长(px)分位数:", ""]
    for c in NAMES:
        s = sorted(sizes[c])
        if s:
            q = lambda p: s[int(p * (len(s) - 1))]
            lines.append(f"- {c}: P10={q(0.1):.0f}  P50={q(0.5):.0f}  P90={q(0.9):.0f}")

    if weights:
        pred, n = pred_stats(group, weights, imgsz)
        p_lines, _ = render(pred, f"预测框的层级分布(val 前 {n} 张)")
        lines += [""] + p_lines
        lines += ["", "对照读法:GT 在 P2 桶多、预测在 P2 桶接近 0 => 小目标在深层被丢弃,",
                  "这是 E1(加 P2 头)/ D(解耦小目标头)的直接动机。"]

    (out_dir / "stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out_dir}")


if __name__ == "__main__":
    main()
