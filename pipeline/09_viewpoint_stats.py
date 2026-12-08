#!/usr/bin/env python3
"""
跨视角样本量统计 + 视角分组评测(论文 discussion 素材)。

视角标签只在 test 基准轨(tag_metadata.json:cam1×16 / cam2×25)有,
train/val 无 —— 因此跨视角实验定位为"分析"而非"训练":
  (1) 样本量统计(本机可跑,纯标准库):各视角的帧数/逐类框数;
  (2) 视角分组 AP(卡上跑):最终模型在 cam1/cam2 子集分别算 AP@0.5,看掉点。

用法(pipeline/ 下):
    python 09_viewpoint_stats.py                    # (1) 样本量统计
    python 09_viewpoint_stats.py runs/B0/weights/best.pt   # (2) 加视角分组 AP
输出:runs/viewpoint/<模型>/report.md
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from utils.common import DATASETS, REPO_ROOT, RUNS

NAMES = ["hand", "scope_control_body", "scope_mid_section",
         "syringe", "scope_distal_end", "short_brush"]
META = DATASETS / "tag_metadata.json"


def load_viewpoint():
    """{视频8位前缀: cam} 与 {LS task id: cam}(test 基准轨)。"""
    by_prefix, by_task = {}, {}
    if META.exists():
        d = json.loads(META.read_text(encoding="utf-8"))
        for t in d.get("tasks", []):
            cam = t.get("viewpoint")
            if not cam:
                continue
            by_prefix[t["video"].split("-")[0]] = cam
            by_task[t["task_id"]] = cam
    return by_prefix, by_task


def frame_view(stem):
    """帧文件名 → 视角(tNN 走 task id,cli 走视频前缀)。"""
    if stem.startswith("t") and stem.split("_", 1)[0][1:].isdigit():
        return by_task.get(int(stem.split("_", 1)[0][1:]))
    return by_prefix.get(stem.split("-")[0].split("_", 1)[-1])


def stats_only():
    import re
    counts = {"cam1": defaultdict(int), "cam2": defaultdict(int)}
    frames = {"cam1": 0, "cam2": 0, "unknown": 0}
    boxes = {"cam1": 0, "cam2": 0}
    for lbl in sorted((DATASETS / "unified_6cls" / "labels" / "test").glob("*.txt")):
        cam = frame_view(lbl.stem)
        if cam not in counts:
            frames["unknown"] += 1
            continue
        frames[cam] += 1
        for line in lbl.read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) >= 5:
                counts[cam][NAMES[int(p[0])]] += 1
                boxes[cam] += 1
    lines = ["# 跨视角样本量(test 基准轨)", "",
             f"| 视角 | 帧 | 框 | " + " | ".join(NAMES) + " |",
             "|" + "---|" * (len(NAMES) + 3)]
    for cam in ("cam1", "cam2"):
        lines.append(f"| {cam} | {frames[cam]} | {boxes[cam]} | " +
                     " | ".join(str(counts[cam][n]) for n in NAMES) + " |")
    lines.append(f"| 未标记 | {frames['unknown']} | - | " + " | ".join("-" for _ in NAMES) + " |")
    lines += ["", "结论:视角仅 test 轨有标签 → 跨视角只能做"
              "“最终模型 cam1 vs cam2 子集 AP 差异”分析,不能做视角条件训练。"]
    out = RUNS / "viewpoint"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out / 'sample_stats.md'}")


def viewpoint_ap(weights):
    from ultralytics import YOLO
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from importlib import import_module
    tiled = import_module("05_tiled_eval")           # 复用其 ap_per_class / load_gt / iou
    model = YOLO(weights)
    groups = {"cam1": {}, "cam2": {}}
    gts = {"cam1": {}, "cam2": {}}
    imgs = sorted((DATASETS / "unified_6cls" / "images" / "test").glob("*.jpg"))
    for img in imgs:
        cam = frame_view(img.stem)
        if cam not in groups:
            continue
        r = model.predict(str(img), verbose=False)[0]
        groups[cam][img] = [(float(b.xyxy[0][0]), float(b.xyxy[0][1]), float(b.xyxy[0][2]),
                             float(b.xyxy[0][3]), float(b.conf), int(b.cls)) for b in r.boxes]
        gts[cam][img] = tiled.load_gt(img)
    exp = Path(weights).parent.parent.name
    out = RUNS / "viewpoint" / exp
    out.mkdir(parents=True, exist_ok=True)
    lines = [f"# 跨视角 AP 差异 · {exp}", "",
             "| 视角 | " + " | ".join(NAMES) + " | mAP50 |", "|" + "---|" * (len(NAMES) + 2)]
    for cam in ("cam1", "cam2"):
        aps = tiled.ap_per_class(groups[cam], gts[cam])
        m = sum(aps.values()) / max(1, len(aps))
        lines.append(f"| {cam} | " + " | ".join(f"{aps.get(n, 0):.3f}" for n in NAMES) +
                     f" | {m:.3f} |")
    lines += ["", "读法:cam1(操作者左前) vs cam2(右前)的 AP 差即视角域偏移量,"
              "量化同一模型在不同监控机位下的鲁棒性。"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out / 'report.md'}")


by_prefix, by_task = load_viewpoint()


def main():
    if len(sys.argv) > 1:
        viewpoint_ap(sys.argv[1])
    else:
        stats_only()


if __name__ == "__main__":
    main()
