#!/usr/bin/env python3
"""
B1 双模型在 unified_6cls 的 val 上合并评测,和 B0 用同一张表。

大模型类别是统一 id 0–2,直接在 6 类标签上评(其余框丢掉,逐类 AP 不受影响)。
小模型类别是 0–2,对应统一 id 3–5,所以先把标签收成它认识的 id 再评。
mAP 是 6 个类 AP 的平均。AP_small 用两边的 COCO 预测对完整 6 类标注重算。
FPS 只计推理,两路时间相加。参数量按两个模型相加,与训练日志里的 parameters 一致。

用法(在 pipeline/ 下执行):
    python 02_validate_b1.py
"""
import json
import os
import shutil
import tempfile
from pathlib import Path

from PIL import Image

from utils.common import DATASETS, RUNS, install_dataset_path_fix

NAMES = ["hand", "scope_control_body", "scope_mid_section",
         "syringe", "scope_distal_end", "short_brush"]
SMALL_NAMES = NAMES[3:]
UNIFIED = DATASETS / "unified_6cls"


def per_class(metrics, names):
    box = metrics.box
    out = {}
    for i, cidx in enumerate(list(box.ap_class_index)):
        out[names[int(cidx)]] = {"map50": float(box.ap50[i]), "map": float(box.ap[i])}
    missing = [n for n in names.values() if n not in out]
    if missing:
        raise SystemExit(f"验证集没有这些类的 AP: {missing}")
    return out


def write_small_view(root: Path):
    """图片用硬链接放进新目录。软链接会被解析回 unified,标签路径就跟错了。"""
    img_dir = root / "images" / "val"
    lbl_dir = root / "labels" / "val"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for img in (UNIFIED / "images" / "val").iterdir():
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        dst = img_dir / img.name
        try:
            os.link(img, dst)
        except OSError:
            shutil.copy2(img, dst)
    for src in (UNIFIED / "labels" / "val").glob("*.txt"):
        lines = []
        for line in src.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            if cls >= 3:
                parts[0] = str(cls - 3)
                lines.append(" ".join(parts))
        (lbl_dir / src.name).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(SMALL_NAMES))
    (root / "data.yaml").write_text(
        "path: .\ntrain: images/val\nval: images/val\n"
        f"nc: 3\nnames:\n{names}\n", encoding="utf-8")
    return root / "data.yaml"


def count_params(weight):
    """训练日志里的 parameters:全部参数个数,含冻结层。"""
    from ultralytics import YOLO

    model = YOLO(str(weight))
    return int(sum(p.numel() for p in model.model.parameters()))


def evaluate(weight, data, name):
    from ultralytics import YOLO

    model = YOLO(str(weight))
    metrics = model.val(
        data=str(data), split="val", imgsz=640, batch=16, workers=8,
        save_json=True, plots=False, verbose=False,
        project=str(RUNS), name=name, exist_ok=True,
    )
    return per_class(metrics, model.names), float(metrics.speed["inference"])


def coco_ap_small(large_json, small_json):
    """两边预测拼到同一套 6 类标注上,取 COCO AP_small(area<32²)。"""
    from faster_coco_eval import COCO, COCOeval_faster

    images, annotations, id_of = [], [], {}
    ann_id = 1
    img_dir = UNIFIED / "images" / "val"
    lbl_dir = UNIFIED / "labels" / "val"
    files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for i, img in enumerate(files, start=1):
        with Image.open(img) as im:
            w, h = im.size
        id_of[img.stem] = i
        images.append({"id": i, "file_name": img.name, "width": w, "height": h})
        label = lbl_dir / f"{img.stem}.txt"
        if not label.exists():
            continue
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, bw, bh = (float(x) for x in parts[1:5])
            bw *= w
            bh *= h
            x = cx * w - bw / 2
            y = cy * h - bh / 2
            annotations.append({
                "id": ann_id, "image_id": i, "category_id": cls + 1,
                "bbox": [x, y, bw, bh], "area": bw * bh, "iscrowd": 0,
            })
            ann_id += 1
    gt = {
        "images": images, "annotations": annotations,
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(NAMES)],
    }

    def load(path, offset):
        rows = []
        for rec in json.loads(Path(path).read_text(encoding="utf-8")):
            stem = Path(rec.get("file_name") or str(rec["image_id"])).stem
            rows.append({
                "image_id": id_of[stem],
                "category_id": int(rec["category_id"]) + offset,
                "bbox": rec["bbox"],
                "score": rec["score"],
            })
        return rows

    preds = load(large_json, 0) + load(small_json, 3)
    coco = COCO(gt)
    ev = COCOeval_faster(coco, coco.loadRes(preds), iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    raw = float(ev.stats_as_dict["AP_small"])
    return raw / 100.0 if raw > 1 else raw


def main():
    install_dataset_path_fix()
    large_w = RUNS / "B1_large" / "weights" / "best.pt"
    small_w = RUNS / "B1_small" / "weights" / "best.pt"
    if not large_w.exists() or not small_w.exists():
        raise SystemExit(f"缺权重: {large_w} 或 {small_w}")

    print("=== B1_large on unified val ===")
    large, t_large = evaluate(large_w, UNIFIED / "data.yaml", "B1_large_on6")
    print("=== B1_small on unified val (labels remapped) ===")
    with tempfile.TemporaryDirectory(prefix="b1_small_view_") as tmp:
        small, t_small = evaluate(small_w, write_small_view(Path(tmp)), "B1_small_on6")

    classes = {**large, **small}
    n_large, n_small = count_params(large_w), count_params(small_w)
    summary = {
        "map50": sum(classes[n]["map50"] for n in NAMES) / len(NAMES),
        "map": sum(classes[n]["map"] for n in NAMES) / len(NAMES),
        "ap_small": coco_ap_small(RUNS / "B1_large_on6" / "predictions.json",
                                  RUNS / "B1_small_on6" / "predictions.json"),
        "fps": 1000.0 / (t_large + t_small),
        "params": {"large": n_large, "small": n_small, "total": n_large + n_small},
        "inference_ms": {"large": t_large, "small": t_small},
        "per_class_ap50": {n: classes[n]["map50"] for n in NAMES},
        "per_class_map": {n: classes[n]["map"] for n in NAMES},
    }
    out = RUNS / "B1_merged" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"写入 {out}")


if __name__ == "__main__":
    main()
