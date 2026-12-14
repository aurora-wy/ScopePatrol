"""COCO 小目标 AP，在原图像素坐标下评估 YOLO 标签与预测。"""
from pathlib import Path


def coco_ap_small(image_labels, names, prediction_sources):
    """输入图片和标签路径对，以及若干 (COCO 预测, 类别偏移) 数据源。"""
    from faster_coco_eval import COCO, COCOeval_faster
    from PIL import Image

    images, annotations = [], []
    ids_by_name, ids_by_stem = {}, {}
    for image_id, (image, label) in enumerate(image_labels, start=1):
        image, label = Path(image), Path(label)
        with Image.open(image) as source:
            width, height = source.size
        images.append({"id": image_id, "file_name": image.name, "width": width, "height": height})
        ids_by_name[image.name] = image_id
        stem = str(int(image.stem)) if image.stem.isdecimal() else image.stem
        ids_by_stem[stem] = image_id
        if not label.exists():
            continue
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            bw *= width
            bh *= height
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": int(parts[0]) + 1,
                "bbox": [cx * width - bw / 2, cy * height - bh / 2, bw, bh],
                "area": bw * bh,
                "iscrowd": 0,
            })

    if not any(box["area"] <= 32 ** 2 for box in annotations):
        return None
    predictions = []
    for records, class_offset in prediction_sources:
        for record in records:
            filename = record.get("file_name")
            image_id = ids_by_name[Path(filename).name] if filename else ids_by_stem[str(record["image_id"])]
            predictions.append({
                "image_id": image_id,
                "category_id": int(record["category_id"]) + class_offset,
                "bbox": record["bbox"],
                "score": record["score"],
            })
    if not predictions:
        return 0.0

    gt = COCO({
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i, "name": name} for i, name in enumerate(names, start=1)],
    })
    evaluation = COCOeval_faster(gt, gt.loadRes(predictions), iouType="bbox")
    evaluation.evaluate()
    evaluation.accumulate()
    evaluation.summarize()
    ap = float(evaluation.stats_as_dict["AP_small"])
    return ap / 100.0 if ap > 1 else ap
