#!/usr/bin/env python3
"""C2a 数据级噪声感知(纯标准库,本机可跑):按关键帧占比过滤数据集。

从 utils/noise_aware.py 抽出,避免其顶层 ultralytics/torch 导入阻塞本地运行。
"""
import os
import shutil
from pathlib import Path


def keyframe_fraction(label_path, flags_root):
    """该标签文件对应图像的关键帧框占比;无标记/无框返回 1.0(视为可信)。"""
    split = Path(label_path).parent.name
    fp = Path(flags_root) / split / (Path(label_path).stem + ".txt")
    if not fp.exists():
        return 1.0
    flags = [l.strip() for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not flags:
        return 1.0
    return sum(1 for f in flags if f == "1") / len(flags)


def build_filtered_dataset(src, dst, flags_root, threshold=0.5, filter_splits=("train",)):
    """按关键帧占比过滤(硬链接图片 + 拷标签),并改写 data.yaml 的 path。

    ⚠️ 默认只过滤 train;val/test 必须与 B0 完全一致,否则指标不可比。
    (2026-12-18 修正:此前 val/test 也被过滤,C2a 首轮是在简单子集上评测的。)
    """
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    kept = total = 0
    for split in ("train", "val", "test"):
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        for lbl in sorted((src / "labels" / split).glob("*.txt")):
            total += 1
            frac = keyframe_fraction(lbl, flags_root) if split in filter_splits else 1.0
            if lbl.stat().st_size > 0 and frac < threshold:
                continue
            kept += 1
            img = src / "images" / split / (lbl.stem + ".jpg")
            if img.exists():
                di = dst / "images" / split / img.name
                if not di.exists():
                    try:
                        os.link(img, di)
                    except OSError:
                        shutil.copy2(img, di)
            shutil.copy2(lbl, dst / "labels" / split / lbl.name)
    yaml_txt = (src / "data.yaml").read_text(encoding="utf-8")
    yaml_txt = yaml_txt.replace(str(src.resolve()), str(dst.resolve()))
    (dst / "data.yaml").write_text(yaml_txt, encoding="utf-8")
    print(f"{dst.name}: kept {kept}/{total} images (threshold={threshold})")
    return dst


if __name__ == "__main__":
    import sys
    src, dst, flags, thr = sys.argv[1:5]
    build_filtered_dataset(src, dst, flags, float(thr))
    for s in ("train", "val", "test"):
        print(f"  {s}: {len(list((Path(dst) / 'images' / s).glob('*.jpg')))}")
