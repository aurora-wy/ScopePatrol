#!/usr/bin/env python3
"""
A3:copy-paste 稀有类增强(数据级,本机可跑)。

设计(与噪声感知联动):
  - 粘贴源只用【关键帧验证过的框】(keyflags=1,坐标来自人工标注,无插值噪声)
  - 目标图:train 里不含稀有类的帧(让纯背景帧也见到稀有类)
  - 粘贴位置随机、与现有 GT IoU<0.2;贴后把框并入标签
  - 输出 unified_6cls_cp:全量复制(像素被改,不能硬链接)+ 增强副本
    原帧保留(计数不变),额外生成 n_aug 张增强帧

用法:
    python 11_paste_aug.py          # 生成 cleansight-yolo/unified_6cls_cp
    python 01_train.py unified_6cls_cp --exp A3
"""
import random
import shutil
import sys
from pathlib import Path

from utils.common import DATASETS

RESCUE = {3: "syringe", 4: "scope_distal_end", 5: "short_brush"}
SRC = DATASETS / "unified_6cls"
FLAGS = DATASETS / "keyflags"
OUT = DATASETS / "unified_6cls_cp"
PASTE_PER_IMG = 2          # 每张增强图贴 2 个稀有类实例
N_AUG = 8000               # 增强帧数量(额外于原集)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def collect_keyframe_crops():
    """{class_id: [(img_path, x1,y1,x2,y2 px)]} —— 仅 keyflags=1 的框。"""
    from PIL import Image
    crops = {c: [] for c in RESCUE}
    for split in ("train",):
        lbls = SRC / "labels" / split
        flgs = FLAGS / split
        imgs = SRC / "images" / split
        for lbl in sorted(lbls.glob("*.txt")):
            flag_file = flgs / (lbl.stem + ".txt")
            if not flag_file.exists():
                continue
            flags = flag_file.read_text(encoding="utf-8").splitlines()
            lines = [l for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()]
            if len(flags) != len(lines):
                continue
            img = imgs / (lbl.stem + ".jpg")
            if not img.exists():
                continue
            with Image.open(img) as im:
                W, H = im.size
            for line, flag in zip(lines, flags):
                if flag.strip() != "1":
                    continue
                p = line.split()
                c = int(p[0])
                if c not in RESCUE:
                    continue
                cx, cy, w, h = (float(v) for v in p[1:5])
                box = (max(0, (cx - w / 2) * W), max(0, (cy - h / 2) * H),
                       min(W, (cx + w / 2) * W), min(H, (cy + h / 2) * H))
                if box[2] - box[0] > 6 and box[3] - box[1] > 6:
                    crops[c].append((img, box))
    return crops


def main():
    from PIL import Image
    rng = random.Random(2026)
    if OUT.exists():
        shutil.rmtree(OUT)
    crops = collect_keyframe_crops()
    print("关键帧粘贴源:", {RESCUE[c]: len(v) for c, v in crops.items()})
    pool = {c: v for c, v in crops.items() if v}
    if not pool:
        raise SystemExit("没有可用的关键帧粘贴源,先跑 03_build_keyflags.py")

    # 1) 原集全量复制(增强集包含原数据,保证不丢样本)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in sorted((SRC / "images" / split).glob("*.jpg")):
            shutil.copy2(img, OUT / "images" / split / img.name)
        for lbl in sorted((SRC / "labels" / split).glob("*.txt")):
            shutil.copy2(lbl, OUT / "labels" / split / lbl.name)

    # 2) 生成增强帧:目标 = train 中不含稀有类的帧
    train_imgs = sorted((SRC / "images" / "train").glob("*.jpg"))
    targets = []
    for img in train_imgs:
        lbl = SRC / "labels" / "train" / (img.stem + ".txt")
        txt = lbl.read_text(encoding="utf-8") if lbl.exists() else ""
        has_rescue = any(int(l.split()[0]) in RESCUE for l in txt.splitlines() if l.strip())
        if not has_rescue:
            targets.append((img, txt))
    rng.shuffle(targets)
    targets = targets[:N_AUG]
    print(f"增强帧:{len(targets)} 张,每张贴 {PASTE_PER_IMG} 个实例")

    made = 0
    for k, (img, txt) in enumerate(targets):
        im = Image.open(img).convert("RGB")
        W, H = im.size
        gts = []
        for line in txt.splitlines():
            if not line.strip():
                continue
            p = line.split()
            cx, cy, w, h = (float(v) for v in p[1:5])
            gts.append(((cx - w / 2) * W, (cy - h / 2) * H,
                        (cx + w / 2) * W, (cy + h / 2) * H))
        new_lines = [l for l in txt.splitlines() if l.strip()]
        for _ in range(PASTE_PER_IMG):
            c = rng.choice(list(pool))               # 类均匀采样:稀有类不被源数量淹没
            src_img, (sx1, sy1, sx2, sy2) = rng.choice(pool[c])
            patch = Image.open(src_img).convert("RGB").crop((sx1, sy1, sx2, sy2))
            pw, ph = patch.size
            # 尺度抖动 0.7~1.3,位置随机,不压现有 GT(IoU<0.2)
            for _try in range(20):
                s = rng.uniform(0.7, 1.3)
                npw, nph = int(pw * s), int(ph * s)
                x0 = rng.uniform(0, max(1, W - npw - 1))
                y0 = rng.uniform(0, max(1, H - nph - 1))
                box = (x0, y0, x0 + npw, y0 + nph)
                if all(iou(box, g) < 0.2 for g in gts):
                    break
            else:
                continue
            patch = patch.resize((max(2, npw), max(2, nph)))
            im.paste(patch, (int(x0), int(y0)))
            gts.append(box)
            cx, cy = (box[0] + box[2]) / 2 / W, (box[1] + box[3]) / 2 / H
            new_lines.append("%d %.6f %.6f %.6f %.6f" % (c, cx, cy, npw / W, nph / H))
            made += 1
        name = "cp_" + img.stem
        im.save(OUT / "images" / "train" / (name + ".jpg"), quality=92)
        (OUT / "labels" / "train" / (name + ".txt")).write_text(
            "\n".join(new_lines) + "\n", encoding="utf-8")
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{len(targets)}")

    yaml_txt = (SRC / "data.yaml").read_text(encoding="utf-8")
    yaml_txt = yaml_txt.replace(str(SRC.resolve()), str(OUT.resolve()))
    (OUT / "data.yaml").write_text(yaml_txt, encoding="utf-8")
    print(f"完成:{OUT}  额外增强帧 {len(targets)} 张 / 粘贴实例 {made} 个")


if __name__ == "__main__":
    main()
