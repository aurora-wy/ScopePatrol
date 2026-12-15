#!/usr/bin/env python3
"""
E5/R1:两阶段 ROI 分类救援(架构实验,借鉴曦源 roi_classification 生产路线并推进到出框)。

动机:B0 单阶段在小类崩塌(short_brush AP 0.006 / distal recall 0.082);
曦源生产对 P/R<0.3 的类改走"GT 框裁 ROI + 分类骨干"融合,但只做存在性判断。
本实验把该路线做成可出框、可算 AP 的完整第二阶段,与 B0 同表对比:

  阶段1(复用 B0): 大目标类 hand/ctrl/mid 由 YOLO 负责(它擅长:AP 0.42~0.80)
  阶段2(本脚本): 救援类 syringe/distal/brush —— 密集滑窗裁片 -> ResNet18 分类
                   -> 同类正窗口 8 连通聚类 -> 窗口并集 = 预测框

用法(pipeline/ 下):
  python 10_roi_rescue.py build                       # 本机可跑:生成训练裁片
  python 10_roi_rescue.py train runs/E5_rescue        # GPU:训练 ResNet18(~15 min)
  python 10_roi_rescue.py eval runs/E5_rescue .../B0/weights/best.pt  # GPU:滑窗推理+合并评测
输出:runs/E5_rescue/{crops/,model.pt,report.md}
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from utils.common import DATASETS, RUNS

NAMES = ["hand", "scope_control_body", "scope_mid_section",
         "syringe", "scope_distal_end", "short_brush"]
RESCUE = [3, 4, 5]                       # syringe, scope_distal_end, short_brush
RESCUE_NAMES = {3: "syringe", 4: "scope_distal_end", 5: "short_brush"}
UNIFIED = DATASETS / "unified_6cls"
CROP_SIZE = 128
WINDOW = 192                             # 推理滑窗边长(原图像素)
STRIDE = 64
CTX = 1.6                                # 训练裁片上下文倍数
JITTER = 0.3                             # 训练裁片中心/尺度抖动(适配滑窗的非居中目标)
NEG_PER_IMG = 2


def load_gt(img_path):
    lbl = (img_path.parents[2] / "labels" / img_path.parent.name /
           (img_path.stem + ".txt"))
    out = []
    if lbl.exists():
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


def iou_box(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# ------------------------------------------------------------------ build
def build(out_dir):
    import shutil
    from PIL import Image
    rng = random.Random(1337)
    counts = defaultdict(int)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        imgs = sorted((UNIFIED / "images" / split).glob("*.jpg"))
        for k, img in enumerate(imgs):
            gts = [g for g in load_gt(img) if g[0] in RESCUE]
            im = Image.open(img).convert("RGB")
            W, H = im.size
            stem = img.stem
            for gi, (c, x1, y1, x2, y2) in enumerate(gts):
                bw, bh = max(4, x2 - x1), max(4, y2 - y1)
                s = CTX * (1 + rng.uniform(0, JITTER))
                cw, ch = max(16, bw * s), max(16, bh * s)
                cx, cy = (x1 + x2) / 2 + rng.uniform(-1, 1) * JITTER * bw, \
                         (y1 + y2) / 2 + rng.uniform(-1, 1) * JITTER * bh
                box = (max(0, cx - cw / 2), max(0, cy - ch / 2),
                       min(W, cx + cw / 2), min(H, cy + ch / 2))
                crop = im.crop(box).resize((CROP_SIZE, CROP_SIZE))
                # 存正样本:类别目录
                d = out_dir / split / RESCUE_NAMES[c]
                d.mkdir(exist_ok=True)
                crop.save(d / f"{stem}_{gi}.jpg", quality=90)
                counts[(split, RESCUE_NAMES[c])] += 1
            for _ in range(NEG_PER_IMG):
                while True:
                    x0 = rng.uniform(0, max(1, W - WINDOW))
                    y0 = rng.uniform(0, max(1, H - WINDOW))
                    win = (x0, y0, x0 + WINDOW, y0 + WINDOW)
                    if all(iou_box(win, g[1:]) < 0.1 for g in gts):
                        break
                d = out_dir / split / "background"
                d.mkdir(exist_ok=True)
                im.crop(win).resize((CROP_SIZE, CROP_SIZE)).save(
                    d / f"{stem}_n{k}_neg.jpg", quality=90)
                counts[(split, "background")] += 1
            if (k + 1) % 2000 == 0:
                print(f"  {split}: {k + 1}/{len(imgs)}")
    (out_dir / "counts.json").write_text(
        json.dumps({f"{a}|{b}": n for (a, b), n in sorted(counts.items())}, indent=1),
        encoding="utf-8")
    print("裁片统计:", dict(counts))


# ------------------------------------------------------------------ train
def train(out_dir, epochs=5):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import datasets, models, transforms

    tf = {
        "train": transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
        "val": transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])}
    cls_names = ["syringe", "scope_distal_end", "short_brush", "background"]
    dsets = {s: datasets.ImageFolder(str(out_dir / s), transform=tf[s])
             for s in ("train", "val")}
    dsets["train"].classes = cls_names
    dsets["val"].classes = cls_names
    # ImageFolder 按目录名排序: background, scope_distal_end, short_brush, syringe
    order = ["background", "scope_distal_end", "short_brush", "syringe"]
    remap = {order.index(n): cls_names.index(n) for n in order}
    dsets["train"].target_transform = lambda y: remap[y]
    dsets["val"].target_transform = lambda y: remap[y]
    dl = DataLoader(dsets["train"], batch_size=64, shuffle=True,
                    num_workers=4, pin_memory=True)
    dvl = DataLoader(dsets["val"], batch_size=128, num_workers=4)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(cls_names))
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    best = 0.0
    for ep in range(epochs):
        model.train()
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
        model.eval()
        ok = n = 0
        per_cls = defaultdict(lambda: [0, 0])        # 类 -> [正确, 总数]
        with torch.no_grad():
            for x, y in dvl:
                pred = model(x.to(dev)).argmax(1).cpu()
                ok += (pred == y).sum().item()
                n += len(y)
                for p_, y_ in zip(pred.tolist(), y.tolist()):
                    per_cls[y_][1] += 1
                    per_cls[y_][0] += int(p_ == y_)
        acc = ok / max(1, n)
        per = "  ".join(f"{cls_names[c]} {v[0] / max(1, v[1]):.2f}" for c, v in sorted(per_cls.items()))
        print(f"epoch {ep + 1}: val acc {acc:.3f} | per-class: {per}")
        # 若救援类召回接近 0 而总体 acc 高 => 分类器塌缩到背景,需类加权
        if acc > best:
            best = acc
            torch.save(model.state_dict(), out_dir / "model.pt")
    print(f"best val acc {best:.3f} -> {out_dir / 'model.pt'}")


# ------------------------------------------------------------------ eval
def eval_rescue(out_dir, b0_weights, limit=0, thr=0.6):
    import numpy as np
    import torch
    import torch.nn as nn
    from PIL import Image
    from torchvision import models, transforms
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    tiled = __import__("05_tiled_eval")

    cls_names = ["syringe", "scope_distal_end", "short_brush", "background"]
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(cls_names))
    model.load_state_dict(torch.load(out_dir / "model.pt", map_location="cpu"))
    model.eval()
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)

    from ultralytics import YOLO
    b0 = YOLO(b0_weights)
    imgs = sorted((UNIFIED / "images" / "val").glob("*.jpg"))
    if limit:
        imgs = imgs[:limit]

    rescue_p, gts = {}, {}
    for k, img in enumerate(imgs):
        im = Image.open(img).convert("RGB")
        W, H = im.size
        windows = []
        for y0 in range(0, max(1, H - WINDOW + 1), STRIDE):
            for x0 in range(0, max(1, W - WINDOW + 1), STRIDE):
                windows.append((x0, y0, x0 + WINDOW, y0 + WINDOW))
        batch = torch.stack([
            tf(im.crop(w).resize((CROP_SIZE, CROP_SIZE))) for w in windows]).to(dev)
        with torch.no_grad():
            probs = torch.softmax(model(batch), 1).cpu().numpy()   # (n, 4)
        # 同类正窗口聚类(阈值 0.6;按网格坐标 8 连通)
        preds = []
        for ci in range(3):                                        # 3 个救援类
            mask = probs[:, ci] > thr
            cells = defaultdict(list)
            for i, w in enumerate(windows):
                if mask[i]:
                    gx, gy = w[0] // STRIDE, w[1] // STRIDE
                    cells[(gy, gx)].append(i)
            # 8 连通(用 BFS)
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
            cls_id = RESCUE[ci]
            name = cls_names[ci]
            cls_id = NAMES.index(name)
            for comp in comps:
                ws = [windows[i] for i in comp]
                x1 = min(w[0] for w in ws)
                y1 = min(w[1] for w in ws)
                x2 = max(w[2] for w in ws)
                y2 = max(w[3] for w in ws)
                score = float(np.mean([probs[i, ci] for i in comp]))
                preds.append((x1, y1, x2, y2, score, cls_id))
        # B0 负责大目标 + 保留 B0 的大类预测,救援类用本阶段
        # 大类来自 B0:conf=0.001 与 model.val() 口径一致(E3 的做法),否则 AP 系统性偏低
        for (x1, y1, x2, y2, s, c) in tiled.predict_full(b0, img, 640, conf=0.001):
            if c not in RESCUE:
                preds.append((x1, y1, x2, y2, s, c))
        rescue_p[img] = tiled.nms(preds, 0.5)
        gts[img] = tiled.load_gt(img)
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(imgs)}")

    aps = tiled.ap_per_class(rescue_p, gts)
    lines = ["# E5/R1 两阶段救援评测", "",
             f"val 图数:{len(imgs)};滑窗 {WINDOW}px/步 {STRIDE}/类阈 {thr};大类=B0(conf 0.001),救援类=滑窗分类", "",
             "| 类别 | E5 AP50 | (B0 对照) |", "|---|---|---|",
             "| hand | %s | 0.802 |" % aps.get("hand", 0),
             "| scope_control_body | %s | 0.577 |" % aps.get("scope_control_body", 0),
             "| scope_mid_section | %s | 0.415 |" % aps.get("scope_mid_section", 0),
             "| syringe | %s | 0.352 |" % aps.get("syringe", 0),
             "| scope_distal_end | %s | 0.112 |" % aps.get("scope_distal_end", 0),
             "| short_brush | %s | 0.006 |" % aps.get("short_brush", 0)]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out_dir / 'report.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "train", "eval"])
    ap.add_argument("path", help="build: 裁片输出目录;train/eval: 实验目录")
    ap.add_argument("b0", nargs="?", help="eval: B0 权重路径")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--thr", type=float, default=0.6, help="救援类窗口置信阈值;建议先扫 0.3/0.4/0.5/0.6")
    a = ap.parse_args()
    p = Path(a.path)
    if a.cmd == "build":
        build(p)
    elif a.cmd == "train":
        p.mkdir(parents=True, exist_ok=True)
        train(p, a.epochs)
    else:
        eval_rescue(p, a.b0, a.limit, a.thr)


if __name__ == "__main__":
    main()
