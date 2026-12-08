#!/usr/bin/env python3
"""
按组/按实验训练 YOLO(ultralytics)。权重落在 runs/<实验名>/weights/best.pt。
实验编号约定见 docs/experiment-registry.md(B0/B1/E1/E2/D/C2...)。

用法(在 pipeline/ 下执行):
    python 01_train.py unified_6cls --exp B0                       # 基线:默认 yolo11s@640
    python 01_train.py unified_6cls --model models/yolo11s-p2.yaml --exp E1
    python 01_train.py unified_6cls --imgsz 960 --exp E2
    python 01_train.py unified_6cls --model models/yolo11s-decoupled.yaml --exp D
    python 01_train.py unified_6cls --noise-aware --exp C2b        # 创新点②路径 B
    python 01_train.py group1_large --exp B1_large                 # 双模型:大类、小类分开存
    python 01_train.py group2_small --exp B1_small
设备自动选 CUDA / MPS / CPU;超参默认读 config.yaml,CLI 覆盖。
"""
import argparse
import sys
from pathlib import Path

from utils.common import DATASETS, RUNS, install_dataset_path_fix, load_config


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="*", help="数据集组名(默认:cleansight-yolo 下所有含 data.yaml 的组)")
    ap.add_argument("--exp", help="实验编号(如 B0/E1/D),runs 子目录名;默认用组名")
    ap.add_argument("--model", default=None, help="模型:pt 权重名或 yaml 结构(如 models/yolo11s-p2.yaml)")
    ap.add_argument("--weights", default="yolo11s.pt", help="预训练权重(用于 yaml 结构的部分迁移)")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--noise-aware", action="store_true", help="创新点② 路径 B:插值框降权 loss")
    # ---- 训练日程/增强透传(C 系列 / E4 / A6 用;None = ultralytics 默认)----
    ap.add_argument("--cos-lr", action="store_true")
    ap.add_argument("--label-smoothing", type=float, default=None)
    ap.add_argument("--close-mosaic", type=int, default=None, help="最后 N 个 epoch 关 mosaic(小目标友好)")
    ap.add_argument("--mosaic", type=float, default=None, help="0 = 关 mosaic(E4)")
    ap.add_argument("--scale", type=float, default=None, help="尺度抖动上限(A6,默认 0.5,可试 0.9)")
    ap.add_argument("--freeze", type=int, default=None, help="冻结 backbone 前 N 层(C-frz1)")
    ap.add_argument("--lam", type=float, default=None, help="路径 B 的插值帧权重 λ(默认读 config)")
    ap.add_argument("--device", default=None)
    return ap.parse_args()


def main():
    install_dataset_path_fix()
    args = parse_args()
    cfg = load_config()
    tcfg = dict(cfg.get("train", {}))
    if args.imgsz:
        tcfg["imgsz"] = args.imgsz
    if args.epochs:
        tcfg["epochs"] = args.epochs
    if args.batch:
        tcfg["batch"] = args.batch
    # 透传项:显式给出的才覆盖默认
    if args.cos_lr:
        tcfg["cos_lr"] = True
    for k in ("label_smoothing", "close_mosaic", "mosaic", "scale", "freeze"):
        v = getattr(args, k)
        if v is not None:
            tcfg[k] = v
    device = args.device or pick_device()

    groups = args.groups or [p.name for p in sorted(DATASETS.iterdir())
                             if (p / "data.yaml").exists()]
    if not groups:
        raise SystemExit(f"{DATASETS} 下没有数据集组")

    for g in groups:
        data = DATASETS / g / "data.yaml"
        if not data.exists():
            print(f"  [skip] {g}: 缺 data.yaml")
            continue
        exp = args.exp or g
        model_arg = args.model or tcfg.get("model", "yolo11s.pt")
        print(f"\n=== 训练 {g}  exp={exp}  model={model_arg}  imgsz={tcfg.get('imgsz')}  device={device} ===")

        is_yaml = str(model_arg).endswith(".yaml")
        decoupled = is_yaml and "decoupled" in str(model_arg)

        if decoupled or args.noise_aware:
            # 自定义 trainer 路径(研究代码,先 smoke test)
            from utils.dualhead import DecoupledTrainer
            from utils.noise_aware import NoiseAwareTrainer
            trainer_cls = DecoupledTrainer if decoupled else NoiseAwareTrainer
            trainer = trainer_cls(overrides={
                "model": str(model_arg) if decoupled else (tcfg.get("model", "yolo11s.pt")),
                "data": str(data),
                "epochs": tcfg.get("epochs", 100),
                "imgsz": tcfg.get("imgsz", 640),
                "batch": tcfg.get("batch", 16),
                "patience": tcfg.get("patience", 20),
                "device": device,
                "project": str(RUNS),
                "name": exp,
                "exist_ok": True,
                **{k: tcfg[k] for k in ("cos_lr", "label_smoothing", "close_mosaic",
                                         "mosaic", "scale", "freeze") if k in tcfg},
            })
            if decoupled:
                trainer._weights = args.weights if Path(args.weights).exists() else None
            if args.noise_aware:
                na_cfg = cfg.get("noise_aware", {})
                trainer.lam = args.lam if args.lam is not None else na_cfg.get("lambda", 0.5)
            trainer.train()
        else:
            from ultralytics import YOLO
            model = YOLO(str(model_arg))
            if is_yaml and Path(args.weights).exists():
                model.load(args.weights)             # 部分迁移预训练权重
            model.train(
                data=str(data),
                epochs=tcfg.get("epochs", 100),
                imgsz=tcfg.get("imgsz", 640),
                batch=tcfg.get("batch", 16),
                patience=tcfg.get("patience", 20),
                device=device,
                project=str(RUNS),
                name=exp,
                exist_ok=True,
                **{k: tcfg[k] for k in ("cos_lr", "label_smoothing", "close_mosaic",
                                         "mosaic", "scale", "freeze") if k in tcfg},
            )

        print(f"  权重: {RUNS / exp / 'weights' / 'best.pt'}")
        print("  下一步:02_validate.py 出验收报告;训练目录 results.csv 即提交物(2)训练日志")


if __name__ == "__main__":
    main()