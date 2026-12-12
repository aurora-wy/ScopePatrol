#!/usr/bin/env python3
"""
在验证集上评测各组权重,输出逐类指标 + 按 config.acceptance 判 PASS/FAIL,并写验收报告。
有任一组 FAIL 时进程退出码非零(便于交付卡口 / CI)。

需 torch + ultralytics —— 用本项目 .venv/bin/python(见 requirements.txt)。

用法(在 pipeline/ 下执行):
    python 02_validate.py      # 全部有权重的实验
    python 02_validate.py B0 --batch 1   # 用较小批量验证已有权重
"""
import argparse
import sys
from importlib.util import find_spec
from pathlib import Path

from utils.coco_metrics import coco_ap_small
from utils.common import DATASETS, RUNS, install_dataset_path_fix, load_config


def data_yaml_of(group):
    """数据路径以该次 run 的 args.yaml 为准。没有记录时才用同名数据集目录。"""
    args_path = RUNS / group / "args.yaml"
    if args_path.exists():
        import yaml
        recorded = (yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}).get("data")
        if recorded:
            return Path(recorded)
    return DATASETS / group / "data.yaml"


def scale_and_speed(metrics):
    """AP_small 取 COCO area<32²；FPS 只计推理耗时。COCO 统计若是百分数则换回 0–1。"""
    infer_ms = float((getattr(metrics, "speed", None) or {}).get("inference") or 0.0)
    fps = (1000.0 / infer_ms) if infer_ms > 0 else None
    raw = (getattr(metrics, "area_ap", None) or {}).get("metrics/mAP_small(B)")
    if raw is None:
        return None, fps
    raw = float(raw)
    return (raw / 100.0 if raw > 1 else raw), fps


def _num(value, spec):
    return "—" if value is None else format(value, spec)


def evaluate(group, thr, batch=None):
    """跑 val,返回 (metrics_dict, per_class_list, passed, reasons)。"""
    from ultralytics import YOLO

    weight = RUNS / group / "weights" / "best.pt"
    data = data_yaml_of(group)
    if not weight.exists():
        return None, None, None, [f"缺权重 {weight},先跑 01_train.py"]
    if not data.exists():
        return None, None, None, [f"缺 data.yaml {data}"]

    model = YOLO(str(weight))
    n_params = int(sum(p.numel() for p in model.model.parameters()))
    validator = None

    def capture_validator(**kwargs):
        from ultralytics.models.yolo.detect import DetectionValidator

        nonlocal validator
        validator = DetectionValidator(**kwargs)
        return validator

    batch_args = {} if batch is None else {"batch": batch}
    m = model.val(validator=capture_validator if find_spec("faster_coco_eval") else None,
                  data=str(data), split="val", save_json=True, verbose=False,
                  project=str(RUNS), name=f"{group}_val", exist_ok=True, **batch_args)
    names = model.names
    box = m.box
    ap_small, fps = scale_and_speed(m)
    if ap_small is None and validator is not None and not (validator.is_coco or validator.is_lvis):
        from ultralytics.data.utils import img2label_paths

        images = validator.dataloader.dataset.im_files
        ap_small = coco_ap_small(zip(images, img2label_paths(images)),
                                 [names[i] for i in sorted(names)], [(validator.jdict, 0)])

    overall = {
        "map50": float(box.map50), "map50_95": float(box.map),
        "precision": float(box.mp), "recall": float(box.mr),
        "ap_small": ap_small, "fps": fps,
        "params": n_params,
    }
    per_class = []
    for i, cidx in enumerate(list(box.ap_class_index)):
        per_class.append({
            "name": names[int(cidx)],
            "precision": float(box.p[i]), "recall": float(box.r[i]),
            "map50": float(box.ap50[i]),
        })

    reasons = []
    if overall["map50"] < thr["overall_map50"]:
        reasons.append(f"整体 mAP50 {overall['map50']:.3f} < {thr['overall_map50']}")
    if overall["map50_95"] < thr["overall_map50_95"]:
        reasons.append(f"整体 mAP50-95 {overall['map50_95']:.3f} < {thr['overall_map50_95']}")
    labeled = {pc["name"] for pc in per_class}
    for name in names.values():
        if name not in labeled:
            reasons.append(f"类别 {name} 验证集无样本/未检出(无法评估)")
    for pc in per_class:
        if pc["recall"] < thr["per_class_recall"]:
            reasons.append(f"{pc['name']} recall {pc['recall']:.3f} < {thr['per_class_recall']}")
        if pc["precision"] < thr["per_class_precision"]:
            reasons.append(f"{pc['name']} precision {pc['precision']:.3f} < {thr['per_class_precision']}")

    return overall, per_class, (len(reasons) == 0), reasons


def write_report(group, overall, per_class, passed, reasons, thr):
    lines = [f"# 验收报告 · {group}", "",
             f"结论: **{'PASS ✅' if passed else 'FAIL ❌'}**", "",
             "## 整体指标", "",
             "| 指标 | 值 | 门槛 |", "|------|----|----|",
             f"| mAP@0.5 | {overall['map50']:.3f} | ≥ {thr['overall_map50']} |",
             f"| mAP@0.5:0.95 | {overall['map50_95']:.3f} | ≥ {thr['overall_map50_95']} |",
             f"| 平均 precision | {overall['precision']:.3f} | — |",
             f"| 平均 recall | {overall['recall']:.3f} | — |",
             f"| AP_small (area<32²) | {_num(overall.get('ap_small'), '.3f')} | — |",
             f"| 推理 FPS | {_num(overall.get('fps'), '.0f')} | — |",
             f"| 参数量 | {overall.get('params', '—')} | — |", "",
             "## 逐类指标", "",
             "| 类别 | precision | recall | mAP@0.5 |", "|------|-----------|--------|---------|"]
    for pc in per_class:
        lines.append(f"| {pc['name']} | {pc['precision']:.3f} | {pc['recall']:.3f} | {pc['map50']:.3f} |")
    lines += ["", f"门槛:逐类 recall ≥ {thr['per_class_recall']}、precision ≥ {thr['per_class_precision']}", ""]
    if reasons:
        lines += ["## 未达标项", ""] + [f"- {r}" for r in reasons]
    else:
        lines += ["全部达标。"]
    out = RUNS / group / "acceptance_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description="验证训练产出的 best.pt")
    parser.add_argument("groups", nargs="*", help="实验目录名称")
    parser.add_argument("--batch", type=int, help="只覆盖验证的批量大小")
    args = parser.parse_args()
    if args.batch is not None and args.batch < 1:
        parser.error("--batch 必须是正整数")

    install_dataset_path_fix()
    cfg = load_config()
    thr = cfg["acceptance"]
    if args.groups:
        groups = args.groups
    elif RUNS.exists():
        groups = [p.name for p in sorted(RUNS.iterdir()) if p.is_dir()]
    else:
        groups = []
    if not groups:
        raise SystemExit("没有可验证的组(先 01_train.py),或显式传组名。")

    any_error = any_fail = False
    for g in groups:
        print(f"\n=== 验证 {g} ===")
        overall, per_class, passed, reasons = evaluate(g, thr, batch=args.batch)
        if overall is None:
            print(f"  [skip] {'; '.join(reasons)}")
            any_error = True
            continue
        print(f"  整体 mAP50={overall['map50']:.3f}  mAP50-95={overall['map50_95']:.3f}  "
              f"P={overall['precision']:.3f}  R={overall['recall']:.3f}  "
              f"AP_small={_num(overall.get('ap_small'), '.3f')}  "
              f"FPS={_num(overall.get('fps'), '.0f')}  "
              f"params={overall.get('params', '—')}")
        for pc in per_class:
            print(f"    {pc['name']:22s} P={pc['precision']:.3f} R={pc['recall']:.3f} "
                  f"mAP50={pc['map50']:.3f}")
        report = write_report(g, overall, per_class, passed, reasons, thr)
        print(f"  结论: {'PASS ✅' if passed else 'FAIL ❌'}   报告: {report}")
        if not passed:
            any_fail = True
            for r in reasons:
                print(f"      - {r}")

    if any_error:
        sys.exit(1)
    if any_fail:
        print("\n有组未通过验收(退出码 2)。")
        sys.exit(2)
    print("\n全部通过验收 ✅")


if __name__ == "__main__":
    main()
