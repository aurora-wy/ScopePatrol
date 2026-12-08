#!/usr/bin/env python3
"""
结果汇总(论文主表自动生成):扫 runs/*/ 的 results.csv + args.yaml,
汇总各实验的 val 指标成 markdown 表,直接可贴进论文/注册表。

用法(pipeline/ 下,跑完实验后):
    python 08_collect_results.py
输出:runs/results_summary.md
"""
import csv
from pathlib import Path

from utils.common import RUNS


def read_csv_tail(path, n=1):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return rows[-n] if rows else {}


def main():
    lines = ["# 实验结果汇总(自动生成,勿手改)", "",
             "| 实验 | mAP50 | mAP50-95 | P | R | epochs | imgsz | model |",
             "|---|---|---|---|---|---|---|---|"]
    for run in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        res = run / "results.csv"
        if not res.exists():
            continue
        row = read_csv_tail(res)
        def g(*keys):
            for k in keys:
                if k in row and row[k] != "":
                    try:
                        return f"{float(row[k]):.3f}"
                    except ValueError:
                        pass
            return "."
        cfg = {}
        args_yaml = run / "args.yaml"
        if args_yaml.exists():
            for line in args_yaml.read_text(encoding="utf-8").splitlines():
                if ":" in line and line[:1] not in " #":
                    k, v = line.split(":", 1)
                    cfg[k.strip()] = v.strip()
        lines.append(
            f"| {run.name} | {g('metrics/mAP50(B)', 'metrics/mAP50-95(B)')} "
            f"| {g('metrics/mAP50-95(B)')} | {g('metrics/precision(B)')} "
            f"| {g('metrics/recall(B)')} | {cfg.get('epochs', '.')} "
            f"| {cfg.get('imgsz', '.')} | {cfg.get('model', '.')} |")
    out = RUNS / "results_summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()