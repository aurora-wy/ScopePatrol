#!/usr/bin/env python3
"""
论文/PPT 用图表(本机可跑,matplotlib):
  fig4_b0_perclass.png   B0 逐类 AP@0.5 条形图(难点③:baseline 在诊断处崩塌)
  fig5_cost_accuracy.png cost-accuracy 散点(FPS vs mAP50,气泡=参数量)
数据来源:paper/main.tex 主表(acceptance_report best.pt 口径)。
用法:python 13_charts.py  → 输出到 ../paper/figs/
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "paper" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
RED = "#C00000"

NAMES = ["hand", "ctrl_body", "mid_section", "syringe", "distal_end", "short_brush"]
B0 =    [0.802, 0.577, 0.415, 0.352, 0.112, 0.006]
B1 =    [0.817, 0.537, 0.356, 0.180, 0.138, 0.000]
E1 =    [0.805, 0.488, 0.462, 0.483, 0.066, 0.004]


def fig4():
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
    x = range(len(NAMES))
    colors = [RED if v < 0.15 else "#8C8C8C" for v in B0]
    bars = ax.bar(x, B0, color=colors, width=0.62)
    for b, v in zip(bars, B0):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(NAMES, fontsize=9)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("AP@0.5 (val)", fontsize=10)
    ax.axhline(0.5, ls="--", lw=0.8, color="#999")
    ax.text(5.45, 0.51, "acceptance 0.5", fontsize=8, color="#666", ha="right")
    ax.set_title("Baseline B0: per-class AP collapses exactly where the diagnosis predicts (red)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.99, 0.005, "hand: 2.74% area, 9.8% keyframe  |  distal_end: 0.34% area  |  short_brush: 3.8k boxes (20% keyframe)",
             ha="right", fontsize=7.5, color="#666", style="italic")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_b0_perclass.png")
    print("fig4 ->", OUT / "fig4_b0_perclass.png")


def fig5():
    # (label, mAP50, FPS, params_M, is_confounded)
    pts = [
        ("B0", 0.377, 1076, 9.43, False),
        ("B1", 0.338, 540, 18.86, False),
        ("E1", 0.385, 80, 8.92, False),
        ("E3", 0.198, 23, 9.43, False),
        ("E2\u2020", 0.349, 95, 9.43, True),
        ("E12\u2020", 0.383, 76, 8.92, True),
    ]
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=200)
    # 手工标注偏移,避免 E1/E12 重叠
    OFF = {"B0": (0, 10), "B1": (0, 12), "E1": (-14, 10), "E3": (0, 10),
           "E2\u2020": (0, -15), "E12\u2020": (16, -4)}
    for lab, m, fps, p, conf in pts:
        ax.scatter(fps, m, s=p * 22, color=RED if not conf else "#E8A0A0", alpha=0.85 if not conf else 0.6, edgecolor="#7F1616", zorder=3)
        ax.annotate(lab, (fps, m), xytext=OFF[lab], textcoords="offset points", ha="center", fontsize=9, color="#262626")
    ax.set_xscale("log")
    ax.set_xlabel("Inference FPS (log, RTX 4090)", fontsize=10)
    ax.set_ylabel("mAP@0.5 (val)", fontsize=10)
    ax.set_ylim(0.15, 0.42)
    ax.grid(alpha=0.25, zorder=0)
    ax.set_title("Cost–accuracy: bubble size = parameters (M); \u2020 batch-4 confound", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_cost_accuracy.png")
    print("fig5 ->", OUT / "fig5_cost_accuracy.png")


if __name__ == "__main__":
    fig4()
    fig5()