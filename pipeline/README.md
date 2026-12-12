# ScopePatrol · 训练/评测流水线

对 `../cleansight-yolo/` 数据集(从 [ModelScope: cleansight-yolo](https://www.modelscope.cn/datasets/lhh010/cleansight-yolo) 下载)做 YOLO 训练与验收。

数据集构建(Label Studio 拉取、标注转换、视频级切分)由曦源侧流水线完成,不在本仓库范围内。

## 结构

```
pipeline/
  00_build_unified.py  # 两组合并为统一 6 类数据集(硬链接,零拷贝)→ ../cleansight-yolo/unified_6cls/
  01_train.py          # 训练(支持 --model/--exp/--imgsz/--noise-aware,实验编号见 docs/experiment-registry.md)
  02_validate.py       # 验证集指标 + 验收 PASS/FAIL → runs/<组>/acceptance_report.md
  03_build_keyflags.py # 逐框标记关键帧/插值帧(噪声感知训练用)→ ../cleansight-yolo/keyflags/
  models/              # E1(P2 头)/ D(解耦双头)模型结构 yaml
  04_fpn_stats.py      # FPN 层级统计(论文 Fig.1 证据图;GT 侧无需 GPU)
  05_tiled_eval.py     # E3 切片推理评测(SAHI 式,整图 vs 切片 AP 对比)
  06_visualize.py      # 可视化套件:画廊 / 混淆矩阵 / 尺度-召回
  07_stitch_demo.py    # demo 回拼视频(答辩演示;fps=源/stride≈7.5)
  08_collect_results.py# 汇总 runs/*/results.csv → 论文主表 markdown
  10_roi_rescue.py    # E5/R1 两阶段架构实验:滑窗+ResNet18 救援小类(build/train/eval 三段) 
  models/              # E1(P2 头)/ D(解耦双头)模型结构 yaml
  utils/dualhead.py    # 解耦双检测头(实验 D,研究代码,先 smoke test)
  utils/noise_aware.py # 噪声感知训练(创新点②,路径 A 数据级 + 路径 B loss 级)
  config.yaml       # 唯一配置入口:分组 / 超参 / 验收阈值
  requirements.txt
  utils/            # common.py(路径与配置)、stats.py(标签分布统计)
  runs/             # 训练产物(git ignore)
```

## 用法

```bash
cd pipeline
pip install -r requirements.txt
python 00_build_unified.py         # 先构建统一 6 类数据集(单模型实验用)
python 01_train.py                 # 或只训某组:python 01_train.py group2_small
python 02_validate.py              # 指标 + 验收报告
python -c "from utils import stats; stats.main()"   # 数据分布统计
```

设备自动选 CUDA / MPS / CPU。无本地 GPU 时建议在 Colab / AutoDL 上运行。

## E1、E2、E12 实验

在 Linux GPU 主机上生成 `unified_6cls` 后，先把 COCO 预训练的 `yolo11s.pt` 放在 `pipeline/`，再选一张空闲 GPU。下面的 GPU 编号对应 `nvidia-smi`。

```bash
bash pipeline/run_e_series.sh E1 0 --smoke
bash pipeline/run_e_series.sh E1 0
bash pipeline/run_e_series.sh E2 1
bash pipeline/run_e_series.sh E12 0
```

每条命令会训练后验证。`--smoke` 将预算设为 1 个 epoch，日志保存到 `pipeline/runs/<实验名>-smoke/`。正式实验的 batch 默认使用 `config.yaml`。如需调整，在三次正式训练中使用相同的 `SCOPEPATROL_BATCH`。

使用 Ultralytics 8.3 时，安装 `faster-coco-eval` 即可在验收报告中补算 `AP_small`。

固定训练 batch 时，验证默认沿用 `SCOPEPATROL_BATCH`。如需单独降低验证显存，可设置 `SCOPEPATROL_VAL_BATCH`。如果训练已保存 `best.pt`，可直接补验证，例如 `SCOPEPATROL_VAL_BATCH=1 bash pipeline/run_e_series.sh E1 0 --val-only`。
