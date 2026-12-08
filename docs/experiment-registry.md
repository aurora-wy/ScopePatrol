# 实验注册表(论文表格 ↔ runs 目录映射)

> 每次训练前查这张表取实验编号;跑完在下方勾选并填一行结果。
`runs/<编号>/`(含 weights、results.csv、args.yaml)就是提交物(2)训练日志,**不许删**。

## 命名与总则

- 实验目录:`runs/<编号>[_备注]/`,如 `runs/B0/`、`runs/E1_p2/`
- 公平性红线:所有实验 **epochs/patience/模型规模一致**,一次只改一个变量
- 选型看 **val**;test 结果只在最终报告统一跑一次
- 每个实验记录:日期 / GPU / 命令 / val mAP50 / 关键逐类 AP(直接抄 02_validate 输出)

## 实验矩阵

| 编号 | 内容 | 命令(pipeline/ 下) | 状态 |
|------|------|--------------------|------|
| B0 | 单模型 6 类基线,默认超参 | `python 01_train.py unified_6cls --exp B0` | ✅ 完成(12-08,PotassiumFl) |
| B1 | 双模型分组(曦源现状) | `python 01_train.py group1_large group2_small --exp B1` | 待跑 |
| E1 | B0 + P2 检测头 | `python 01_train.py unified_6cls --model models/yolo11s-p2.yaml --exp E1` | 待跑 |
| E2 | B0 + 高分辨率 960 | `python 01_train.py unified_6cls --imgsz 960 --exp E2` | 待跑 |
| E12 | E1+E2 组合 | `python 01_train.py unified_6cls --model models/yolo11s-p2.yaml --imgsz 960 --exp E12` | 待跑 |
| E3 | B0 + SAHI 切片推理(推理侧,无训练) | `python 05_tiled_eval.py runs/B0/weights/best.pt unified_6cls --limit 500` | 待跑 |
| D | 解耦双检测头 | `python 01_train.py unified_6cls --model models/yolo11s-decoupled.yaml --exp D` | 待跑(先 smoke) |
| C2a | 噪声感知·数据级(关键帧占比过滤) | 数据集已预生成(见下 C2a 小节) | 待跑 |
| C2b | 噪声感知·loss 级(插值降权) | `python 01_train.py unified_6cls --noise-aware --exp C2b` | 待跑(先 smoke) |
| A3 | 小类 copy-paste 增强(创新点①类平衡) | 需写增强脚本,暂缓 | 待做 |

## Smoke test(研究代码上卡第一步,1 epoch 几分钟)

```bash
# D 解耦头:能训完 1 epoch + 02_validate 能出 mAP 即通过
python 01_train.py unified_6cls --model models/yolo11s-decoupled.yaml --exp D-smoke --epochs 1 --batch 4
# C2b 噪声 loss:loss 曲线非零、数值不爆炸即通过
python 01_train.py unified_6cls --noise-aware --exp C2b-smoke --epochs 1 --batch 4
```

失败处理:D/C2b 是研究代码(按 ultralytics 8.3.x 接口写,本机无 GPU 未实跑):
报 AttributeError/签名不符 → 打开 site-packages/ultralytics/utils/loss.py 和
models/yolo/detect/train.py 对照修改 `utils/dualhead.py` / `utils/noise_aware.py` 的对应行;
E1(yaml 标准)和 C2a(纯数据)不依赖这些接口,不会失败。

## C2a 预生成数据集(2026-12-02,utils/kf_filter.py)

- kf30:16,699/35,113 图(47.6%)— python 01_train.py unified_6cls_kf30 --exp C2a-t30
- kf50:9,421 图(26.8%)— python 01_train.py unified_6cls_kf50 --exp C2a
- kf70:2,477 图(7.1%)— 样本偏少,仅作阈值消融上界参考,警惕过拟合

## C2a 数据集生成(手动重建时)

```bash
cd pipeline
python -c "from utils.noise_aware import build_filtered_dataset; from utils.common import DATASETS; build_filtered_dataset(DATASETS/'unified_6cls', DATASETS/'unified_6cls_kf50', DATASETS/'keyflags', 0.5)"
python 01_train.py unified_6cls_kf50 --exp C2a
# 阈值消融:0.3 / 0.7 再各一版(C2a-t30 / C2a-t70)
```

## 配套分析/可视化(实验出结果后跑)

- FPN 层级证据图:`04_fpn_stats.py unified_6cls [weights]`(GT 侧现在就能跑)
- 画廊/混淆矩阵/尺度-召回:`06_visualize.py runs/<exp>/weights/best.pt unified_6cls`
- demo 视频:`07_stitch_demo.py runs/<exp>/weights/best.pt --video b004acff --split val`
- 论文主表:`08_collect_results.py`

## 已完成实验记录

(实验跑完后按此格式追加)

| 日期 | 编号 | GPU | val mAP50 | 关键逐类 AP | 备注 |
|------|------|-----|-----------|------------|------|
| 12-08 | B0 | 远程卡(53 min,epoch 29 早停) | **0.377** | hand 0.802 / ctrl 0.577 / mid 0.415 / syr 0.352 / **distal 0.112** / **brush 0.006**;AP_small 0.051 | 全默认超参,协议合规;验收 FAIL 符合预期——小类崩塌即论文动机 |
