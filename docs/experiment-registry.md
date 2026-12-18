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
| B1 | 双模型分组(曦源现状) | `python 01_train.py group1_large --exp B1_large` + `group2_small --exp B1_small` | ✅ 完成(12-08,PotassiumFl,PR#3) |
| E1 | B0 + P2 检测头 | python 01_train.py unified_6cls --model models/yolo11s-p2.yaml --exp E1 | ✅ 完成(12-13,aurora-wy,PR#5) |
| E2 | B0 + 高分辨率 960 | `python 01_train.py unified_6cls --imgsz 960 --exp E2` | ✅ 完成(12-14,aurora-wy,PR#6;⚠️ batch=4 见结果表注) |
| E12 | E1+E2 组合 | `python 01_train.py unified_6cls --model models/yolo11s-p2.yaml --imgsz 960 --exp E12` | ✅ 完成(12-14,aurora-wy,PR#6;⚠️ batch=4 见结果表注) |
| E4 | B0 + mosaic_off(曦源探针:对 distal_end 有利) | `python 01_train.py unified_6cls --exp E4` + 在 01_train.py 加 mosaic 透传(或直接改 config) | ✅ 完成(12-18,PR#10) |
| E5/R1 | 两阶段 ROI 分类救援(改架构:大类=B0,小类=滑窗+ResNet18+聚类成框;曦源生产路线的可出框版) | `python 10_roi_rescue.py build` → `train runs/E5_rescue` → `eval runs/E5_rescue runs/B0/weights/best.pt` | ✅ 裁片就绪(train 正样本 distal 10,345 / syr 7,644 / brush 1,945 + bg 46,392);等 GPU train+eval |
| E3 | B0 + SAHI 切片推理(推理侧,无训练) | `python 05_tiled_eval.py runs/B0/weights/best.pt unified_6cls --tile 320 --imgsz 640 --limit 100000` | ✅ 完成(12-10,PotassiumFl) |
| D | 解耦双检测头 | `python 01_train.py unified_6cls --model models/yolo11s-decoupled.yaml --exp D` | ✅ 完成(12-18,PotassiumFl,PR#8;含 D-smoke) |
| C2a | 噪声感知·数据级(关键帧占比过滤) | 数据集已预生成(见下 C2a 小节) | ⚠️ 首轮数据有误,val/test 被过滤;已修复,待重跑 |
| C-cap1 | 模型容量 yolo11m | python 01_train.py unified_6cls --weights yolo11m.pt --exp C-cap1 | ✅ 完成(12-18,PR#10) |
| C-sch1 | 日程包:cos lr + label smoothing + close_mosaic | 透传后 --cos_lr --label_smoothing 0.1 --close_mosaic 10 | ✅ 完成(12-18,PR#9) |
| C-res1 | 渐进分辨率(640→960 热启动) | --imgsz 960 + resume-weights 透传 | 待透传 |
| C-tta1 | TTA 推理 | 02_validate 加 augment=True | 待透传 |

| C2b | 噪声感知·loss 级(插值降权) | `python 01_train.py unified_6cls --noise-aware --exp C2b` | 待跑(先 smoke) |
| A3 | copy-paste 增强(粘贴源=keyflags=1 人工框,类均匀采样) | `python 01_train.py unified_6cls_cp --exp A3`(数据集已生成:8,000 增强帧,brush/syr/distal 各 ~5,300 实例) | 待 GPU |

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
| 12-08 | B1 | 同卡 | **0.338**(合并后) | hand 0.817 / ctrl 0.537 / mid 0.356 / syr 0.180 / distal 0.138 / brush 0.000;AP_small 0.031 | **双模型分组完败 B0**:mAP50 -0.039、AP_small 近半、参数 18.86M vs 9.43M、FPS 540 vs 1076 —— "分组=工程妥协"假设被证伪,解耦谱系研究价值成立 |
| 12-14 | E2(960) | 同卡 | **0.349** | hand 0.718 / ctrl 0.559 / mid 0.522 / syr 0.230 / distal 0.061 / brush 0.003;AP_small 0.016 | 低于 B0(0.377),全类下降 |
| 12-14 | E12(P2+960) | 同卡 | **0.383** | hand 0.751 / ctrl 0.526 / mid 0.429 / **syr 0.535(全场最佳)** / distal 0.050 / brush 0.008;AP_small 0.027 | syr 继续受益于 P2;distal 仍无起色 |
| 12-18 | D(解耦双头) | 同卡 | **0.325** | hand 0.783 / ctrl 0.444 / mid 0.319 / syr 0.373 / distal 0.031 / brush 0.000;AP_small 0.043;FPS 625;参数 9.36M | **解耦谱系四点完整**:B0 0.377 > E1 0.385(仅 syr)> B1 0.338 ≈ D 0.325。D 比 B1 还低且 syringe 未复现 E1 的收益 —— 小头带 P2 却没继承收益,提示拆分 assigner 后每头各自训练信号变弱(P2 锚点代价仍在)。**结论:在本数据上,任何形式的检测解耦都不如共享;P2 的收益来自共享头下的额外正样本,而非解耦本身**。注:D 的实现为研究代码(组员已修 8.4 兼容),不排除更精细的 loss 平滑可改善 |

| 12-18 | C-sch1(日程包) | 同卡 | 0.361 | hand 0.787 / ctrl 0.589 / mid 0.384 / syr 0.361 / distal 0.037;AP_small 0.015 | 低于 B0(0.377):cos lr + label smoothing + close_mosaic 无益。干净的负结果 |
| 12-18 | A3(copy-paste) | 同卡 | 0.348 | hand 0.812 / ctrl 0.685 / mid 0.324 / syr 0.250 / distal 0.017;AP_small 0.014 | 低于 B0。ctrl +0.11 但小类全降 —— 粘贴源太少(brush 229 框),合成增强在此场景无效。干净的负结果 |
| 12-18 | C2a(首轮,**无效**) | 同卡 | (0.342)* | mid 0.925*、distal 0.242*、ctrl 0.089*、AP_small 0.192* | **数字不可用**:kf_filter 把 val/test 也过滤了(val 仅剩 995/5173),在简单子集上评测。已修复为只过滤 train 并重建三套数据集(val/test=5173/6786 与 B0 一致)。**需重跑**;ctrl 崩到 0.089 提示过滤可能系统性去掉某类样本(该类关键率 40.9%),重跑后要查 |
| 12-18 | E5 重跑 | 同卡 | 救援类全 0 | 大类回升(hand 0.696,仍低于 B0 0.802);救援类在 thr=0.6 下仍 0.0 | conf 修复生效(大类回升)。救援类 0 待 thr 扫描(0.3/0.4/0.5)+ 训练日志逐类 acc;若仍 0 → 真负结果,写 limitation |
| 12-18 | C-cap1(yolo11m) | 同卡 | 0.375 | hand 0.810 / ctrl 0.449 / **mid 0.627(+0.21)** / syr 0.194 / **distal 0.159(+0.047)** / brush —;AP_small — | ≈ B0(0.377):**容量不是瓶颈**。mid 大涨、distal 小涨,但 syr 大跌(−0.16)—— 大模型重新分配了容量,最小类仍不行。yolo11m 参数 ~20M、训练时间×2,性价比低 |
| 12-18 | E4(mosaic off) | 同卡 | 0.337 | hand 0.803 / ctrl 0.375 / mid 0.384 / syr 0.389 / distal 0.059;AP_small — | < B0。**曦源探针的 distal +0.027 未复现**(0.059 vs 0.112);ctrl −0.20。mosaic 在全量训练下仍是正则化主力,关掉弊大于利。干净的负结果 |

**⚠️ E2/E12 混淆标注(论文必写)**:两个实验因显存所限用 **batch=4**(B0 为 batch=16 @640),小 batch 的 BN 统计噪声会系统性压低指标;负结果应解读为"batch=4 + 960 组合失败",不能归因于分辨率本身。复跑条件:batch ≥12(需更大显存)或 imgsz 800 折中。当前证据链:P2 对 syringe(+0.13~0.18)稳定有效、对 distal_end 无效;高分辨率未兑现预期。
| 12-13 | E1(P2 头) | 同卡 | **0.385** | hand 0.805 / ctrl 0.488 / mid 0.462 / **syr 0.483(+0.131!)** / **distal 0.066(-0.046)** / brush 0.004;AP_small 0.046;FPS 1076→80;参数 8.9M | **方向分化**:P2 救回 syringe(中-小尺寸),但 distal_end 反而更差(P=0.673 但 R=0.038);@640 下 distal(~20px)本属 P3 管辖,P2 新增锚点引入竞争噪声;**结论:P2 需配高分辨率才对最小类生效 → E12(P2+960)成为关键实验**;FPS 降 13 倍是 P2 锚点数代价 |
| 12-10 | E3 | RTX 4090 | **0.198**(切片) | hand 0.521 / ctrl 0.271 / mid 0.245 / syr 0.086 / distal 0.052 / brush 0.011;AP_small 0.034 | 同脚本整图 mAP50 0.342、mAP50-95 0.113、AP_small 0.054、FPS 125;切片 FPS 23、参数 9.43M。tile 320、overlap 0.25、val 全量 5173。六类 AP@0.5 全部下降。主表 B0 的 0.377 来自 `model.val()`,与这一列不是同一次推理。**解读:负结果 = 整图@640 训练与 tile@320 推理的尺度分布错配,佐证 E1(网络内尺度处理)优于无重训练盲切片;论文写为"slicing without retraining is not free"** |
