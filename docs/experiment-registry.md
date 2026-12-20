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
| B0-b4-s0 | 标准 YOLO11s，640、batch 4，与 E1 配对 | `python 01_train.py unified_6cls --model yolo11s.pt --imgsz 640 --batch 4 --epochs 100 --exp B0-b4-s0` → `python 02_validate.py B0-b4-s0 --batch 1` | 12-20 已完成（aurora-wy，seed 0） |
| B1 | 双模型分组(曦源现状) | `python 01_train.py group1_large --exp B1_large` + `group2_small --exp B1_small` | ✅ 完成(12-08,PotassiumFl,PR#3) |
| E1 | B0 + P2 检测头 | python 01_train.py unified_6cls --model models/yolo11s-p2.yaml --exp E1 | ✅ 完成(12-13,aurora-wy,PR#5) |
| E2 | B0 + 高分辨率 960 | `python 01_train.py unified_6cls --imgsz 960 --exp E2` | ✅ 完成(12-14,aurora-wy,PR#6;⚠️ batch=4 见结果表注) |
| E12 | E1+E2 组合 | `python 01_train.py unified_6cls --model models/yolo11s-p2.yaml --imgsz 960 --exp E12` | ✅ 完成(12-14,aurora-wy,PR#6;⚠️ batch=4 见结果表注) |
| E4 | B0 + mosaic_off(曦源探针:对 distal_end 有利) | `python 01_train.py unified_6cls --exp E4 --mosaic 0` | ✅ 完成(12-18,PR#10) |
| E5/R1 | 两阶段 ROI 分类救援(改架构:大类=B0,小类=滑窗+ResNet18+聚类成框;曦源生产路线的可出框版) | `python 10_roi_rescue.py build` → `train runs/E5_rescue` → `eval runs/E5_rescue runs/B0/weights/best.pt` | ✅ 裁片就绪(train 正样本 distal 10,345 / syr 7,644 / brush 1,945 + bg 46,392);阈值复测已完成，小滑窗对照待测，见[交接 §7.1](HANDOVER.md) |
| E3 | B0 + SAHI 切片推理(推理侧,无训练) | `python 05_tiled_eval.py runs/B0/weights/best.pt unified_6cls --tile 320 --imgsz 640 --limit 100000` | ✅ 完成(12-10,PotassiumFl) |
| D | 解耦双检测头 | `python 01_train.py unified_6cls --model models/yolo11s-decoupled.yaml --exp D` | ✅ 完成(12-18,PotassiumFl,PR#8;含 D-smoke) |
| C2a | 噪声感知·数据级(关键帧占比过滤) | 数据集已预生成(见下 C2a 小节) | 已重跑，mAP50 0.326。t30、t70 待做 |
| C-cap1 | 模型容量 yolo11m | python 01_train.py unified_6cls --model yolo11m.pt --exp C-cap1 | ✅ 完成(12-18,PR#10) |
| C-sch1 | 日程包:cos lr + label smoothing + close_mosaic | --cos-lr --label-smoothing 0.1 --close-mosaic 10 | ✅ 完成(12-18,PR#9) |
| C-res1 | 渐进分辨率(640→960 热启动) | --model runs/B0/weights/best.pt --imgsz 960 | 待做 |
| C-tta1 | TTA 推理 | 02_validate 加 augment=True | 待做，需透传 |
| C2b | 噪声感知·loss 级(插值降权) | `python 01_train.py unified_6cls --noise-aware --exp C2b` | 待做，先修路径再 smoke |
| A3 | copy-paste 增强(粘贴源=keyflags=1 人工框,类均匀采样) | `python 01_train.py unified_6cls_cp --exp A3`(数据集已生成:8,000 增强帧,brush/syr/distal 各 ~5,300 实例) | 已完成，mAP50 0.348 |

### 后续排期

详见 [GPU 实验交接 §7.2](HANDOVER.md)。B0-b4-s0 已完成独立验证。以下按方向登记，执行前先核对已有报告。

| 待做方向 | 对照与依赖 |
|---|---|
| P2 配对复验 | 已补齐 640、batch 4、seed 0 的标准模型，按资源补充 640 和 960 的配对种子 |
| E5 小窗、E3 放大与切片训练 | 分离窗口尺寸、步长、合并方式，补测 E12 切片 |
| C2a-t30 / t70、C2b | 固定验证集。C2b 先修路径，比较 λ=1、0.5、0.3、0.7 |
| A6 / C-frz1 | 分别用 --scale 0.9 或 --freeze 10，逐项训练 |
| 级联与数据补充 | 局部检测、定向补拍、训练集复核补标分别做对照 |
| C-ens1 / C-thr1 / 跟踪 | 优先离线处理，缺预测再补推理 |
| A5 与最终机位评估 | 锁定最终模型后共用一次 test 推理 |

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

## C2a 分组验收

t50 的有效重跑保留 6,679 张训练图。旧版各阈值计数包含被过滤的验证与测试样本，不再用作验收。t30、t70 在 `pipeline/` 下运行以下准备命令。生成脚本会重建目标目录，使用未占用的新路径。

```bash
python utils/kf_filter.py ../cleansight-yolo/unified_6cls ../cleansight-yolo/unified_6cls_kf30_v2 ../cleansight-yolo/keyflags 0.3
python utils/kf_filter.py ../cleansight-yolo/unified_6cls ../cleansight-yolo/unified_6cls_kf70_v2 ../cleansight-yolo/keyflags 0.7
```

逐一核对 val 5,173 帧、test 6,786 帧及文件名与原版完全一致后，用 `01_train.py` 分别训练两个新目录，实验名为 `C2a-t30` 和 `C2a-t70`。

只过滤训练集后的保留量：

| 阈值 | 训练帧 | hand | ctrl | mid | syringe | distal | brush | val mAP50 |
|---|---|---|---|---|---|---|---|---|
| t30 | 12094 | 20901 | 9440 | 9741 | 3935 | 6190 | 892 | 0.346 |
| t50 | 6679 | 10757 | 5444 | 5725 | 1548 | 2867 | 217 | 0.326 |
| t70 | 1621 | 2068 | 1335 | 1429 | 46 | 597 | 45 | 0.242 |

t70 的注射器和短刷训练框分别只剩 46 和 45，这两类验证 AP50 为 0。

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
| 12-20 | [B0-b4-s0](../pipeline/runs/B0-b4-s0/acceptance_report.md) | RTX 4090 | **0.384** | hand 0.807 / ctrl 0.553 / mid 0.489 / syr 0.294 / distal 0.158 / brush 0.004 | 640、batch 4，训练 37 轮（第 17 轮最佳），验证 5,173 帧、22,544 个标注，mAP50–95 0.140，AP_small 0.035 |
| 12-13 | [E1](../pipeline/runs/E1/acceptance_report.md) | RTX 4090 | **0.385** | hand 0.805 / ctrl 0.488 / mid 0.462 / syr 0.483 / distal 0.066 / brush 0.004 | 640、batch 4，P2 头，mAP50–95 0.133，AP_small 0.046 |
| 12-08 | B1 | 同卡 | **0.338**(合并后) | hand 0.817 / ctrl 0.537 / mid 0.356 / syr 0.180 / distal 0.138 / brush 0.000;AP_small 0.031 | **双模型分组完败 B0**:mAP50 -0.039、AP_small 近半、参数 18.86M vs 9.43M、FPS 540 vs 1076 —— "分组=工程妥协"假设被证伪,解耦谱系研究价值成立 |
| 12-14 | E2(960) | 同卡 | **0.349** | hand 0.718 / ctrl 0.559 / mid 0.522 / syr 0.230 / distal 0.061 / brush 0.003;AP_small 0.016 | 低于 B0(0.377),全类下降 |
| 12-14 | E12(P2+960) | 同卡 | **0.383** | hand 0.751 / ctrl 0.526 / mid 0.429 / **syr 0.535(全场最佳)** / distal 0.050 / brush 0.008;AP_small 0.027 | syr 继续受益于 P2;distal 仍无起色 |
| 12-18 | D(解耦双头) | 同卡 | **0.325** | hand 0.783 / ctrl 0.444 / mid 0.319 / syr 0.373 / distal 0.031 / brush 0.000;AP_small 0.043;FPS 625;参数 9.36M | **解耦谱系四点完整**:B0 0.377 > E1 0.385(仅 syr)> B1 0.338 ≈ D 0.325。D 比 B1 还低且 syringe 未复现 E1 的收益 —— 小头带 P2 却没继承收益,提示拆分 assigner 后每头各自训练信号变弱(P2 锚点代价仍在)。**结论:在本数据上,任何形式的检测解耦都不如共享;P2 的收益来自共享头下的额外正样本,而非解耦本身**。注:D 的实现为研究代码(组员已修 8.4 兼容),不排除更精细的 loss 平滑可改善 |

| 12-18 | C-sch1(日程包) | 同卡 | 0.361 | hand 0.787 / ctrl 0.589 / mid 0.384 / syr 0.361 / distal 0.037;AP_small 0.015 | 低于 B0(0.377):cos lr + label smoothing + close_mosaic 无益。干净的负结果 |
| 12-18 | A3(copy-paste) | 同卡 | 0.348 | hand 0.812 / ctrl 0.685 / mid 0.324 / syr 0.250 / distal 0.017;AP_small 0.014 | 低于 B0。ctrl +0.11 但小类全降 —— 粘贴源太少(brush 229 框),合成增强在此场景无效。干净的负结果 |
| PR #11 | [C2a 全量重跑](../pipeline/runs/C2a/acceptance_report.md) | 见日志 | **0.326** | ctrl 0.283 / mid 0.555 / syringe 0.148 | 只过滤训练集，阈值 0.5 |
| 12-18 | C2a(首轮,**无效**) | 同卡 | (0.342)* | mid 0.925*、distal 0.242*、ctrl 0.089*、AP_small 0.192* | **数字不可用**:kf_filter 把 val/test 也过滤了(val 仅剩 995/5173),在简单子集上评测。已修复为只过滤 train 并重建三套数据集(val/test=5173/6786 与 B0 一致)。**已重跑，见上方有效结果**;ctrl 崩到 0.089 提示过滤可能系统性去掉某类样本(该类关键率 40.9%),重跑后要查 |
| 12-18 | E5 重跑 | 同卡 | 救援类全 0 | 大类回升(hand 0.696,仍低于 B0 0.802);救援类在 thr=0.6 下仍 0.0 | conf 修复生效(大类回升)。后续 0.3、0.4 各测前 300 帧，三类 AP50 仍为 0。192 像素窗口限制定位，不能据此判定分类器塌缩。见[交接 §7.1](HANDOVER.md) |
| 12-18 | C-cap1(yolo11m) | 同卡 | 0.375 | hand 0.810 / ctrl 0.449 / **mid 0.627(+0.21)** / syr 0.194 / **distal 0.159(+0.047)** / brush —;AP_small — | ≈ B0(0.377):**容量不是瓶颈**。mid 大涨、distal 小涨,但 syr 大跌(−0.16)—— 大模型重新分配了容量,最小类仍不行。yolo11m 参数 ~20M、训练时间×2,性价比低 |
| 12-18 | E4(mosaic off) | 同卡 | 0.337 | hand 0.803 / ctrl 0.375 / mid 0.384 / syr 0.389 / distal 0.059;AP_small — | < B0。**曦源探针的 distal +0.027 未复现**(0.059 vs 0.112);ctrl −0.20。mosaic 在全量训练下仍是正则化主力,关掉弊大于利。干净的负结果 |

**P2 配对比较**　同为 batch 4、seed 0，按 P2 版减标准版计算。640 下（E1 − B0-b4-s0）mAP50 为 +0.001，注射器 AP50 为 +0.189，头端为 −0.092，短刷按三位小数持平。960 下（E12 − E2）三类 AP50 分别变化 +0.305、−0.011、+0.005。两组中注射器均提高，头端均降低。每个配置只有一次结果，尚不能判断统计显著性。原 B0 使用 batch 16，单独保留作历史参照。

| 12-10 | E3 | RTX 4090 | **0.198**(切片) | hand 0.521 / ctrl 0.271 / mid 0.245 / syr 0.086 / distal 0.052 / brush 0.011;AP_small 0.034 | 同脚本整图 mAP50 0.342、mAP50-95 0.113、AP_small 0.054、FPS 125;切片 FPS 23、参数 9.43M。tile 320、overlap 0.25、val 全量 5173。六类 AP@0.5 全部下降。主表 B0 的 0.377 来自 `model.val()`,与这一列不是同一次推理。**解读:负结果 = 整图@640 训练与 tile@320 推理的尺度分布错配,佐证 E1(网络内尺度处理)优于无重训练盲切片;论文写为"slicing without retraining is not free"** |
