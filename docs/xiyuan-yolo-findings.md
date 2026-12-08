# 曦源 YOLO 实现调研(2026-12-08,拉取最新远程后)

来源:Cleansight_models(feat/yolo-optimize 分支 + EXPERIMENTS/per_class_report.md)、CleanSightBackend(dev)。

## 1. 对照结论:我们 B0 不差

| 口径 | hand | ctrl | mid | syr | distal | brush |
|---|---|---|---|---|---|---|
| 曦源生产 v1(registry eval) | 0.773 | 0.125 | 0.668 | — | — | — |
| 曦源探针最优(2000图@8ep) | 0.860 | 0.617 | 0.501 | 0.483 | 0.180 | 0.002 |
| 我们 B0(全量) | 0.802 | 0.577 | 0.415 | 0.352 | 0.112 | 0.006 |

小目标低是任务固有难度(曦源生产同样不达标)→ 论文动机成立,不要被绝对数字吓到。

## 2. 曦源的架构答案:P/R<0.3 的类淘汰出 YOLO,转 ROI 分类融合

- 决策工具:benchmark.cli.analyze(阈值 0.3,自动生成裁剪数据集)
- 融合:GT 框裁 ROI 作正样本 + 随机背景负样本,骨干 resnet/efficientnet/mobilenet,后演进到 DINOv2 特征
- Backend 部署:clean_small 只保留 3 类(syringe/air_gun/distal_end),conf 0.25/iou 0.45
- 论文用法:discussion 引作"单阶段检测天花板"证据;我们的 E1/E12 回答 1280+P2 能否推迟淘汰

## 3. 可直接借鉴的实验线索

- **mosaic_off 对 distal_end 有利**(探针 0.180 vs default 0.153):mosaic 拼图把小目标再缩小 → **新增 E4 消融:--mosaic 0**
- strong 增强对 syringe 有利(0.483);copy_paste 预设针对稀有类 = 我们 TODO 的 A3
- 他们的小目标预设 small_s_1280_p2 / small_m_1280 **从未跑出正式数字** → 我们 E1+E2 的结果可回赠曦源
- 大模型冲刺预设:yolo11m + 960 + 强增强 + cos lr + label smoothing(预算够时的升级路线)

## 4. 推理侧参数(Backend 生产)

conf 0.25~0.3 / iou 0.45,与 ultralytics 默认 PR 曲线口径不同;论文 FPS/部署讨论可引用。
