# C2b 单轮检查

只记录能否跑通，不作为 AP 结果。

- 命令：`python 01_train.py unified_6cls --noise-aware --lam 0.5 --epochs 1 --batch 4 --exp C2b-smoke`
- 设备：RTX 4090，ultralytics 8.4.226
- 路径：训练图对应 `unified_6cls/labels/train` 和 `cleansight-yolo/keyflags/train`
- 有框样本：23196/23196 找到标签和标记
- λ=0.5：权重范围 0.5–1.0，小于 1 的有 22276/23196
- λ=1.0：权重全部为 1
- 混合样本 `00_218f9117-cli_000025`：关键帧比例 0.5，λ=0.5 时权重 0.75
- 第一批实际权重：0.625、0.583、0.667、1.0，查找缺失 0
- 拼图增强保留第一张图的 `im_file`，整帧权重来自这张图
- 1 epoch 完成，`weights/best.pt` 已保存，训练结束时重新加载并完成验证
