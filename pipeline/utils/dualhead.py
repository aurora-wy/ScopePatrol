#!/usr/bin/env python3
"""
解耦双检测头(实验 D):DualDetect 模块 + DecoupledLoss + DecoupledTrainer。

结构:单 backbone/neck 输出 P2-P5 → 两个 ultralytics Detect 头:
  head_large(P3,P4,P5): hand / scope_control_body / scope_mid_section(统一类 0-2)
  head_small(P2,P3,P4): syringe / scope_distal_end / short_brush(统一类 3-5,内部映射 0-2)
两个头各自独立 assigner + v8 loss;推理时小目标类分数写入 6 维输出第 3-5 列,拼接走标准 NMS。

⚠️ 研究代码,本机无 GPU 未实跑。smoke test(先跑这个!):
    python 01_train.py unified_6cls --model models/yolo11s-decoupled.yaml --exp D-smoke --epochs 1 --batch 4
  通过标准:能完成 1 epoch、02_validate.py 能出 mAP。针对 ultralytics 8.3.x,
  大版本升级后 parse_model / criterion 接口可能变化,需复核。

已知限制:val 阶段的 loss 数值来自双头拆分,可能与单头不可直接比;以 mAP 为准。
"""
import types

import torch
import torch.nn as nn

import ultralytics.nn.tasks as tasks
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.heads import Detect
from ultralytics.utils.loss import v8DetectionLoss

CLASSES_LARGE = (0, 1, 2)   # hand, scope_control_body, scope_mid_section
CLASSES_SMALL = (3, 4, 5)   # syringe, scope_distal_end, short_brush


class DualDetect(nn.Module):
    """两个 Detect 的组合;输入特征顺序 [P2, P3, P4, P5]。"""

    def __init__(self, nc=6, ch=()):
        super().__init__()
        assert len(ch) == 4, f'DualDetect 期望 4 路输入 [P2,P3,P4,P5],得到 {len(ch)}'
        self.nc = nc
        self.head_large = Detect(nc=3, ch=list(ch[1:]))   # P3,P4,P5
        self.head_small = Detect(nc=3, ch=list(ch[:3]))   # P2,P3,P4

    def forward(self, x):
        if self.training:
            x_s = self.head_small([x[0], x[1], x[2]])
            x_l = self.head_large([x[1], x[2], x[3]])
            return x_s, x_l
        y_s, x_s = self.head_small([x[0], x[1], x[2]])
        y_l, x_l = self.head_large([x[1], x[2], x[3]])
        # 解码输出 (b, n, 5+3) → 6 类拼接:(box4+conf, large_scores(3) 或 zeros, small_scores(3) 或 zeros)
        b = y_s.shape[0]
        z = torch.zeros
        y_s6 = torch.cat([y_s[..., :5], z(b, y_s.shape[1], 3, device=y_s.device, dtype=y_s.dtype), y_s[..., 5:]], -1)
        y_l6 = torch.cat([y_l[..., :5], y_l[..., 5:], z(b, y_l.shape[1], 3, device=y_l.device, dtype=y_l.dtype)], -1)
        y = torch.cat([y_s6, y_l6], 1)
        return y, (x_s, x_l)


class _LossShim(nn.Module):
    """让 v8DetectionLoss 把单个 Detect 头当作"整个模型"(它只读 model[-1] 的 stride/nc)。"""

    def __init__(self, hyp, detect):
        super().__init__()
        self.d = detect
        self.model = [detect]
        self.args = hyp


class DecoupledLoss:
    """统一 6 类目标拆成大/小两组,分别喂给两个 v8 loss,再相加(除 2 保持梯度尺度)。"""

    def __init__(self, model):
        hyp = model.args
        self.crit_large = v8DetectionLoss(_LossShim(hyp, model.model[-1].head_large))
        self.crit_small = v8DetectionLoss(_LossShim(hyp, model.model[-1].head_small))

    def __call__(self, preds, batch):
        x_s, x_l = preds   # training: (raw feats small, raw feats large)
        cls = batch["cls"].view(-1)
        m_l = cls < 3
        m_s = ~m_l

        def sub_batch(mask, shift):
            b = {k: v for k, v in batch.items() if not isinstance(v, (list, str))}
            b["cls"] = (batch["cls"][mask] - shift).reshape(-1, 1)
            b["bboxes"] = batch["bboxes"][mask]
            b["batch_idx"] = batch["batch_idx"][mask]
            return b

        loss_l, items_l = self.crit_large(x_l, sub_batch(m_l, 0))
        loss_s, items_s = self.crit_small(x_s, sub_batch(m_s, 3))
        return (loss_l + loss_s) / 2.0, items_l + items_s


class DecoupledTrainer(DetectionTrainer):
    """训练 D 实验:接管 criterion(双头 loss)。"""

    _weights = None

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights or self._weights, verbose)
        crit = DecoupledLoss(model)
        model.criterion = crit
        model.init_criterion = lambda: crit   # 实例属性遮蔽方法,validator 也能拿到
        return model


def register():
    """把 DualDetect 注册进 parse_model 的名字空间(yaml 里才能用)。"""
    tasks.DualDetect = DualDetect
    return DualDetect


register()
