#!/usr/bin/env python3
"""
噪声感知训练(创新点②,实验 C2):利用 keyflags 的关键帧/插值帧标记。

路径 A(数据级,零风险,先跑):build_filtered_dataset() 只保留关键帧框
占比 ≥ 阈值(或无框)的图像,生成 unified_6cls_kf 系列数据集。纯标准库,
任何 ultralytics 版本可用。

路径 B(loss 级,实验性,需 GPU smoke test):KeyflagDataset 提供每图关键帧占比,
NoiseAwareLoss 对插值帧图像的三项损失乘 w = fk*1 + (1-fk)*lambda。
按 ultralytics 8.4 的 v8DetectionLoss / BboxLoss 转写。上卡先跑:
    python 01_train.py unified_6cls --noise-aware --exp C2b-smoke --epochs 1 --batch 4
"""
import shutil
from pathlib import Path

import torch

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.loss import v8DetectionLoss, BboxLoss, make_anchors
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist

# 路径 A(数据级过滤)抽出到纯标准库模块,本地无需 torch 即可运行:
from utils.kf_filter import keyframe_fraction, build_filtered_dataset


# ---------------------------------------------------------------- 路径 B

class KeyflagDataset(YOLODataset):
    """训练集用:扫描每图关键帧占比,存入类级 kfw_map 供 loss 查询。"""

    kfw_map = {}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        missing_label = missing_flag = boxed = 0
        for lb in self.labels:
            if not isinstance(lb, dict):
                continue
            im = lb.get("im_file")
            if not im:
                continue
            p = Path(str(im))
            # images/<split>/<frame>.jpg → <group>/labels/<split> 与同级 keyflags/<split>
            lbl = p.parents[2] / "labels" / p.parent.name / (p.stem + ".txt")
            flags_root = p.parents[3] / "keyflags"
            flag = flags_root / p.parent.name / (p.stem + ".txt")
            if not lbl.exists():
                missing_label += 1
                continue
            if lbl.stat().st_size > 0:
                boxed += 1
                if not flag.exists():
                    missing_flag += 1
            self.kfw_map[str(p.resolve())] = keyframe_fraction(lbl, flags_root)
        KeyflagDataset.kfw_map.update(self.kfw_map)
        weights = [fk + (1.0 - fk) * NoiseAwareLoss.lam for fk in self.kfw_map.values()]
        below = sum(w < 1.0 - 1e-9 for w in weights)
        print(f"keyflags: mapped {len(self.kfw_map)} boxed {boxed} "
              f"missing_label {missing_label} missing_flag {missing_flag} "
              f"weight<1 {below}/{len(weights)} lam={NoiseAwareLoss.lam}")


class NoiseAwareBboxLoss(BboxLoss):
    """BboxLoss 的噪声感知版:每图权重乘进 box/dfl 的 weight。签名对齐 8.4。"""

    img_w = None            # (bs,) 每图权重,由 NoiseAwareLoss 每批注入

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask, imgsz, stride):
        fg_idx = fg_mask.nonzero(as_tuple=True)
        weight = target_scores[fg_idx].sum(-1, keepdim=True)
        if self.img_w is not None and fg_idx[0].numel():
            weight = weight * self.img_w[fg_idx[0]].to(weight.dtype).unsqueeze(-1)
        iou = bbox_iou(pred_bboxes[fg_idx], target_bboxes[fg_idx], xywh=False, CIoU=True)
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum
        if self.dfl_loss is not None:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(
                pred_dist[fg_idx].view(-1, self.dfl_loss.reg_max),
                target_ltrb[fg_idx]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2].div_(imgsz[1])
            target_ltrb[..., 1::2].div_(imgsz[0])
            pred_dist = pred_dist * stride
            pred_dist[..., 0::2].div_(imgsz[1])
            pred_dist[..., 1::2].div_(imgsz[0])
            loss_dfl = (
                torch.nn.functional.l1_loss(
                    pred_dist[fg_idx], target_ltrb[fg_idx], reduction="none"
                ).mean(-1, keepdim=True) * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum
        return loss_iou, loss_dfl


class NoiseAwareLoss(v8DetectionLoss):
    """路径 B 主 loss:v8DetectionLoss 转写,注入每图噪声权重。"""

    lam = 0.5                # 插值帧权重 λ

    def __init__(self, model):
        super().__init__(model)
        self.bbox_loss = NoiseAwareBboxLoss(self.reg_max).to(self.device)
        self._logged_weights = False

    def _img_weights(self, batch, bs, dtype):
        w = torch.ones(bs, device=self.device, dtype=dtype)
        files = batch.get("im_file") if isinstance(batch, dict) else None
        missing = 0
        if files:
            for i, f in enumerate(files):
                fk = KeyflagDataset.kfw_map.get(str(Path(str(f)).resolve()))
                if fk is None:
                    missing += 1
                    fk = 1.0
                w[i] = fk + (1.0 - fk) * self.lam
        if not self._logged_weights:
            vals = [float(x) for x in w.detach().cpu()]
            print(f"noise weights first batch: {vals} missing_lookup {missing} lam={self.lam}")
            self._logged_weights = True
        return w

    def get_assigned_targets_and_loss(self, preds, batch, **assign_kwargs):
        assigned, loss, items = super().get_assigned_targets_and_loss(preds, batch, **assign_kwargs)
        # 父类已经算完未加权 loss。这里按同一套 8.4 目标重算，并乘上每图权重。
        fg_mask, _, target_bboxes, anchor_points, stride_tensor = assigned
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
            **assign_kwargs,
        )
        target_scores_sum = target_scores.sum().clamp_(min=1)
        w = self._img_weights(batch, batch_size, dtype)
        self.bbox_loss.img_w = w
        bce_loss = self.bce(pred_scores, target_scores.to(dtype))
        if self.class_weights is not None:
            bce_loss *= self.class_weights
        bce_loss = bce_loss * w.view(-1, 1, 1)
        loss = torch.zeros(3, device=self.device)
        loss[1] = bce_loss.sum() / target_scores_sum
        loss[0], loss[2] = self.bbox_loss(
            pred_distri,
            pred_bboxes,
            anchor_points,
            target_bboxes / stride_tensor,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride_tensor,
        )
        loss[0].mul_(self.hyp.box)
        loss[1].mul_(self.hyp.cls)
        loss[2].mul_(self.hyp.dfl)
        assigned = (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor)
        return assigned, loss, dict(zip(self.loss_names, loss.detach()))


class NoiseAwareTrainer(DetectionTrainer):
    """路径 B 的 trainer:训练集换 KeyflagDataset,criterion 换 NoiseAwareLoss。"""

    lam = 0.5

    def get_model(self, cfg=None, weights=None, verbose=True):
        NoiseAwareLoss.lam = self.lam
        return super().get_model(cfg, weights, verbose)

    def _setup_train(self):
        super()._setup_train()
        from ultralytics.utils.torch_utils import unwrap_model
        raw = unwrap_model(self.model)
        crit = NoiseAwareLoss(raw)
        crit.lam = self.lam
        raw.criterion = crit
        raw.init_criterion = lambda: crit

    def build_dataset(self, img_path, mode="train", batch=None):
        if mode != "train":                              # val/test 走默认
            return super().build_dataset(img_path, mode, batch)
        return KeyflagDataset(
            data=self.data,
            img_path=img_path,
            batch_size=batch or self.args.batch,
            augment=True,
            hyp=self.args,
            rect=False,
            cache=None,
            stride=32,
            pad=0.0,
            prefix="train: ",
            task="detect",
            classes=self.args.classes,
        )
