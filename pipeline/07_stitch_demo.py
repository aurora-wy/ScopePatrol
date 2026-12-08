#!/usr/bin/env python3
"""
demo 回拼视频(答辩演示):文件名自带视频 ID + 帧号(cli_XXXXXX 或 tNN_XXXXXX),
按视频分组、帧号排序还原时间序列,逐帧画检测框后编码成视频。
fps 按源视频/stride 估计 ≈ 7.5(stride=4 @30fps;红线:别把 fps 当训练参数改)。

用法(pipeline/ 下,卡上跑):
    python 07_stitch_demo.py runs/B0/weights/best.pt \
        --video b004acff --split val --out runs/B0/demo.mp4
    (用 train/val 段做 demo;test 画面只留给最终报告)
"""
import argparse
import re
from pathlib import Path

from utils.common import DATASETS, RUNS

NAMES = ["hand", "scope_control_body", "scope_mid_section",
         "syringe", "scope_distal_end", "short_brush"]


def frame_index(stem):
    m = re.search(r"(?:cli_|t\d+_)(\d+)", stem)
    return int(m.group(1)) if m else 0


def collect(video_key, split):
    root = DATASETS / "unified_6cls" / "images" / split
    hits = [p for p in root.glob("*.jpg") if video_key in p.stem]
    return sorted(hits, key=lambda p: frame_index(p.stem))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--video", required=True, help="视频关键字(文件名片段,如 b004acff 或 t99)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=float, default=7.5, help="源fps/stride,30fps@stride4≈7.5")
    ap.add_argument("--max-frames", type=int, default=1200)
    args = ap.parse_args()

    frames = collect(args.video, args.split)[:args.max_frames]
    if not frames:
        raise SystemExit(f"没找到匹配 '{args.video}' 的帧(split={args.split})")
    print(f"{len(frames)} frames, {args.fps} fps")

    from ultralytics import YOLO
    import cv2
    model = YOLO(args.weights)
    out_path = args.out or str(RUNS / Path(args.weights).parent.parent.name /
                                f"demo_{args.video}_{args.split}.mp4")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    first = cv2.imread(str(frames[0]))
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                         args.fps, (first.shape[1], first.shape[0]))
    for i, f in enumerate(frames):
        im = cv2.imread(str(f))
        r = model.predict(str(f), verbose=False)[0]
        for b in r.boxes:
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0])
            c = int(b.cls)
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 230), 2)
            cv2.putText(im, f"{NAMES[c]} {float(b.conf):.2f}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 230), 1)
        vw.write(im)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(frames)}")
    vw.release()
    print(f"\nwritten: {out_path}")


if __name__ == "__main__":
    main()
