#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 || ! $2 =~ ^[0-9]+$ || ( $# -eq 3 && $3 != --smoke ) ]]; then
    printf '用法: bash run_e_series.sh {E1|E2|E12} GPU编号 [--smoke]\n' >&2
    exit 1
fi

experiment=$1
gpu=$2
case "$experiment" in
    E1)  model=models/yolo11s-p2.yaml; size=640 ;;
    E2)  model=yolo11s.pt; size=960 ;;
    E12) model=models/yolo11s-p2.yaml; size=960 ;;
    *) printf '未知实验: %s\n' "$experiment" >&2; exit 1 ;;
esac

run=$experiment
train_args=()
if [[ ${3:-} == --smoke ]]; then
    run="$experiment-smoke"
    train_args+=(--epochs 1)
fi
if [[ -n ${SCOPEPATROL_BATCH:-} ]]; then
    train_args+=(--batch "$SCOPEPATROL_BATCH")
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
dataset=../cleansight-yolo/unified_6cls
if [[ ! -s "$dataset/data.yaml" || ! -s yolo11s.pt || ! -s "$model" ]]; then
    printf '缺少数据配置、模型结构或预训练权重，请检查 %s/data.yaml、%s 和 pipeline/yolo11s.pt\n' "$dataset" "$model" >&2
    exit 1
fi
for split in train val; do
    for kind in images labels; do
        directory="$dataset/$kind/$split"
        if [[ ! -d "$directory" || -z $(find -L "$directory" -maxdepth 1 -type f -print -quit) ]]; then
            printf '数据目录缺失或为空: %s\n' "$directory" >&2
            exit 1
        fi
    done
done

# 用 UUID 对应 nvidia-smi 的物理卡编号，训练和验证都只看到同一张卡。
gpu_uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
python -c 'import torch; exit(0 if torch.cuda.is_available() else "PyTorch 无法使用指定的 CUDA GPU")'

run_dir="runs/$run"
mkdir -p runs
if ! mkdir -- "$run_dir"; then
    printf '无法创建 %s，请检查目录权限或已有实验记录\n' "$run_dir" >&2
    exit 1
fi

python -u 01_train.py unified_6cls --model "$model" --weights yolo11s.pt \
    --imgsz "$size" --exp "$run" --device 0 "${train_args[@]}" 2>&1 | tee "$run_dir/console.log"
if [[ ! -s "$run_dir/weights/best.pt" ]]; then
    printf '训练未生成 %s/weights/best.pt\n' "$run_dir" >&2
    exit 1
fi

validation_status=0
python -u 02_validate.py "$run" 2>&1 | tee -a "$run_dir/console.log" || validation_status=$?
if [[ ! -s "$run_dir/acceptance_report.md" ]]; then
    printf '验证未生成 %s/acceptance_report.md\n' "$run_dir" >&2
    exit 1
fi
if [[ $validation_status == 2 ]]; then
    printf '验证已完成，%s 未达到验收阈值。指标见验收报告。\n' "$run"
elif [[ $validation_status != 0 ]]; then
    exit "$validation_status"
fi
