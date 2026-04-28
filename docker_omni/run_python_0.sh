#!/bin/bash

rm -rf ./logs/

PYTHON_FILE="$1"
export CUDA_VISIBLE_DEVICES=0,1
# 创建日志目录（如果不存在）
LOG_DIR="./logs"
mkdir -p "$LOG_DIR"

# 生成带时间戳的日志文件名
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="$LOG_DIR/$(basename "$PYTHON_FILE" .py)_$TIMESTAMP.log"

python -u "$PYTHON_FILE" > "$LOG_FILE" 2>&1 &


