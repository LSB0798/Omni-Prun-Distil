#!/bin/bash

# 可选：设置特定的运行环境
# source /path/to/conda/etc/profile.d/conda.sh  # 初始化Conda
# conda activate your_env_name                   # 激活特定环境

LOG_FILE="train.log"

{
    echo "=== 任务开始于: $(date) ==="
    
    # 你的主任务逻辑
    for index in {0..10}; do
        source_file="/data2/lishuaibing/Qwen3-Omni/dump_data/intermediate_inputs_${index}.pt"
        target_file="/data2/lishuaibing/Qwen3-Omni/dump_data1/"
        
        if [ -f "$source_file" ]; then
            cp "$source_file" "$target_file"
            echo "✓ 已移动: intermediate_inputs_${index}.pt"
        else
            echo "✗ 不存在: intermediate_inputs_${index}.pt"
        fi

        source_file="/data2/lishuaibing/Qwen3-Omni/dump_data/intermediate_outputs_${index}.pt"
        target_file="/data2/lishuaibing/Qwen3-Omni/dump_data1/"
        
        if [ -f "$source_file" ]; then
            cp "$source_file" "$target_file"
            echo "✓ 已移动: intermediate_outputs_${index}.pt"
        else
            echo "✗ 不存在: intermediate_outputs_${index}.pt"
        fi
    done
    
    echo "=== 任务结束于: $(date) ==="
} > "${LOG_FILE}" 2>&1 &

# 提示用户任务已在后台启动
echo "文件移动任务已在后台启动，日志正在写入: ${LOG_FILE}"
echo "你可以使用以下命令监控日志: tail -f ${LOG_FILE}"
echo "或检查进程状态: ps aux | grep \"$0\""