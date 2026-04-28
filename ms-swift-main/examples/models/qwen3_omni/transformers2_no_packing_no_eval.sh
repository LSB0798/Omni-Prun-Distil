# 2 * 48GiB
# mcore shell: https://github.com/modelscope/ms-swift/blob/main/examples/megatron/multimodal/omni/moe.sh
MAX_PIXELS=1003520 \
VIDEO_MAX_PIXELS=50176 \
FPS_MAX_FRAMES=12 \
CUDA_VISIBLE_DEVICES=0,1 \
swift sft \
    --model /data2/lishuaibing/Qwen3-Omni/docker_omni/qwen3_omni_saved_24/ \
    --dataset '/data2/lishuaibing/AI-ModelScope/VideoChatGPT:Generic#2000' \
                '/data2/lishuaibing/AI-ModelScope/VideoChatGPT:Temporal#1000' \
                '/data2/lishuaibing/AI-ModelScope/VideoChatGPT:Consistency#1000' \
                '/data/lishuaibing/dataset/AI-ModelScope/alpaca-gpt4-data-zh#2000' \
		        '/data2/lishuaibing/AI-ModelScope/alpaca-gpt4-data-en#2000' \
    --load_from_cache_file false \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --attn_impl flash_attn \
    --learning_rate 5e-5 \
    --weight_decay 0.01 \
    --packing false \
    --gradient_accumulation_steps 4 \
    --gradient_checkpointing true \
    --save_steps 30 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 4096 \
    --output_dir output \
    --warmup_ratio 0.0 \
    --dataset_num_proc 1 \
    --train_dataloader_shuffle True \
    --seed 42 \
    --data_seed 42 \
    --dataloader_num_workers 0 \
     --train_type full \
    --freeze_parameters \
        thinker.model.layers.*.self_attn.* \
        thinker.model.layers.*.input_layernorm.* \
        thinker.model.layers.*.post_attention_layernorm.* \
        thinker.model.norm.* \
        thinker.model.embed_tokens.* \
        thinker.audio_tower.* \
        thinker.visual.* \
        talker.* \
        code2wav.* \
    --trainable_parameters \
        thinker.model.layers.*.mlp.experts.* \
        thinker.model.layers.*.mlp.gate.* \
    > train.log 2>&1 &

# /data2/lishuaibing/Qwen3-Omni/docker_omni/qwen3_omni_saved/
# --model /data/lishuaibing/Qwen3-Omni-30B-A3B-Instruct/ \

# 固定数据随机性
# --shuffle False \               # 👈 关键：禁用 shuffle
# --seed 42 \                     # 👈 固定全局随机种子
# --data_seed 42 \                # 👈 固定数据加载种子（如果支持）
# --dataloader_num_workers 0 \    # 👈 建议设为 0，避免多进程引入非确定性 此前为 --dataloader_num_workers 4

# 之前的参数设置
# --learning_rate 0.0 \           # 学习率设为0（即使有更新也无变化）
# --weight_decay 0.0 \            # 权重衰减设为0
# --warmup_ratio 0.0 \            # 禁用warmup
# --lora_alpha 32 \

# 控制lora的约束
# --lora_alpha 0 \                # 核心：将LoRA缩放因子设为0，增量项直接归零，LoRA 的最终增量是α * (A@B@x) / rank，当α=0时，无论A/B是什么值，增量项都为 0，输出完全等于原始权重W_0 x。
# --init_strategy zero \           # 核心：LoRA矩阵A/B初始化为全0（双重保障），强制 LoRA 的低秩矩阵A（输入投影）和B（输出投影）初始化为全 0 矩阵，即使α非 0（误配），增量项也为 0。
# --freeze_parameters all \       # 冻结所有参数（包括LoRA层，防止意外更新），冻结包括 LoRA 层在内的所有参数，确保A/B矩阵不会被意外更新（比如脚本有漏控逻辑时）。
# --target_modules all-linear \   # 与训练一致，但冻结后无更新

# /data2/lishuaibing/Qwen3-Omni-30B-A3B-Instruct/
# --model /data2/lishuaibing/Qwen3-Omni/docker_omni/qwen3_omni_saved/ \
# /data/lishuaibing/Qwen3-Omni-30B-A3B-Instruct/

# --resume_from_checkpoint /data/lishuaibing/Qwen3-Omni/output/v1-20251222-113521/checkpoint-200 \

# --dataset '/data2/lishuaibing/AI-ModelScope/VideoChatGPT:Generic#2000' \ ['Consistency', 'Generic', 'Temporal']
# --dataset '/data2/lishuaibing/AI-ModelScope/VideoChatGPT:Generic#2000' \

# for remove eval
# --eval_steps 50 \  ---remove
# --split_dataset_ratio 0.01 \ ---remove
# --per_device_eval_batch_size 1 \ ---remove
