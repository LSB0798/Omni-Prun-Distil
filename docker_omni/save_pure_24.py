import soundfile as sf
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info
import torch
import os
import json
from collections import OrderedDict
"""
该蒸馏问题在于专家裁剪之后，没有进行0-23重排序
同时没有重新初始化路由器
"""

all_layers_expert_usage = {
    'layer_0': [4, 13, 21, 24, 27, 28, 30, 32, 33, 38, 41, 50, 69, 72, 75, 83, 93, 95, 104, 106, 107, 111, 124, 127], 
    'layer_1': [3, 7, 9, 19, 34, 39, 46, 48, 50, 58, 60, 61, 62, 74, 75, 76, 78, 83, 91, 96, 99, 107, 110, 123], 
    'layer_2': [4, 9, 14, 31, 46, 47, 51, 52, 55, 56, 62, 71, 72, 77, 84, 93, 94, 100, 104, 107, 116, 117, 119, 122], 
    'layer_3': [1, 3, 6, 7, 10, 11, 16, 21, 22, 24, 26, 27, 31, 40, 62, 64, 70, 77, 89, 92, 106, 121, 122, 127], 
    'layer_4': [2, 10, 13, 14, 22, 23, 26, 32, 39, 40, 46, 47, 52, 67, 70, 74, 76, 77, 85, 90, 98, 105, 107, 116], 
    'layer_5': [6, 8, 17, 22, 34, 38, 44, 49, 61, 66, 73, 75, 78, 80, 84, 97, 101, 107, 108, 110, 111, 116, 125, 126], 
    'layer_6': [3, 8, 10, 13, 23, 24, 27, 29, 38, 42, 44, 52, 54, 55, 56, 58, 75, 79, 86, 87, 91, 105, 125, 127], 
    'layer_7': [1, 2, 18, 20, 24, 26, 32, 45, 48, 49, 51, 59, 62, 67, 70, 75, 77, 87, 92, 95, 108, 109, 112, 127], 
    'layer_8': [8, 24, 27, 36, 38, 39, 44, 47, 57, 61, 78, 80, 84, 90, 95, 98, 103, 105, 107, 109, 114, 116, 122, 126], 
    'layer_9': [0, 1, 2, 22, 28, 32, 35, 39, 43, 48, 49, 52, 65, 81, 94, 96, 97, 99, 108, 110, 122, 124, 125, 127], 
    'layer_10': [3, 9, 16, 24, 25, 33, 35, 40, 52, 53, 61, 64, 69, 75, 87, 96, 98, 103, 107, 110, 112, 119, 120, 123], 
    'layer_11': [3, 8, 16, 21, 23, 29, 33, 36, 40, 43, 52, 58, 61, 71, 79, 98, 101, 105, 106, 107, 108, 111, 115, 125], 
    'layer_12': [9, 24, 36, 38, 39, 42, 43, 46, 52, 53, 54, 56, 63, 65, 73, 75, 87, 97, 99, 100, 109, 110, 112, 113], 
    'layer_13': [0, 2, 4, 10, 18, 24, 26, 38, 60, 71, 73, 75, 78, 79, 89, 91, 95, 101, 103, 104, 107, 111, 124, 127], 
    'layer_14': [4, 11, 12, 20, 23, 34, 39, 44, 61, 63, 71, 76, 79, 80, 89, 91, 99, 100, 107, 109, 110, 115, 116, 123], 
    'layer_15': [1, 2, 8, 16, 17, 24, 38, 49, 55, 59, 67, 70, 77, 85, 87, 90, 91, 95, 96, 98, 104, 121, 122, 127], 
    'layer_16': [2, 11, 22, 26, 42, 45, 50, 55, 65, 70, 71, 75, 78, 79, 81, 82, 83, 89, 91, 92, 102, 103, 115, 123], 
    'layer_17': [6, 14, 17, 18, 19, 21, 28, 35, 45, 46, 49, 55, 65, 68, 84, 85, 92, 106, 110, 112, 122, 123, 124, 127], 
    'layer_18': [2, 8, 10, 13, 15, 16, 23, 38, 42, 52, 53, 54, 58, 63, 65, 71, 75, 84, 91, 95, 105, 106, 125, 127], 
    'layer_19': [1, 2, 18, 20, 26, 32, 45, 48, 49, 51, 59, 62, 65, 70, 75, 87, 93, 99, 108, 109, 112, 115, 126, 127], 
    'layer_20': [5, 8, 12, 17, 27, 38, 44, 47, 57, 61, 65, 78, 80, 84, 95, 101, 103, 105, 107, 109, 121, 122, 124, 126], 
    'layer_21': [0, 1, 2, 9, 10, 12, 38, 43, 49, 52, 64, 69, 71, 92, 94, 96, 97, 99, 103, 108, 110, 122, 124, 127], 
    'layer_22': [2, 9, 11, 23, 25, 35, 40, 52, 56, 61, 64, 69, 75, 78, 84, 85, 87, 92, 96, 98, 103, 105, 112, 120], 
    'layer_23': [7, 14, 16, 23, 24, 29, 30, 33, 40, 43, 49, 52, 61, 65, 67, 79, 98, 101, 105, 107, 111, 118, 120, 125], 
    'layer_24': [9, 11, 15, 20, 24, 26, 36, 37, 38, 39, 40, 42, 43, 53, 54, 56, 65, 75, 87, 96, 99, 108, 109, 113], 
    'layer_25': [2, 15, 24, 25, 26, 28, 32, 53, 58, 71, 73, 77, 78, 82, 91, 95, 99, 101, 102, 103, 104, 109, 111, 124], 
    'layer_26': [17, 20, 21, 23, 34, 44, 46, 48, 59, 61, 62, 73, 76, 80, 82, 90, 99, 100, 101, 107, 109, 110, 114, 115], 
    'layer_27': [1, 2, 8, 16, 17, 21, 24, 27, 49, 55, 59, 69, 70, 77, 87, 95, 98, 101, 104, 107, 109, 121, 122, 127], 
    'layer_28': [2, 22, 26, 29, 41, 44, 50, 63, 70, 71, 75, 78, 81, 82, 83, 89, 91, 102, 105, 108, 111, 115, 118, 123], 
    'layer_29': [1, 14, 17, 18, 21, 38, 49, 55, 65, 68, 74, 76, 84, 85, 96, 99, 100, 106, 110, 112, 115, 122, 123, 127], 
    'layer_30': [3, 6, 10, 15, 16, 18, 23, 27, 29, 42, 52, 53, 54, 58, 62, 75, 84, 91, 94, 95, 105, 112, 125, 127], 
    'layer_31': [2, 18, 20, 26, 32, 35, 45, 46, 48, 51, 59, 62, 70, 74, 75, 81, 87, 99, 108, 109, 112, 114, 126, 127], 
    'layer_32': [5, 12, 17, 24, 27, 47, 48, 54, 57, 61, 65, 76, 78, 80, 101, 103, 105, 107, 113, 117, 121, 123, 124, 125], 
    'layer_33': [0, 10, 15, 18, 28, 32, 34, 35, 38, 41, 43, 46, 47, 49, 61, 73, 92, 94, 99, 108, 110, 122, 124, 125], 
    'layer_34': [3, 9, 11, 22, 23, 24, 28, 35, 40, 51, 54, 56, 61, 66, 69, 75, 87, 92, 96, 98, 103, 105, 120, 127], 
    'layer_35': [6, 9, 10, 13, 21, 23, 24, 25, 30, 40, 58, 65, 66, 71, 73, 101, 107, 110, 111, 114, 118, 120, 123, 125], 
    'layer_36': [11, 20, 24, 26, 34, 36, 38, 39, 40, 47, 48, 52, 53, 56, 65, 66, 75, 78, 96, 101, 106, 110, 112, 113], 
    'layer_37': [2, 13, 24, 26, 44, 52, 60, 61, 71, 72, 73, 74, 75, 78, 84, 86, 89, 91, 95, 102, 104, 111, 114, 124], 
    'layer_38': [2, 7, 11, 17, 18, 26, 40, 43, 59, 61, 62, 70, 71, 73, 80, 90, 92, 99, 103, 110, 114, 115, 119, 127], 
    'layer_39': [0, 2, 16, 24, 25, 55, 59, 70, 77, 84, 87, 89, 90, 91, 96, 98, 100, 105, 107, 109, 110, 112, 118, 124], 
    'layer_40': [2, 3, 22, 26, 28, 29, 35, 50, 62, 63, 71, 77, 78, 81, 82, 87, 89, 91, 92, 95, 100, 115, 118, 123], 
    'layer_41': [13, 14, 18, 21, 28, 35, 36, 45, 46, 49, 56, 63, 65, 68, 74, 76, 81, 84, 85, 99, 100, 109, 119, 124], 
    'layer_42': [2, 4, 32, 33, 38, 42, 43, 59, 65, 66, 70, 75, 77, 78, 88, 91, 92, 95, 100, 109, 119, 120, 125, 127], 
    'layer_43': [2, 7, 11, 12, 15, 21, 32, 39, 41, 47, 51, 55, 56, 60, 61, 69, 75, 78, 79, 94, 99, 104, 118, 123], 
    'layer_44': [11, 12, 23, 26, 27, 35, 42, 47, 48, 54, 56, 62, 63, 67, 68, 76, 84, 88, 94, 95, 101, 107, 109, 113], 
    'layer_45': [16, 17, 21, 28, 31, 32, 43, 47, 48, 67, 72, 73, 76, 78, 86, 88, 92, 94, 97, 101, 113, 119, 124, 127], 
    'layer_46': [3, 11, 28, 31, 33, 43, 45, 46, 48, 49, 54, 66, 67, 74, 79, 84, 89, 92, 97, 99, 107, 109, 110, 114], 
    'layer_47': [8, 14, 17, 20, 23, 34, 36, 37, 39, 47, 54, 57, 63, 73, 80, 82, 83, 105, 114, 117, 120, 123, 124, 127]}

# ========================================================================================================================= #
# ======================================================== 加载模型 ======================================================== #
# ========================================================================================================================= #
MODEL_PATH = "/data2/lishuaibing/Qwen3-Omni-30B-A3B-Instruct/"
SAVE_PATH = "./qwen3_omni_saved"  # 自定义保存路径
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    dtype="auto",
    # device_map="auto",
    attn_implementation="flash_attention_2",
    trust_remote_code=True,
)

# ========================================================================================================================= #
# ======================================================== 推理部分 ======================================================== #
# ========================================================================================================================= #
processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "/data/lishuaibing/Qwen3-Omni/docker_omni/demo/cars.jpg"},
            {"type": "audio", "audio": "/data/lishuaibing/Qwen3-Omni/docker_omni/demo/cough.wav"},
            {"type": "text", "text": "What can you see and hear? Answer in one short sentence."}
        ],
    },
]

# Set whether to use audio in video
USE_AUDIO_IN_VIDEO = True

# Preparation for inference
text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

audios, images, videos = process_mm_info(conversation, use_audio_in_video=USE_AUDIO_IN_VIDEO)
inputs = processor(text=text, 
                   audio=audios, 
                   images=images, 
                   videos=videos, 
                   return_tensors="pt", 
                   padding=True, 
                   use_audio_in_video=USE_AUDIO_IN_VIDEO)
inputs = inputs.to(model.device).to(model.dtype)
print('inputs : {}'.format(inputs))

# 第一次推理
# text_ids, audio = model.generate(**inputs, 
#                                  speaker="Ethan", 
#                                  thinker_return_dict_in_generate=True,
#                                  use_audio_in_video=USE_AUDIO_IN_VIDEO)

# text = processor.batch_decode(text_ids.sequences[:, inputs["input_ids"].shape[1] :],
#                               skip_special_tokens=True,
#                               clean_up_tokenization_spaces=False)
# print("第一次推理结果:", text)
# if audio is not None:
#     sf.write(
#         "output_before_pruning.wav",
#         audio.reshape(-1).detach().cpu().numpy(),
#         samplerate=24000,
#     )
# print('000 model : {}'.format(model))
# ========================================================================================================================= #
# ======================================================== 改进的剪枝部分 ================================================== #
# ========================================================================================================================= #
# ========================================================================================================================= #
# ======================================================== 改进的剪枝部分 ================================================== #
# ========================================================================================================================= #
# 获取 thinker 文本模型
thinker_text_model = model.thinker.model
experts_per_layer = 24

print("改进的MoE剪枝：从原始gate中提取对应专家的权重子集...")

def prune_moe_layer_with_weight_extraction(layer, selected_indices, layer_idx):
    """修正的剪枝函数：包含专家重排序和路由器重新初始化"""
    
    if not hasattr(layer, 'mlp') or not hasattr(layer.mlp, 'experts'):
        return False
    
    original_experts = layer.mlp.experts
    num_original_experts = len(original_experts)
    
    if num_original_experts <= experts_per_layer:
        print(f"Layer {layer_idx}: 已有 {num_original_experts} 个expert，跳过剪枝")
        return False
    
    print(f"Layer {layer_idx}: 从 {num_original_experts} 个expert剪枝到 {experts_per_layer} 个")
    
    # 1. 对选中的索引进行排序并建立映射关系
    sorted_indices = sorted(selected_indices)
    
    # 建立新旧专家索引映射表
    expert_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(sorted_indices)}
    print(f"  专家映射关系: {expert_mapping}")
    
    # 2. 创建新的专家列表（按排序后的索引）
    new_experts_list = []
    for old_idx in sorted_indices:
        if old_idx < num_original_experts:
            new_experts_list.append(original_experts[old_idx])
        else:
            print(f"警告：Layer {layer_idx} 的expert索引 {old_idx} 超出范围")
            return False
    
    # 3. 替换experts属性
    layer.mlp.experts = torch.nn.ModuleList(new_experts_list)
    layer.mlp.num_experts = experts_per_layer
    
    # 4. 修正路由器权重提取逻辑
    original_gate = layer.mlp.gate
    original_gate_device = original_gate.weight.device
    original_gate_dtype = original_gate.weight.dtype
    
    print(f"  原始gate权重形状: {original_gate.weight.shape}")
    
    # 更准确的权重形状判断
    if original_gate.weight.shape[0] == num_original_experts:
        # 形状为 [num_original_experts, hidden_size]
        new_gate_weight = original_gate.weight.index_select(
            dim=0,  # 按专家维度选择
            index=torch.tensor(sorted_indices, device=original_gate_device, dtype=torch.long)
        )
        
        if original_gate.bias is not None:
            new_gate_bias = original_gate.bias.index_select(
                dim=0,
                index=torch.tensor(sorted_indices, device=original_gate_device, dtype=torch.long)
            )
    else:
        # 形状为 [hidden_size, num_original_experts]
        new_gate_weight = original_gate.weight.index_select(
            dim=1,  # 按专家维度选择
            index=torch.tensor(sorted_indices, device=original_gate_device, dtype=torch.long)
        )
        
        if original_gate.bias is not None:
            new_gate_bias = original_gate.bias.index_select(
                dim=0,
                index=torch.tensor(sorted_indices, device=original_gate_device, dtype=torch.long)
            )
    
    # 5. 重新初始化路由器（关键修正）
    new_gate = torch.nn.Linear(
        original_gate.in_features,
        experts_per_layer,
        bias=original_gate.bias is not None
    ).to(device=original_gate_device, dtype=original_gate_dtype)
    
    # 6. 使用提取的权重初始化新路由器
    with torch.no_grad():
        # 确保权重形状匹配
        if new_gate_weight.shape != new_gate.weight.shape:
            # 如果需要转置
            if (new_gate_weight.shape[0] == experts_per_layer and 
                new_gate_weight.shape[1] == original_gate.in_features):
                new_gate_weight = new_gate_weight.t()
        
        new_gate.weight.data = new_gate_weight
        if original_gate.bias is not None:
            new_gate.bias.data = new_gate_bias
    
    # 7. 替换gate层
    layer.mlp.gate = new_gate
    
    # 8. 保存映射关系供后续使用
    layer.mlp.expert_mapping = expert_mapping
    
    print(f"  ✅ Layer {layer_idx} 剪枝完成")
    print(f"    专家数量: {len(layer.mlp.experts)}")
    print(f"    Gate权重形状: {layer.mlp.gate.weight.shape}")
    
    return True

def verify_pruning_results(model, all_layers_expert_usage):
    """验证剪枝结果"""
    print("\n验证剪枝结果...")
    
    thinker_text_model = model.thinker.model
    all_correct = True
    
    for layer_idx, layer in enumerate(thinker_text_model.layers):
        layer_key = f'layer_{layer_idx}'
        
        if layer_key in all_layers_expert_usage:
            if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'experts'):
                selected_indices = all_layers_expert_usage[layer_key]
                expected_experts = len(selected_indices)
                actual_experts = len(layer.mlp.experts)
                gate_output_dim = layer.mlp.gate.out_features
                
                print(f"Layer {layer_idx}:")
                print(f"  专家数量: {actual_experts} (期望: {expected_experts})")
                print(f"  Gate输出维度: {gate_output_dim} (期望: {expected_experts})")
                
                if actual_experts == expected_experts and gate_output_dim == expected_experts:
                    print("  ✅ 专家数量和gate维度匹配")
                else:
                    print("  ❌ 专家数量或gate维度不匹配")
                    all_correct = False
            else:
                print(f"Layer {layer_idx}: 无MoE层结构")
                all_correct = False
    
    return all_correct

# 执行剪枝
successful_prunes = 0
total_layers = len(thinker_text_model.layers)

for layer_idx, layer in enumerate(thinker_text_model.layers):
    layer_key = f'layer_{layer_idx}'
    
    if layer_key in all_layers_expert_usage:
        selected_indices = all_layers_expert_usage[layer_key]
        success = prune_moe_layer_with_weight_extraction(layer, selected_indices, layer_idx)
        
        if success:
            successful_prunes += 1
        else:
            print(f"Layer {layer_idx}: 剪枝失败或跳过")
    else:
        print(f"Layer {layer_idx}: 无使用数据，跳过")

print(f"\n剪枝完成统计:")
print(f"  总层数: {total_layers}")
print(f"  成功剪枝: {successful_prunes}")
print(f"  跳过层数: {total_layers - successful_prunes}")

# 验证剪枝结果
if verify_pruning_results(model, all_layers_expert_usage):
    print("✅ 剪枝验证通过")
else:
    print("❌ 剪枝验证失败")

# 更新模型配置
print("\n更新模型配置...")
model.config.num_experts = experts_per_layer
if hasattr(model.config, 'thinker_config'):
    # 正确的路径：thinker_config.text_config
    model.config.thinker_config.text_config.num_experts = experts_per_layer
    # 同时更新每个token选择的专家数量
    model.config.thinker_config.text_config.num_experts_per_tok = min(
        model.config.thinker_config.text_config.num_experts_per_tok, experts_per_layer
    )
    print("✅ thinker_config配置已更新")

print("MoE剪枝完成！专家权重已从原始gate中精确提取。")

# ========================================================================================================================= #
# ======================================================== 保存模型 ======================================================== #
# ========================================================================================================================= #
print("保存剪枝后的模型...")

# 确保保存目录存在
os.makedirs(SAVE_PATH, exist_ok=True)

# 保存模型
model.save_pretrained(SAVE_PATH)
print(f"✅ 模型已保存到: {SAVE_PATH}")

# 保存processor
processor.save_pretrained(SAVE_PATH)
print(f"✅ Processor已保存到: {SAVE_PATH}")

# ========================================================================================================================= #
# ======================================================== 再次推理 ======================================================== #
# ========================================================================================================================= #

print("使用剪枝后的模型进行推理...")
processor_purn = Qwen3OmniMoeProcessor.from_pretrained(SAVE_PATH)

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "/data/lishuaibing/Qwen3-Omni/docker_omni/demo/cars.jpg"},
            {"type": "audio", "audio": "/data/lishuaibing/Qwen3-Omni/docker_omni/demo/cough.wav"},
            {"type": "text", "text": "What can you see and hear? Answer in one short sentence."}
        ],
    },
]

# Set whether to use audio in video
USE_AUDIO_IN_VIDEO = True

# Preparation for inference
text_purn = processor_purn.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

audios, images, videos = process_mm_info(conversation, use_audio_in_video=USE_AUDIO_IN_VIDEO)
inputs_purn = processor_purn(text=text_purn, 
                   audio=audios, 
                   images=images, 
                   videos=videos, 
                   return_tensors="pt", 
                   padding=True, 
                   use_audio_in_video=USE_AUDIO_IN_VIDEO)
inputs_purn = inputs_purn.to(model.device).to(model.dtype)
print('inputs_purn : {}'.format(inputs_purn))

# 确保输入在正确的设备上
# inputs = inputs.to(model.device).to(model.dtype)

# # 使用剪枝后的模型进行推理
# text_ids, audio = model.generate(**inputs, 
#                                  speaker="Ethan", 
#                                  thinker_return_dict_in_generate=True,
#                                  use_audio_in_video=USE_AUDIO_IN_VIDEO,
#                                  max_new_tokens=128)

# text = processor.batch_decode(text_ids.sequences[:, inputs["input_ids"].shape[1] :],
#                               skip_special_tokens=True,
#                               clean_up_tokenization_spaces=False)
# print("剪枝后推理结果:", text)

# if audio is not None:
#     sf.write(
#         "output_after_pruning.wav",
#         audio.reshape(-1).detach().cpu().numpy(),
#         samplerate=24000,
#     )
#     print("音频已保存为 output_after_pruning.wav")

# print("推理完成！")


# ========================================================================================================================= #
# ======================================================== diff inputs ======================================================== #
# ========================================================================================================================= #
diff_inputs = abs(inputs['input_ids'] - inputs_purn['input_ids']).sum()
print('diff_inputs : {}'.format(diff_inputs))

diff_attention_mask = abs(inputs['attention_mask'] - inputs_purn['attention_mask']).sum()
print('diff_attention_mask : {}'.format(diff_attention_mask))

diff_pixel_values = abs(inputs['pixel_values'] - inputs_purn['pixel_values']).sum()
print('diff_pixel_values : {}'.format(diff_pixel_values))

diff_image_grid_thw = abs(inputs['image_grid_thw'] - inputs_purn['image_grid_thw']).sum()
print('diff_image_grid_thw : {}'.format(diff_image_grid_thw))

diff_feature_attention_mask = abs(inputs['feature_attention_mask'] - inputs_purn['feature_attention_mask']).sum()
print('diff_feature_attention_mask : {}'.format(diff_feature_attention_mask))

diff_input_features = abs(inputs['input_features'] - inputs_purn['input_features']).sum()
print('diff_input_features : {}'.format(diff_input_features))

