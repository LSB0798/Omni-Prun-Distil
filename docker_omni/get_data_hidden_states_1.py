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

# ========================================================================================================================= #
# ======================================================== 加载模型 ======================================================== #
# ========================================================================================================================= #
SAVE_PATH = "./qwen3_omni_saved"  # 自定义保存路径
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    SAVE_PATH,
    dtype=torch.float16,
    # dtype="auto",
    device_map="auto",
    # attn_implementation="flash_attn",
    attn_implementation="flash_attention_2",
    trust_remote_code=True,
)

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
# inputs_purn = inputs_purn.to(model.device).to(model.dtype)


# 放在 generate 之前，直接看模块类型
# for name, module in model.named_modules():
#     if name.endswith("self_attn"):
#         print(name, type(module).__name__, getattr(module, "use_flash_attention_2", False))

# 使用剪枝后的模型进行推理
text_ids_purn, audio_purn = model.generate(**inputs_purn, 
                                 speaker="Ethan", 
                                 thinker_return_dict_in_generate=True,
                                 use_audio_in_video=USE_AUDIO_IN_VIDEO,
                                #  return_audio=False,
                                 thinker_max_new_tokens=2)
# print('text_ids_purn : {}'.format(text_ids_purn))
print('inputs_purn : {}'.format(inputs_purn))
print('inputs_purn input_ids: {}'.format(inputs_purn['input_ids'].shape))
print('len of tokens : {}'.format(len(text_ids_purn.hidden_states)))
print('len of text_ids_purn.hidden_states : {}'.format(len(text_ids_purn.hidden_states)))
# print('index 0 of text_ids_purn.hidden_states : {}'.format(text_ids_purn.hidden_states[0]))
print('length of index 0 of text_ids_purn.hidden_states : {}'.format(len(text_ids_purn.hidden_states[0])))
"""sum_mean = []
hidden_states = text_ids_purn.hidden_states
print('hidden_states len : {}'.format(len(hidden_states)))
for seq_index in range(len(hidden_states)):
    for layer_index in range(48):
        tmp = hidden_states[seq_index][layer_index].cpu().abs().mean()
        sum_mean.append(tmp)
print('sum_mean : {}'.format(sum(sum_mean)/len(sum_mean)))"""
# --------------------------------------------------------------------------------- #
# 将隐藏状态保存为PyTorch .pt文件
hidden_state = text_ids_purn.hidden_states[0]

# 确保张量在CPU上
if isinstance(hidden_state, tuple) or isinstance(hidden_state, list):
    # 如果是元组或列表，保存每个张量
    for i, tensor in enumerate(hidden_state):
        torch.save(tensor.cpu(), f"hidden_states/hidden_state_layer_{i}.pt")
else:
    # 如果是单个张量
    torch.save(hidden_state.cpu(), "hidden_state.pt")

print("隐藏状态已保存为PyTorch文件")
# --------------------------------------------------------------------------------- #

text_purn = processor_purn.batch_decode(text_ids_purn.sequences[:, inputs_purn["input_ids"].shape[1] :],
                              skip_special_tokens=True,
                              clean_up_tokenization_spaces=False)
print("剪枝后推理结果:", text_purn)
print("剪枝后推理结果长度:", len(text_purn[0]))

if audio_purn is not None:
    sf.write(
        "output_after_pruning.wav",
        audio_purn.reshape(-1).detach().cpu().numpy(),
        samplerate=24000,
    )
    print("音频已保存为 output_after_pruning.wav")

print("推理完成！")

# --------------------------------------------------------------------------------- #

# 加载PyTorch文件
hidden_state = torch.load("hidden_state.pt")
print('hidden_state : {}'.format(hidden_state))

