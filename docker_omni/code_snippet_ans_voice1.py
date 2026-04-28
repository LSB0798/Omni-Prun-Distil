import soundfile as sf
import torch
import os
import datetime
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info

# MODEL_PATH = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
# MODEL_PATH = "Qwen/Qwen3-Omni-30B-A3B-Thinking"
MODEL_PATH = "/data/lishuaibing/Qwen3-Omni-30B-A3B-Instruct/"

# 创建输出文件夹
OUTPUT_DIR = "./output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 加载模型和处理器，添加trust_remote_code并指定dtype
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    dtype=torch.float16,  # 与ans_with_voice.py保持一致的 dtype
    device_map="auto",
    attn_implementation="flash_attention_2",
    trust_remote_code=True  # 确保加载语音生成相关组件
)

# 处理图像处理器警告，显式指定use_fast参数
processor = Qwen3OmniMoeProcessor.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    use_fast=True  # 显式使用快速处理器，消除警告
)

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "/data/lishuaibing/Qwen3-Omni/docker_omni/demo/cars.jpg"},
            # {"type": "image", "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-Omni/demo/cars.jpg"},
            {"type": "audio", "audio": "/data/lishuaibing/Qwen3-Omni/docker_omni/demo/cough.wav"},
            # {"type": "audio", "audio": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-Omni/demo/cough.wav"},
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

# 生成带时间戳的输出路径
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
output_audio_path = os.path.join(OUTPUT_DIR, f"response_{timestamp}.wav")

# 移除不支持的audio_prompt参数，添加必要的生成参数
with torch.no_grad():
    text_ids, audio = model.generate(** inputs, 
                                 speaker="Ethan", 
                                 thinker_return_dict_in_generate=True,
                                 use_audio_in_video=USE_AUDIO_IN_VIDEO,
                                 max_new_tokens=512,  # 控制生成长度
                                 do_sample=True,      # 启用采样
                                 temperature=0.7      # 控制随机性
                                )

# 解码文本并取第一个元素（字符串形式）
text = processor.batch_decode(
    text_ids.sequences[:, inputs["input_ids"].shape[1]:],
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False
)[0]
print("模型文本回答：", text)

# 保存语音
if audio is not None:
    audio_data = audio.reshape(-1).detach().cpu().numpy()
    sf.write(
        output_audio_path,
        audio_data,
        samplerate=24000,
    )
    print(f"语音已保存至：{os.path.abspath(output_audio_path)}")
else:
    print("未生成语音，请检查模型配置")