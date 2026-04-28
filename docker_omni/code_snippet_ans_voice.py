import soundfile as sf
import os
import datetime  # 新增：用于生成时间戳

from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info

# MODEL_PATH = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
# MODEL_PATH = "Qwen/Qwen3-Omni-30B-A3B-Thinking"
MODEL_PATH = "/data/lishuaibing/Qwen3-Omni-30B-A3B-Instruct/" # Ethan, Chelsie, Aiden

# MODEL_PATH = "/data/lishuaibing/Qwen3-Omni-30B-A3B-Captioner/" # Ethan-NO, Chelsie-NO, Aiden-NO
# 是 ​​“图像描述专家”​。它的核心能力是看一张图，然后用最准确、最细致的语言描述它。

# MODEL_PATH = "/data/lishuaibing/Qwen3-Omni-30B-A3B-Thinking/" # Ethan-NO, Chelsie-NO, Aiden-NO


# 新增：创建输出文件夹
OUTPUT_DIR = "./output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    dtype="auto",
    device_map="auto",
    attn_implementation="flash_attention_2",
)
print('model : {}'.format(model))

processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "/data/lishuaibing/Qwen3-Omni/docker_omni/demo/s2.PNG"},
            # {"type": "image", "image": "/data/lishuaibing/Qwen3-Omni/demo/cars.jpg"},
            # {"type": "image", "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-Omni/demo/cars.jpg"},
            {"type": "audio", "audio": "/data/lishuaibing/Qwen3-Omni/docker_omni/demo/cherry.wav"},
            # {"type": "audio", "audio": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-Omni/demo/cough.wav"},
            # {"type": "text", "text": "What can you see and hear? Answer in one short sentence."}
            {"type": "text", "text": "你看到了什么？请详细描述一下？（请用欢快的感情色彩语音回答）"}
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

# 新增：生成带时间戳的输出路径
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
output_audio_path = os.path.join(OUTPUT_DIR, f"response_{timestamp}.wav")

# Inference: Generation of the output text and audio
# 优化：增加生成参数，确保语音正常输出
text_ids, audio = model.generate(** inputs, 
                                 speaker="Ethan", # Ethan, Chelsie, Aiden
                                 thinker_return_dict_in_generate=True,
                                 use_audio_in_video=USE_AUDIO_IN_VIDEO,
                                 max_new_tokens=512,  # 新增：控制生成长度
                                 do_sample=True,      # 新增：启用采样生成
                                 temperature=0.7      # 新增：控制生成随机性
                                )

text = processor.batch_decode(text_ids.sequences[:, inputs["input_ids"].shape[1] :],
                              skip_special_tokens=True,
                              clean_up_tokenization_spaces=False)
print("模型文本回答：", text)

# 优化：语音保存逻辑，使用带时间戳的路径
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