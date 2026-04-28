import soundfile as sf
import torch
import os
import datetime  # 导入Python内置的datetime模块
from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info

# 本地模型路径
MODEL_PATH = "/data/lishuaibing/Qwen3-Omni-30B-A3B-Instruct/"

# 创建output文件夹（如果不存在）
OUTPUT_DIR = "./output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 加载模型和处理器
print("加载模型中...")
model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    dtype=torch.float16,
    device_map="auto",
    attn_implementation="flash_attention_2",
    trust_remote_code=True
)
processor = Qwen3OmniMoeProcessor.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True
)
print("模型加载完成！")

def generate_speech_response(user_text, speaker="Ethan"):
    """生成语音回答并保存到./output文件夹"""
    # 关键修正：用Python内置datetime生成时间戳（替代torch.datetime）
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_audio_path = os.path.join(OUTPUT_DIR, f"response_{timestamp}.wav")

    # 构建对话（仅文本输入）
    conversation = [
        {
            "role": "user",
            "content": [{"type": "text", "text": user_text}]
        }
    ]

    # 处理对话信息
    USE_AUDIO_IN_VIDEO = False
    text = processor.apply_chat_template(
        conversation, 
        add_generation_prompt=True, 
        tokenize=False
    )
    audios, images, videos = process_mm_info(
        conversation, 
        use_audio_in_video=USE_AUDIO_IN_VIDEO
    )

    # 构建输入
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=USE_AUDIO_IN_VIDEO
    )
    inputs = inputs.to(model.device).to(model.dtype)

    # 生成文本和语音
    print("生成回答和语音中...")
    with torch.no_grad():
        text_ids, audio = model.generate(
            **inputs,
            speaker=speaker,  # 使用模型支持的音色（如Ethan）
            max_new_tokens=512,
            thinker_return_dict_in_generate=True,
            use_audio_in_video=USE_AUDIO_IN_VIDEO,
            do_sample=True,
            temperature=0.7
        )

    # 解码文本回答
    generated_text = processor.batch_decode(
        text_ids.sequences[:, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]
    print(f"\n模型文本回答：{generated_text}")

    # 保存语音到output文件夹
    if audio is not None:
        audio_data = audio.reshape(-1).detach().cpu().numpy()
        sf.write(output_audio_path, audio_data, samplerate=24000)
        print(f"语音已保存至：{os.path.abspath(output_audio_path)}")
        return generated_text, output_audio_path
    else:
        print("未生成语音，请检查模型配置")
        return generated_text, None

if __name__ == "__main__":
    print("Qwen-Omni 语音交互工具（输入 'exit' 退出）")
    supported_speakers = ["Ethan"]  # 确认模型支持的音色
    while True:
        user_input = input("\n请输入你的问题：")
        if user_input.lower() == "exit":
            print("退出程序")
            break
        if not user_input.strip():
            continue
        
        generate_speech_response(
            user_text=user_input,
            speaker=supported_speakers[0]
        )