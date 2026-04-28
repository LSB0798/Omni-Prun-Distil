import soundfile as sf

from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
from qwen_omni_utils import process_mm_info

MODEL_PATH = "/data/lishuaibing/Qwen3-Omni-30B-A3B-Instruct/"

model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(
    MODEL_PATH, 
    dtype="auto", # 作用:自动选择模型参数的数据类型; 工作机制​:根据硬件能力和模型配置自动选择最优数据类型,可能的选择:float32,float16,bfloat16; 优势​:​内存优化​(自动选择占用内存更少的数据类型),性能优化​(选择当前硬件支持的最高效数据类型),​兼容性​(避免手动设置导致的数据类型不匹配问题)
    device_map="auto", # ​作用​:自动将模型分布到可用设备上; ​分布策略​:如果GPU内存足够，整个模型加载到GPU,如果GPU内存不足,自动进行模型分片,将不同层分布到多个GPU,极端情况下,部分层可能被卸载到CPU内存; 优势​:​内存管理​(智能处理大模型的内存占用问题),​多GPU支持​(自动利用所有可用GPU资源),​无缝扩展​(无需手动指定模型分布策略)
    attn_implementation="flash_attention_2", # 使用FlashAttention-2优化注意力机制计算, 通过分块计算和重计算减少注意力机制的内存占用, 优化GPU内存访问模式，提高计算效率. 性能提升​:​内存效率​(将注意力计算的内存复杂度从O(n²)降低到O(n)),​计算速度​(显著加快长序列的处理速度),​训练稳定性​(减少数值误差,提高训练稳定性)
)

"""
Qwen3-Omni 是支持多模态（文本、图像、音频、视频）的大模型，而 Qwen3OmniMoeProcessor 是专门为该模型设计的 “数据预处理工具”，主要负责以下工作：
-----------------------------------------------------------------------------------------
(1) 统一处理多模态输入无论是文本、图像、音频还是视频，处理器会将它们转换为模型能理解的统一格式：
    (1-1) 文本：进行分词（Tokenization），转换为模型可识别的 token ID；
    (1-2) 图像：将图像 resize 到模型要求的尺寸，进行归一化（如像素值标准化）；
    (1-3) 音频：将音频转换为梅尔频谱图（Mel Spectrogram），调整采样率等；
    (1-4) 多模态混合输入（如 “文本 + 图像”）：按模型要求的格式组合不同模态数据。
-----------------------------------------------------------------------------------------
(2) 添加必要的特殊符号模型需要特定的特殊符号
    （如对话角色标记 <|im_start|>、模态分隔符等）来区分输入类型和结构，处理器会自动添加这些符号，确保模型正确解析输入。
-----------------------------------------------------------------------------------------
(3) 生成模型输入字典处理完成后，
    返回一个包含 input_ids（文本 token）、pixel_values（图像特征）、audio_values（音频特征）等键的字典，
    可直接传入模型的 forward 或 generate 方法进行推理。
-----------------------------------------------------------------------------------------
(4) 与模型参数对齐from_pretrained(MODEL_PATH) 会自动加载与当前模型版本匹配的处理器配置（如分词器词汇表、图像预处理参数、音频采样率等），
    确保预处理逻辑与模型训练时的设置一致，避免因格式不匹配导致推理错误。

这段代码的核心作用是加载 Qwen3-Omni 模型配套的处理器(Processor), 用于处理输入数据(文本、图像、音频等)并将其转换为模型可识别的格式."""
processor = Qwen3OmniMoeProcessor.from_pretrained(MODEL_PATH)

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "/data/lishuaibing/Qwen3-Omni/demo/cars.jpg"},
            # {"type": "image", "image": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-Omni/demo/cars.jpg"},
            # {"type": "audio", "audio": "/data/lishuaibing/Qwen3-Omni/demo/cough.wav"},
            # {"type": "audio", "audio": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-Omni/demo/cough.wav"},
            {"type": "text", "text": "What can you see and hear? Answer in one short sentence."}
        ],
    },
]

# Set whether to use audio in video
USE_AUDIO_IN_VIDEO = True

# Preparation for inference
""" text : 
            <|im_start|>user
            <|vision_start|><|image_pad|><|vision_end|>What can you see and hear? Answer in one short sentence.<|im_end|>
            <|im_start|>assistant 
    角色与对话边界标记：
        <|im_start|>user：表示 “用户输入的起始”，用于区分对话中的角色（此处为 “用户”）。
        <|im_end|>：表示当前角色输入的结束，用于分隔不同角色的对话内容。
        <|im_start|>assistant：表示 “助手回答的起始”，由 add_generation_prompt=True 自动添加，提示模型从这里开始生成响应。
    图像模态标记：
        <|vision_start|> 和 <|vision_end|>：包裹图像相关内容的起始和结束标记，告诉模型中间部分是图像信息。
        <|image_pad|>：图像占位符，实际运行时会关联到 conversation 中指定的图像文件（cars.jpg），模型会结合图像特征进行理解。 """
text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)

""" 从对话数据（conversation）中提取并预处理多模态信息（音频、图像、视频），返回分离后的各模态数据。
输入参数：
    conversation：对话列表，包含用户输入的多模态内容（如代码中注释的图像、音频路径）。
    use_audio_in_video=USE_AUDIO_IN_VIDEO：布尔值参数（此处为 True），指定是否从视频中提取音频（若对话包含视频时生效）。
返回值解析（结合注释中的示例）：
    audios：音频数据列表，每个元素是音频文件解码后的浮点数组（示例中为 shape=(46421,), dtype=float32 的数组），表示音频的波形数据。
    images：图像数据列表，每个元素是 PIL.Image.Image 对象（示例中为尺寸 3388x1820 的 RGB 图像），已加载并转换为模型可处理的图像格式。
    videos：视频数据列表，示例中为 None，表示当前对话中没有视频输入。
核心功能:
    process_mm_info 是一个多模态信息处理工具函数，主要完成：
    解析对话内容：从 conversation 中识别 type 为 audio、image、video 的条目。
    加载与预处理：
        音频：读取音频文件（本地路径或 URL），解码为波形数组。
        图像：读取图像文件，转换为 PIL 图像对象（便于后续处理器进行尺寸调整、归一化等操作）。
        视频：若包含视频，根据 use_audio_in_video 决定是否提取其中的音频轨道。
    分离模态数据：将不同类型的多模态数据分别存入 audios、images、videos 列表，便于后续传递给处理器（processor）进行进一步处理。
"""
audios, images, videos = process_mm_info(conversation, use_audio_in_video=USE_AUDIO_IN_VIDEO)
# audios : None, images : [<PIL.Image.Image image mode=RGB size=3388x1820 at 0x7B50EB600EB0>], videos : None

inputs = processor(text=text,      # text：经 apply_chat_template 处理后的格式化文本（包含角色标记、模态分隔符等）。
                   audio=audios,   # audio：经 process_mm_info 提取的音频数据列表（示例中为 None，因未启用音频输入）。
                   images=images,  # images：经 process_mm_info 提取的图像数据列表（示例中为 PIL 图像对象）。
                   videos=videos,  # videos：经 process_mm_info 提取的视频数据列表（示例中为 None，因无视频输入）。
                   return_tensors="pt", # return_tensors="pt"：指定返回 PyTorch 张量（torch.Tensor），适配 PyTorch 框架的模型输入。
                   padding=True,  # adding=True：自动对输入进行填充（如文本长度不足时补零），确保批量数据长度一致。
                   use_audio_in_video=USE_AUDIO_IN_VIDEO) # 布尔值参数（示例中为 True），控制是否从视频中提取音频（若有视频输入时生效）。
""" inputs : {
                'input_ids': tensor([[151644,    872,    198,  ..., 151644,  77091,    198]]), 
                文本经过分词后转换的 token ID 序列（整数张量）。例如，151644 可能对应 <|im_start|> 标记，872 对应 user 等，是模型理解文本内容的基础。

                'attention_mask': tensor([[1, 1, 1,  ..., 1, 1, 1]]), 
                注意力掩码张量，值为 1 表示对应位置是有效 token（需被模型关注），0 表示填充的无效 token（模型忽略）。确保模型在注意力计算时不关注填充部分。

                'pixel_values': tensor([[]]), 
                图像预处理后的特征张量。示例中为 tensor([[]]) 是简化展示，实际为经过缩放、归一化后的图像像素值，用于模型提取视觉特征。

                'image_grid_thw': tensor([[  1, 114, 212]])} 
                图像网格的尺寸信息张量（[num_images, height, width]）。示例中 [1, 114, 212] 表示输入包含 1 张图像，预处理后的高度为 114、宽度为 212，帮助模型解析图像特征的空间结构。 """


inputs = inputs.to(model.device).to(model.dtype)
""" inputs : {
                'input_ids': tensor([[151644,    872,    198,  ..., 151644,  77091,    198]], device='cuda:0'), 
                'attention_mask': tensor([[1, 1, 1,  ..., 1, 1, 1]], device='cuda:0'), 
                'pixel_values': tensor([[]], device='cuda:0', dtype=torch.bfloat16), 
                'image_grid_thw': tensor([[  1, 114, 212]], device='cuda:0')} """

# Inference: Generation of the output text and audio
text_ids, audio = model.generate(**inputs, 
                                 speaker="Ethan", 
                                 thinker_return_dict_in_generate=True,
                                 use_audio_in_video=USE_AUDIO_IN_VIDEO)
"""
text_ids : 
            GenerateDecoderOnlyOutput(sequences=tensor([[]], device='cuda:0'), 
                                      scores=None, 
                                      logits=None, 
                                      attentions=None, 
                                      hidden_states=((tensor([[[]]], device='cuda:0', dtype=torch.bfloat16), 
                                                      ...
                                                      tensor([[[]]], device='cuda:1', dtype=torch.bfloat16))), 
                                      past_key_values=DynamicCache(layers=[DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer, 
                                                                           DynamicLayer, DynamicLayer, DynamicLayer])), 
                audio : tensor([[[]]], device='cuda:1')
"""

text = processor.batch_decode(text_ids.sequences[:, inputs["input_ids"].shape[1] :],
                              skip_special_tokens=True,
                              clean_up_tokenization_spaces=False)
print('111 text : {}'.format(text))
# print(text)
if audio is not None:
    sf.write(
        "output.wav",
        audio.reshape(-1).detach().cpu().numpy(),
        samplerate=24000,
    )

"""
1 model : 
Qwen3OmniMoeForConditionalGeneration(
    (thinker): Qwen3OmniMoeThinkerForConditionalGeneration(
        (audio_tower): Qwen3OmniMoeAudioEncoder(
            (positional_embedding): SinusoidsPositionEmbedding()
            (layers): ModuleList(
                (0-31): 32 x Qwen3OmniMoeAudioEncoderLayer(
                    (self_attn): Qwen3OmniMoeAudioAttention(
                        (k_proj): Linear(in_features=1280, out_features=1280, bias=True)
                        (v_proj): Linear(in_features=1280, out_features=1280, bias=True)
                        (q_proj): Linear(in_features=1280, out_features=1280, bias=True)
                        (out_proj): Linear(in_features=1280, out_features=1280, bias=True)
                    )
                    (self_attn_layer_norm): LayerNorm((1280,), eps=1e-05, elementwise_affine=True)
                    (activation_fn): GELUActivation()
                    (fc1): Linear(in_features=1280, out_features=5120, bias=True)
                    (fc2): Linear(in_features=5120, out_features=1280, bias=True)
                    (final_layer_norm): LayerNorm((1280,), eps=1e-05, elementwise_affine=True)
                )
            )
            (ln_post): LayerNorm((1280,), eps=1e-05, elementwise_affine=True)
            (conv2d1): Conv2d(1, 480, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
            (conv2d2): Conv2d(480, 480, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
            (conv2d3): Conv2d(480, 480, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
            (conv_out): Linear(in_features=7680, out_features=1280, bias=False)
            (proj1): Linear(in_features=1280, out_features=1280, bias=True)
            (act): GELUActivation()
            (proj2): Linear(in_features=1280, out_features=2048, bias=True)
        )
        (visual): Qwen3OmniMoeVisionEncoder(
            (merger_list): ModuleList(
                (0-2): 3 x Qwen3OmniMoeVisionPatchMerger(
                    (ln_q): LayerNorm((4608,), eps=1e-06, elementwise_affine=True)
                    (mlp): ModuleList(
                        (0): Linear(in_features=4608, out_features=4608, bias=True)
                        (1): GELU(approximate='none')
                        (2): Linear(in_features=4608, out_features=2048, bias=True)
                    )
                )
            )
            (patch_embed): Qwen3OmniMoeVisionPatchEmbed(
                (proj): Conv3d(3, 1152, kernel_size=(2, 16, 16), stride=(2, 16, 16))
            )
            (pos_embed): Embedding(2304, 1152)
            (rotary_pos_emb): Qwen3OmniMoeVisionRotaryEmbedding()
            (blocks): ModuleList(
                (0-26): 27 x Qwen3OmniMoeVisionBlock(
                    (norm1): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
                    (norm2): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
                    (attn): Qwen3OmniMoeVisionAttention(
                        (qkv): Linear(in_features=1152, out_features=3456, bias=True)
                        (proj): Linear(in_features=1152, out_features=1152, bias=True)
                    )
                    (mlp): Qwen3OmniMoeVisionMLP(
                        (linear_fc1): Linear(in_features=1152, out_features=4304, bias=True)
                        (linear_fc2): Linear(in_features=4304, out_features=1152, bias=True)
                        (act_fn): PytorchGELUTanh()
                    )
                )
            )
            (merger): Qwen3OmniMoeVisionPatchMerger(
                (ln_q): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
                (mlp): ModuleList(
                (0): Linear(in_features=4608, out_features=4608, bias=True)
                (1): GELU(approximate='none')
                (2): Linear(in_features=4608, out_features=2048, bias=True)
                )
            )
        )
        (model): Qwen3OmniMoeThinkerTextModel(
            (embed_tokens): Embedding(152064, 2048)
            (layers): ModuleList(
                (0-47): 48 x Qwen3OmniMoeThinkerTextDecoderLayer(
                    (self_attn): Qwen3OmniMoeThinkerTextAttention(
                        (q_proj): Linear(in_features=2048, out_features=4096, bias=False)
                        (k_proj): Linear(in_features=2048, out_features=512, bias=False)
                        (v_proj): Linear(in_features=2048, out_features=512, bias=False)
                        (o_proj): Linear(in_features=4096, out_features=2048, bias=False)
                        (q_norm): Qwen3OmniMoeThinkerTextRMSNorm((128,), eps=1e-06)
                        (k_norm): Qwen3OmniMoeThinkerTextRMSNorm((128,), eps=1e-06)
                    )
                    (mlp): Qwen3OmniMoeThinkerTextSparseMoeBlock(
                        (gate): Linear(in_features=2048, out_features=128, bias=False)
                        (experts): ModuleList(
                            (0-127): 128 x Qwen3OmniMoeThinkerTextMLP(
                                (gate_proj): Linear(in_features=2048, out_features=768, bias=False)
                                (up_proj): Linear(in_features=2048, out_features=768, bias=False)
                                (down_proj): Linear(in_features=768, out_features=2048, bias=False)
                                (act_fn): SiLU()
                            )
                        )
                    )
                    (input_layernorm): Qwen3OmniMoeThinkerTextRMSNorm((2048,), eps=1e-06)
                    (post_attention_layernorm): Qwen3OmniMoeThinkerTextRMSNorm((2048,), eps=1e-06)
                )
            )
            (norm): Qwen3OmniMoeTextRMSNorm((2048,), eps=1e-06)
            (rotary_emb): Qwen3OmniMoeThinkerTextRotaryEmbedding()
        )
        (lm_head): Linear(in_features=2048, out_features=152064, bias=False)
    )
    (talker): Qwen3OmniMoeTalkerForConditionalGeneration(
        (model): Qwen3OmniMoeTalkerModel(
            (layers): ModuleList(
                (0-19): 20 x Qwen3OmniMoeTalkerDecoderLayer(
                    (self_attn): Qwen3OmniMoeThinkerTextAttention(
                        (q_proj): Linear(in_features=1024, out_features=2048, bias=False)
                        (k_proj): Linear(in_features=1024, out_features=256, bias=False)
                        (v_proj): Linear(in_features=1024, out_features=256, bias=False)
                        (o_proj): Linear(in_features=2048, out_features=1024, bias=False)
                        (q_norm): Qwen3OmniMoeThinkerTextRMSNorm((128,), eps=1e-06)
                        (k_norm): Qwen3OmniMoeThinkerTextRMSNorm((128,), eps=1e-06)
                    )
                    (mlp): Qwen3OmniMoeTalkerTextSparseMoeBlock(
                        (gate): Linear(in_features=1024, out_features=128, bias=False)
                        (experts): ModuleList(
                            (0-127): 128 x Qwen3OmniMoeTalkerTextMLP(
                                (gate_proj): Linear(in_features=1024, out_features=384, bias=False)
                                (up_proj): Linear(in_features=1024, out_features=384, bias=False)
                                (down_proj): Linear(in_features=384, out_features=1024, bias=False)
                                (act_fn): SiLU()
                            )
                        )
                        (shared_expert): Qwen3OmniMoeTalkerTextMLP(
                            (gate_proj): Linear(in_features=1024, out_features=768, bias=False)
                            (up_proj): Linear(in_features=1024, out_features=768, bias=False)
                            (down_proj): Linear(in_features=768, out_features=1024, bias=False)
                            (act_fn): SiLU()
                        )
                        (shared_expert_gate): Linear(in_features=1024, out_features=1, bias=False)
                    )
                    (input_layernorm): Qwen3OmniMoeThinkerTextRMSNorm((1024,), eps=1e-06)
                    (post_attention_layernorm): Qwen3OmniMoeThinkerTextRMSNorm((1024,), eps=1e-06)
                )
            )
            (norm): Qwen3OmniMoeTextRMSNorm((1024,), eps=1e-06)
            (rotary_emb): Qwen3OmniMoeTalkerRotaryEmbedding()
            (codec_embedding): Embedding(3072, 1024)
        )
        (text_projection): Qwen3OmniMoeTalkerResizeMLP(
            (linear_fc1): Linear(in_features=2048, out_features=2048, bias=True)
            (linear_fc2): Linear(in_features=2048, out_features=1024, bias=True)
            (act_fn): SiLU()
        )
        (hidden_projection): Qwen3OmniMoeTalkerResizeMLP(
            (linear_fc1): Linear(in_features=2048, out_features=2048, bias=True)
            (linear_fc2): Linear(in_features=2048, out_features=1024, bias=True)
            (act_fn): SiLU()
        )
        (codec_head): Linear(in_features=1024, out_features=3072, bias=False)
        (code_predictor): Qwen3OmniMoeTalkerCodePredictorModelForConditionalGeneration(
            (model): Qwen3OmniMoeTalkerCodePredictorModel(
                (layers): ModuleList(
                    (0-4): 5 x Qwen3OmniMoeTalkerCodePredictorDecoderLayer(
                        (self_attn): Qwen3OmniMoeTalkerCodePredictorAttention(
                            (q_proj): Linear(in_features=1024, out_features=2048, bias=False)
                            (k_proj): Linear(in_features=1024, out_features=1024, bias=False)
                            (v_proj): Linear(in_features=1024, out_features=1024, bias=False)
                            (o_proj): Linear(in_features=2048, out_features=1024, bias=False)
                            (q_norm): Qwen3OmniMoeRMSNorm((128,), eps=1e-06)
                            (k_norm): Qwen3OmniMoeRMSNorm((128,), eps=1e-06)
                        )
                        (mlp): Qwen3OmniMoeMLP(
                            (gate_proj): Linear(in_features=1024, out_features=3072, bias=False)
                            (up_proj): Linear(in_features=1024, out_features=3072, bias=False)
                            (down_proj): Linear(in_features=3072, out_features=1024, bias=False)
                            (act_fn): SiLU()
                        )
                        (input_layernorm): Qwen3OmniMoeRMSNorm((1024,), eps=1e-06)
                        (post_attention_layernorm): Qwen3OmniMoeRMSNorm((1024,), eps=1e-06)
                    )
                )
                (norm): Qwen3OmniMoeRMSNorm((1024,), eps=1e-06)
                (rotary_emb): Qwen3OmniMoeRotaryEmbedding()
                (codec_embedding): ModuleList(
                    (0-14): 15 x Embedding(2048, 1024)
                )
            )
            (lm_head): ModuleList(
                (0-14): 15 x Linear(in_features=1024, out_features=2048, bias=False)
            )
        )
    )
    (code2wav): Qwen3OmniMoeCode2Wav(
        (pre_transformer): Qwen3OmniMoeCode2WavTransformerModel(
            (layers): ModuleList(
                (0-7): 8 x Qwen3OmniMoeCode2WavTransformerLayer(
                    (self_attn): Qwen3OmniMoeCode2WavAttention(
                        (q_proj): Linear(in_features=1024, out_features=1024, bias=False)
                        (k_proj): Linear(in_features=1024, out_features=1024, bias=False)
                        (v_proj): Linear(in_features=1024, out_features=1024, bias=False)
                        (o_proj): Linear(in_features=1024, out_features=1024, bias=False)
                        (q_norm): Identity()
                        (k_norm): Identity()
                    )
                    (mlp): Qwen3OmniMoeCode2WavMlp(
                        (gate_proj): Linear(in_features=1024, out_features=3072, bias=False)
                        (up_proj): Linear(in_features=1024, out_features=3072, bias=False)
                        (down_proj): Linear(in_features=3072, out_features=1024, bias=False)
                        (act_fn): SiLU()
                    )
                    (input_layernorm): Qwen3OmniMoeCode2WavRMSNorm((1024,), eps=1e-05)
                    (post_attention_layernorm): Qwen3OmniMoeCode2WavRMSNorm((1024,), eps=1e-05)
                    (self_attn_layer_scale): Qwen3OmniMoeCode2WavLayerScale()
                    (mlp_layer_scale): Qwen3OmniMoeCode2WavLayerScale()
                )
            )
            (norm): Qwen3OmniMoeRMSNorm((1024,), eps=1e-05)
            (rotary_emb): Qwen3OmniMoeRotaryEmbedding()
        )
        (code_embedding): Embedding(32768, 1024)
        (upsample): ModuleList(
            (0-1): 2 x ModuleList(
                (0): Qwen3OmniMoeCausalTransConvNet(
                    (conv): ConvTranspose1d(1024, 1024, kernel_size=(2,), stride=(2,))
                )
                (1): Qwen3OmniMoeConvNeXtBlock(
                    (dwconv): Qwen3OmniMoeCausalConvNet(
                        (conv): Conv1d(1024, 1024, kernel_size=(7,), stride=(1,), groups=1024)
                )
                (norm): LayerNorm((1024,), eps=1e-06, elementwise_affine=True)
                    (pwconv1): Linear(in_features=1024, out_features=4096, bias=True)
                    (act): GELU(approximate='none')
                    (pwconv2): Linear(in_features=4096, out_features=1024, bias=True)
                )
            )
        )
        (decoder): ModuleList(
            (0): Qwen3OmniMoeCausalConvNet(
                (conv): Conv1d(1024, 1536, kernel_size=(7,), stride=(1,))
            )
            (1): Qwen3OmniMoeCode2WavDecoderBlock(
                (block): ModuleList(
                    (0): SnakeBeta()
                    (1): Qwen3OmniMoeCausalTransConvNet(
                        (conv): ConvTranspose1d(1536, 768, kernel_size=(16,), stride=(8,))
                    )
                    (2): Qwen3OmniMoeCode2WavDecoderResidualUnit(
                        (act1): SnakeBeta()
                        (conv1): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(768, 768, kernel_size=(7,), stride=(1,))
                        )
                        (act2): SnakeBeta()
                        (conv2): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(768, 768, kernel_size=(1,), stride=(1,))
                        )
                    )
                    (3): Qwen3OmniMoeCode2WavDecoderResidualUnit(
                        (act1): SnakeBeta()
                        (conv1): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(768, 768, kernel_size=(7,), stride=(1,), dilation=(3,))
                        )
                        (act2): SnakeBeta()
                        (conv2): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(768, 768, kernel_size=(1,), stride=(1,))
                        )
                    )
                    (4): Qwen3OmniMoeCode2WavDecoderResidualUnit(
                        (act1): SnakeBeta()
                        (conv1): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(768, 768, kernel_size=(7,), stride=(1,), dilation=(9,))
                        )
                        (act2): SnakeBeta()
                        (conv2): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(768, 768, kernel_size=(1,), stride=(1,))
                        )
                    )
                )
            )
            (2): Qwen3OmniMoeCode2WavDecoderBlock(
                (block): ModuleList(
                    (0): SnakeBeta()
                    (1): Qwen3OmniMoeCausalTransConvNet(
                        (conv): ConvTranspose1d(768, 384, kernel_size=(10,), stride=(5,))
                    )
                    (2): Qwen3OmniMoeCode2WavDecoderResidualUnit(
                        (act1): SnakeBeta()
                        (conv1): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(384, 384, kernel_size=(7,), stride=(1,))
                        )
                        (act2): SnakeBeta()
                        (conv2): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(384, 384, kernel_size=(1,), stride=(1,))
                        )
                    )
                    (3): Qwen3OmniMoeCode2WavDecoderResidualUnit(
                        (act1): SnakeBeta()
                        (conv1): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(384, 384, kernel_size=(7,), stride=(1,), dilation=(3,))
                        )
                        (act2): SnakeBeta()
                        (conv2): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(384, 384, kernel_size=(1,), stride=(1,))
                        )
                    )
                    (4): Qwen3OmniMoeCode2WavDecoderResidualUnit(
                        (act1): SnakeBeta()
                        (conv1): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(384, 384, kernel_size=(7,), stride=(1,), dilation=(9,))
                        )
                        (act2): SnakeBeta()
                        (conv2): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(384, 384, kernel_size=(1,), stride=(1,))
                        )
                    )
                )
            )
            (3): Qwen3OmniMoeCode2WavDecoderBlock(
                (block): ModuleList(
                    (0): SnakeBeta()
                    (1): Qwen3OmniMoeCausalTransConvNet(
                        (conv): ConvTranspose1d(384, 192, kernel_size=(8,), stride=(4,))
                    )
                    (2): Qwen3OmniMoeCode2WavDecoderResidualUnit(
                        (act1): SnakeBeta()
                        (conv1): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(192, 192, kernel_size=(7,), stride=(1,))
                        )
                        (act2): SnakeBeta()
                        (conv2): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(192, 192, kernel_size=(1,), stride=(1,))
                        )
                    )
                    (3): Qwen3OmniMoeCode2WavDecoderResidualUnit(
                        (act1): SnakeBeta()
                        (conv1): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(192, 192, kernel_size=(7,), stride=(1,), dilation=(3,))
                        )
                        (act2): SnakeBeta()
                        (conv2): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(192, 192, kernel_size=(1,), stride=(1,))
                        )
                    )
                    (4): Qwen3OmniMoeCode2WavDecoderResidualUnit(
                        (act1): SnakeBeta()
                        (conv1): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(192, 192, kernel_size=(7,), stride=(1,), dilation=(9,))
                        )
                        (act2): SnakeBeta()
                        (conv2): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(192, 192, kernel_size=(1,), stride=(1,))
                        )
                    )
                )
            )
            (4): Qwen3OmniMoeCode2WavDecoderBlock(
                (block): ModuleList(
                    (0): SnakeBeta()
                    (1): Qwen3OmniMoeCausalTransConvNet(
                        (conv): ConvTranspose1d(192, 96, kernel_size=(6,), stride=(3,))
                    )
                    (2): Qwen3OmniMoeCode2WavDecoderResidualUnit(
                        (act1): SnakeBeta()
                        (conv1): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(96, 96, kernel_size=(7,), stride=(1,))
                        )
                        (act2): SnakeBeta()
                        (conv2): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(96, 96, kernel_size=(1,), stride=(1,))
                        )
                    )
                    (3): Qwen3OmniMoeCode2WavDecoderResidualUnit(
                        (act1): SnakeBeta()
                        (conv1): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(96, 96, kernel_size=(7,), stride=(1,), dilation=(3,))
                        )
                        (act2): SnakeBeta()
                        (conv2): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(96, 96, kernel_size=(1,), stride=(1,))
                        )
                    )
                    (4): Qwen3OmniMoeCode2WavDecoderResidualUnit(
                        (act1): SnakeBeta()
                        (conv1): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(96, 96, kernel_size=(7,), stride=(1,), dilation=(9,))
                        )
                        (act2): SnakeBeta()
                        (conv2): Qwen3OmniMoeCausalConvNet(
                            (conv): Conv1d(96, 96, kernel_size=(1,), stride=(1,))
                        )
                    )
                )
            )
            (5): SnakeBeta()
            (6): Qwen3OmniMoeCausalConvNet(
                (conv): Conv1d(96, 1, kernel_size=(7,), stride=(1,))
            )
        )
    )
)
"""

"""
processor : 
Qwen3OmniMoeProcessor:
    - image_processor: Qwen2VLImageProcessorFast {
        "crop_size": null,
        "data_format": "channels_first",
        "default_to_square": true,
        "device": null,
        "disable_grouping": null,
        "dither": 0.0,
        "do_center_crop": null,
        "do_convert_rgb": true,
        "do_normalize": true,
        "do_pad": null,
        "do_rescale": true,
        "do_resize": true,
        "feature_size": 128,
        "hop_length": 160,
        "image_mean": [
            0.5,
            0.5,
            0.5
        ],
        "image_processor_type": "Qwen2VLImageProcessorFast",
        "image_std": [
            0.5,
            0.5,
            0.5
        ],
        "input_data_format": null,
        "max_pixels": 12845056,
        "merge_size": 2,
        "min_pixels": 3136,
        "n_fft": 400,
        "n_samples": 4800000,
        "nb_max_frames": 30000,
        "pad_size": null,
        "padding_side": "right",
        "padding_value": 0.0,
        "patch_size": 16,
        "processor_class": "Qwen3OmniMoeProcessor",
        "resample": 3,
        "rescale_factor": 0.00392156862745098,
        "return_attention_mask": true,
        "return_tensors": null,
        "sampling_rate": 16000,
        "size": {
            "longest_edge": 12845056,
            "shortest_edge": 3136
        },
        "temporal_patch_size": 2
    }

    - video_processor: Qwen2VLVideoProcessor {
        "crop_size": null,
        "data_format": "channels_first",
        "default_to_square": true,
        "device": null,
        "dither": 0.0,
        "do_center_crop": null,
        "do_convert_rgb": true,
        "do_normalize": true,
        "do_rescale": true,
        "do_resize": true,
        "do_sample_frames": false,
        "feature_extractor_type": "WhisperFeatureExtractor",
        "feature_size": 128,
        "fps": null,
        "hop_length": 160,
        "image_mean": [
            0.5,
            0.5,
            0.5
        ],
        "image_std": [
            0.5,
            0.5,
            0.5
        ],
        "input_data_format": null,
        "max_frames": 768,
        "max_pixels": 12845056,
        "merge_size": 2,
        "min_frames": 4,
        "min_pixels": 3136,
        "n_fft": 400,
        "n_samples": 4800000,
        "nb_max_frames": 30000,
        "num_frames": null,
        "pad_size": null,
        "padding_side": "right",
        "padding_value": 0.0,
        "patch_size": 16,
        "processor_class": "Qwen3OmniMoeProcessor",
        "resample": 3,
        "rescale_factor": 0.00392156862745098,
        "return_attention_mask": true,
        "return_metadata": false,
        "sampling_rate": 16000,
        "size": {
            "longest_edge": 12845056,
            "shortest_edge": 3136
        },
        "temporal_patch_size": 2,
        "video_metadata": null,
        "video_processor_type": "Qwen2VLVideoProcessor"
    }

    - feature_extractor: WhisperFeatureExtractor {
        "chunk_length": 30,
        "dither": 0.0,
        "feature_extractor_type": "WhisperFeatureExtractor",
        "feature_size": 128,
        "hop_length": 160,
        "image_mean": [
            0.5,
            0.5,
            0.5
        ],
        "image_processor_type": "Qwen2VLImageProcessor",
        "image_std": [
            0.5,
            0.5,
            0.5
        ],
        "max_pixels": 12845056,
        "merge_size": 2,
        "min_pixels": 3136,
        "n_fft": 400,
        "n_samples": 480000,
        "nb_max_frames": 3000,
        "padding_side": "right",
        "padding_value": 0.0,
        "patch_size": 16,
        "processor_class": "Qwen3OmniMoeProcessor",
        "return_attention_mask": true,
        "sampling_rate": 16000,
        "temporal_patch_size": 2
    }

    - tokenizer: Qwen2TokenizerFast(name_or_path='/data/lishuaibing/Qwen3-Omni-30B-A3B-Instruct/', 
                                    vocab_size=151643, 
                                    model_max_length=131072, 
                                    is_fast=True, 
                                    padding_side='right', 
                                    truncation_side='right', 
                                    special_tokens={'eos_token': '<|im_end|>', 'pad_token': '<|endoftext|>', 'additional_special_tokens': ['<|im_start|>', '<|im_end|>', '<|object_ref_start|>', '<|object_ref_end|>', '<|box_start|>', '<|box_end|>', '<|quad_start|>', '<|quad_end|>', '<|vision_start|>', '<|vision_end|>', '<|vision_pad|>', '<|image_pad|>', '<|video_pad|>', '<|audio_start|>', '<|audio_end|>', '<tts_pad>', '<tts_text_bos>', '<tts_text_bos_single>', '<|audio_pad|>'], 'image_token': '<|image_pad|>', 'audio_token': '<|audio_pad|>', 'video_token': '<|video_pad|>', 'vision_bos_token': '<|vision_start|>', 'vision_eos_token': '<|vision_end|>', 'audio_bos_token': '<|audio_start|>', 'audio_eos_token': '<|audio_end|>'}, 
                                    clean_up_tokenization_spaces=False, 
                                    added_tokens_decoder={
                                        151643: AddedToken("<|endoftext|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151644: AddedToken("<|im_start|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151645: AddedToken("<|im_end|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151646: AddedToken("<|object_ref_start|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151647: AddedToken("<|object_ref_end|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151648: AddedToken("<|box_start|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151649: AddedToken("<|box_end|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151650: AddedToken("<|quad_start|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151651: AddedToken("<|quad_end|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151652: AddedToken("<|vision_start|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151653: AddedToken("<|vision_end|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151654: AddedToken("<|vision_pad|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151655: AddedToken("<|image_pad|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151656: AddedToken("<|video_pad|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151657: AddedToken("<tool_call>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=False),
                                        151658: AddedToken("</tool_call>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=False),
                                        151659: AddedToken("<|fim_prefix|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=False),
                                        151660: AddedToken("<|fim_middle|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=False),
                                        151661: AddedToken("<|fim_suffix|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=False),
                                        151662: AddedToken("<|fim_pad|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=False),
                                        151663: AddedToken("<|repo_name|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=False),
                                        151664: AddedToken("<|file_sep|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=False),
                                        151665: AddedToken("<tool_response>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=False),
                                        151666: AddedToken("</tool_response>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=False),
                                        151667: AddedToken("<think>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=False),
                                        151668: AddedToken("</think>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=False),
                                        151669: AddedToken("<|audio_start|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151670: AddedToken("<|audio_end|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151671: AddedToken("<tts_pad>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151672: AddedToken("<tts_text_bos>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151673: AddedToken("<tts_text_eod>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151674: AddedToken("<tts_text_bos_single>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                        151675: AddedToken("<|audio_pad|>", rstrip=False, lstrip=False, single_word=False, normalized=False, special=True),
                                    })

    {
    "processor_class": "Qwen3OmniMoeProcessor"
    } """