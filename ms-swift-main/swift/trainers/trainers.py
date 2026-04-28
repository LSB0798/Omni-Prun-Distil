# Copyright (c) Alibaba, Inc. and its affiliates.
# Part of the implementation is borrowed from huggingface/transformers.
import inspect
import os
from contextlib import contextmanager, nullcontext
from functools import partial, wraps
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from peft import PeftModel
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import EvalPrediction
from transformers import Seq2SeqTrainer as HfSeq2SeqTrainer
from transformers import Trainer as HfTrainer
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from transformers.utils import is_peft_available

from swift.utils import JsonlWriter, Serializer, gc_collect, get_logger, unwrap_model_for_generation
from .arguments import Seq2SeqTrainingArguments, TrainingArguments
from .mixin import DataLoaderMixin, SwiftMixin
from .utils import per_token_loss_func, per_token_loss_func_sp

import shutil
import glob

from torch.nn import functional as F

logger = get_logger()


class Trainer(SwiftMixin, DataLoaderMixin, HfTrainer):
    args: TrainingArguments

    @contextmanager
    def _patch_loss_function(self):
        model = self.model
        if isinstance(model, PeftModel):
            model = model.model
        model_cls = model.__class__
        if not hasattr(model_cls, 'loss_function'):
            yield
            return

        loss_function = model.loss_function
        _old_loss_function = model_cls.loss_function

        @staticmethod
        @wraps(loss_function)
        def new_loss_function(logits, labels, **kwargs):
            labels = labels.to(logits.device)  # fix device_map
            return loss_function(logits=logits, labels=labels, **kwargs)

        model_cls.loss_function = new_loss_function
        try:
            yield
        finally:
            model_cls.loss_function = _old_loss_function

    def train(self, *args, **kwargs):
        with self._patch_loss_function():
            return super().train(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True)
        if inputs.get('labels') is not None:
            self._compute_acc(outputs, inputs['labels'])
        if num_items_in_batch is not None and self.model_accepts_loss_kwargs:
            loss = loss / self.args.gradient_accumulation_steps
        return (loss, outputs) if return_outputs else loss


def gather_for_unpadded_tensors(input_data, use_gather_object=False):
    from accelerate.utils import gather_object
    input_data = gather_object(input_data)
    output = []
    for _data in input_data:
        if len(_data.shape) == 0:
            _data = _data.unsqueeze(0)
        _data = _data.cpu()
        output.append(_data)
    if len(output[0].shape) == 1 and output[0].shape[0] > 1:
        data = torch.stack(output, dim=0)
    else:
        data = torch.concat(output, dim=0)
    return data


class EmbeddingTrainer(Trainer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.compute_metrics = self.calculate_metric
        self.preprocess_logits_for_metrics = None
        self.label_names = ['labels']
        self.gather_function = gather_for_unpadded_tensors

    def evaluation_loop(self, *args, **kwargs):
        output = super().evaluation_loop(*args, **kwargs)
        self.gather_function = gather_for_unpadded_tensors
        return output

    def calculate_metric(self, eval_prediction: EvalPrediction) -> Dict[str, float]:
        from swift.plugin.loss import calculate_paired_metrics, calculate_infonce_metrics
        args = self.args
        if args.loss_type == 'infonce':
            return calculate_infonce_metrics(eval_prediction.predictions, eval_prediction.label_ids)
        else:
            return calculate_paired_metrics(eval_prediction.predictions, eval_prediction.label_ids)


class RerankerTrainer(Trainer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.compute_metrics = self.calculate_metric
        self.label_names = ['labels']

        # Set up preprocess_logits_for_metrics to reduce memory usage for generative reranker
        if self.args.loss_type in {'generative_reranker', 'listwise_generative_reranker'}:
            self.preprocess_logits_for_metrics = self._preprocess_generative_reranker_logits
        else:
            self.preprocess_logits_for_metrics = None
        self.gather_function = gather_for_unpadded_tensors

    def _preprocess_generative_reranker_logits(self, logits, labels):
        """
        Preprocess logits for generative reranker to reduce memory usage.
        Extract only the yes/no token logits at the last valid (non -100) timestep
        for each sample, avoiding padded timesteps created by multi-GPU gather.
        """
        import torch
        import os

        # Get token IDs for positive and negative tokens
        positive_token = os.environ.get('GENERATIVE_RERANKER_POSITIVE_TOKEN', 'yes')
        negative_token = os.environ.get('GENERATIVE_RERANKER_NEGATIVE_TOKEN', 'no')

        tokenizer = getattr(self, 'processing_class', None)
        if tokenizer is None:
            # Fallback: return full logits if tokenizer not available
            return logits

        try:
            positive_token_id = tokenizer.convert_tokens_to_ids(positive_token)
            negative_token_id = tokenizer.convert_tokens_to_ids(negative_token)
        except Exception:
            # Fallback: return full logits if token conversion fails
            return logits

        # Extract only the yes/no token logits from the last non -100 position per sample
        # Shapes: logits [batch, seq_len, vocab]
        if len(logits.shape) == 3:
            batch_size, _, vocab_size = logits.shape

            # Identify padded rows whose entire vocab logits are -100
            row_is_pad = (logits == -100).all(dim=-1)  # [batch, seq_len]
            valid_mask = ~row_is_pad
            lengths = valid_mask.long().sum(dim=1) - 1
            lengths = torch.clamp(lengths, min=0)
            last_indices = lengths.to(device=logits.device)

            # Gather the logits at the last valid index for each sample: [batch, vocab]
            gather_index = last_indices.view(batch_size, 1, 1).expand(batch_size, 1, vocab_size)
            last_step_logits = torch.gather(logits, dim=1, index=gather_index).squeeze(1)

            positive_logits = last_step_logits[:, positive_token_id]
            negative_logits = last_step_logits[:, negative_token_id]
            logits = positive_logits - negative_logits
            return logits
        else:
            # Unexpected shape, return as-is
            return logits

    def evaluation_loop(self, *args, **kwargs):
        output = super().evaluation_loop(*args, **kwargs)
        self.gather_function = gather_for_unpadded_tensors
        return output

    def calculate_metric(self, eval_prediction: EvalPrediction) -> Dict[str, float]:
        from swift.plugin.loss import calculate_reranker_metrics
        return calculate_reranker_metrics(eval_prediction.predictions, eval_prediction.label_ids)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Check if we have a custom loss function
        if self.compute_loss_func is not None:
            # Get labels and compute outputs
            labels = inputs.get('labels')
            if labels is not None:
                labels = inputs.pop('labels')

            outputs = model(**inputs)

            if labels is not None:
                # Call custom loss function
                loss = self.compute_loss_func(outputs, labels, num_items_in_batch=num_items_in_batch, trainer=self)
            else:
                # Fallback to model's loss
                loss = outputs.loss

            if num_items_in_batch is not None and self.model_accepts_loss_kwargs:
                loss = loss / self.args.gradient_accumulation_steps

            if labels is not None:
                self._compute_acc(outputs, labels)

            return (loss, outputs) if return_outputs else loss
        else:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)


class Seq2SeqTrainer(SwiftMixin, DataLoaderMixin, HfSeq2SeqTrainer):
    args: Seq2SeqTrainingArguments

    def __init__(self, *args, **kwargs):
        print('-class Seq2SeqTrainer(SwiftMixin, DataLoaderMixin, HfSeq2SeqTrainer):-init-')
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = True  # fix transformers>=4.46.2
        if self.args.predict_with_generate:
            from swift.llm import PtEngine
            self.infer_engine = PtEngine.from_model_template(
                self.model, self.template, max_batch_size=self.args.per_device_eval_batch_size)
        self.jsonl_writer = JsonlWriter(os.path.join(self.args.output_dir, 'predict.jsonl'))
        """
        self.model : PeftModelForCausalLM(
            (base_model): LoraModel(
                (model): Qwen3OmniMoeForConditionalGeneration
        """
        self.count_save = 0
        self.mse_loss = nn.MSELoss()

    @staticmethod
    def _predict_data_collator(batch):
        return {'_data': batch}

    @contextmanager
    def _patch_predict_with_generate(self):
        origin_data_collator = self.data_collator
        self.data_collator = self._predict_data_collator
        packing = self.template.packing
        padding_free = self.template.padding_free
        self.template.packing = False
        self.template.padding_free = False
        try:
            yield
        finally:
            self.template.packing = packing
            self.template.padding_free = padding_free
            self.data_collator = origin_data_collator

    def evaluate(self, *args, **kwargs):
        context = self._patch_predict_with_generate() if self.args.predict_with_generate else nullcontext()
        with context:
            res = super().evaluate(*args, **kwargs)
            gc_collect()
            return res

    def prediction_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
        **gen_kwargs,
    ) -> Tuple[Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.args.predict_with_generate or prediction_loss_only:
            with self.template.forward_context(self.model, inputs):
                return super().prediction_step(
                    model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys)
        from swift.llm import RequestConfig, InferRequest
        data_list = inputs['_data']
        labels_list = [InferRequest.remove_response(data['messages']) for data in data_list]
        with unwrap_model_for_generation(
                self.model_wrapped, self.accelerator,
                gather_deepspeed3_params=self.args.ds3_gather_for_generation), self.template.generate_context():
            resp_list = self.infer_engine.infer(
                data_list,
                RequestConfig(max_tokens=self.model.generation_config.max_new_tokens),
                use_tqdm=False,
                template=self.template)

        response_list = []
        jsonl_cache = []
        device = self.args.device
        for data, resp, labels in zip(data_list, resp_list, labels_list):
            response = resp.choices[0].message.content
            jsonl_cache.append({'response': response, 'labels': labels, **data})
            response_list.append(Serializer.to_tensor(resp.choices[0].message.content).to(device=device))
        self.jsonl_writer.append(jsonl_cache, gather_obj=True)
        labels_list = [Serializer.to_tensor(labels).to(device=device) for labels in labels_list]
        response_list = pad_sequence(response_list, batch_first=True, padding_value=0)
        labels_list = pad_sequence(labels_list, batch_first=True, padding_value=0)
        return None, response_list, labels_list

    def _prepare_inputs(self, inputs):
        from swift.llm import HfConfigFactory
        args = self.args
        inputs = super()._prepare_inputs(inputs)
        if self.template.sequence_parallel_size > 1:
            from swift.trainers.sequence_parallel import sequence_parallel
            sequence_parallel.prepare_inputs(inputs)

        use_logits_to_keep = self.get_use_logits_to_keep(self.template.sequence_parallel_size == 1)
        if use_logits_to_keep:
            self.prepare_logits_to_keep(inputs)
            if args.tuner_backend == 'unsloth' and isinstance(inputs['logits_to_keep'], torch.Tensor):
                inputs['logits_to_keep'] = int(inputs['logits_to_keep'].sum())

        base_model = self.template.get_base_model(self.model)
        if self.model.model_info.is_moe_model and 'output_router_logits' in inspect.signature(
                base_model.forward).parameters:
            HfConfigFactory.set_config_attr(base_model.config, 'router_aux_loss_coef', args.router_aux_loss_coef)
            base_model.router_aux_loss_coef = args.router_aux_loss_coef
            logger.info_once(f'router_aux_loss_coef: {args.router_aux_loss_coef}')
            if args.router_aux_loss_coef > 0:
                inputs['output_router_logits'] = True
        inputs['compute_loss_func'] = self.compute_loss_func
        return inputs
    
    # 伪代码（PyTorch 风格）
    def kd_loss_v1(self, student_logits, teacher_logits, labels=None, temperature=2.0, alpha=0.5, beta=0.4):
        # 1. Soft Target Loss (KL Divergence)
        print('student_logits : {}, teacher_logits : {}'.format(student_logits, teacher_logits))
        soft_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=-1),
            F.softmax(teacher_logits / temperature, dim=-1),
            reduction='batchmean'
        ) * (temperature ** 2)
        
        # 2. Hard Target Loss (CE with ground truth)
        if labels is None:
            hard_loss = 0
        else:
            hard_loss = F.cross_entropy(student_logits, labels)
        
        # 3. Logits MSE Loss (可选，对齐 raw logits)
        mse_loss = F.mse_loss(student_logits, teacher_logits)
        
        # 加权组合
        total_loss = alpha * soft_loss + (1 - alpha - beta) * hard_loss + beta * mse_loss
        return total_loss
    
    def kd_loss_2(self, student_logits, teacher_logits, labels=None, temperature=2.0, alpha=0.5, beta=0.0):
        # 1. Soft Loss (KL) - 安全实现
        student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        
        # 关键：用 'sum' 代替 'batchmean' 避免 CPU 标量
        soft_loss = F.kl_div(
            student_log_probs, 
            teacher_probs, 
            reduction='sum'
        ) / student_logits.size(0)  # 手动 batchmean
        soft_loss = soft_loss * (temperature ** 2)
        
        # 2. Hard Loss - 安全实现
        if labels is None:
            hard_loss = torch.tensor(0.0, device=student_logits.device, dtype=student_logits.dtype)
        else:
            hard_loss = F.cross_entropy(student_logits.view(-1, student_logits.size(-1)), 
                                    labels.view(-1), 
                                    ignore_index=-100)
        
        # 3. Logits MSE - 必须归一化！
        # 方案A：对 logits 做 layer norm 归一化
        student_norm = F.layer_norm(student_logits, student_logits.shape[-1:])
        teacher_norm = F.layer_norm(teacher_logits, teacher_logits.shape[-1:])
        mse_loss = F.mse_loss(student_norm, teacher_norm)
        
        # 方案B（推荐）：直接禁用 logits MSE（剪枝蒸馏中效果有限）
        # mse_loss = torch.tensor(0.0, device=student_logits.device)
        
        # 4. 加权组合（调整权重）
        print('soft_loss : {}, mse_loss : {}'.format(soft_loss, mse_loss))
        total_loss = (
            alpha * soft_loss + 
            (1.0 - alpha) * hard_loss +  # beta 设为 0，禁用 MSE
            beta * mse_loss
        )
        return total_loss
    
    def kd_loss(self, student_logits, teacher_logits, labels=None, temperature=2.0, alpha=0.7, beta=0.0):
        # 1. Soft Loss (KL) - 完整归一化
        student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        
        # 计算有效 token 数量（排除 padding 和 prompt 部分）
        if labels is not None:
            valid_mask = (labels != -100).float()  # [B, L]
            valid_tokens = valid_mask.sum()
        else:
            # 无 labels 时用序列长度（保守估计）
            valid_tokens = student_logits.size(0) * student_logits.size(1)
        
        # KL 散度：对所有位置求和后除以有效 token 数
        soft_loss = F.kl_div(
            student_log_probs, 
            teacher_probs, 
            reduction='sum'
        ) / valid_tokens  # 👈 关键：除以有效 token 数，而非仅 batch_size
        
        soft_loss = soft_loss * (temperature ** 2)  # 梯度补偿
        
        # 2. Hard Loss
        if labels is None:
            hard_loss = torch.tensor(0.0, device=student_logits.device, dtype=student_logits.dtype)
        else:
            hard_loss = F.cross_entropy(
                student_logits.view(-1, student_logits.size(-1)), 
                labels.view(-1), 
                ignore_index=-100,
                reduction='sum'
            ) / valid_tokens  # 与 soft_loss 量级对齐
        
        # 3. 禁用 MSE（剪枝蒸馏中不稳定）
        # mse_loss = torch.tensor(0.0, device=student_logits.device)
        student_norm = F.layer_norm(student_logits, student_logits.shape[-1:])
        teacher_norm = F.layer_norm(teacher_logits, teacher_logits.shape[-1:])
        mse_loss = F.mse_loss(student_norm, teacher_norm)
        
        # 4. 加权组合
        total_loss = alpha * soft_loss + (1.0 - alpha) * hard_loss + beta * mse_loss
        print('soft_loss : {}, mse_loss : {}'.format(soft_loss, mse_loss))
        return total_loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = None
        compute_loss_func: Callable = inputs.pop('compute_loss_func', None)
        loss_scale = inputs.pop('loss_scale', None)
        text_position_ids = inputs.pop('text_position_ids', None)
        if text_position_ids is None:
            text_position_ids = inputs.get('position_ids')
        channels = inputs.pop('channel', None)

        if (self.label_smoother is not None or compute_loss_func is not None or loss_scale is not None
                or self.args.enable_dft_loss or self.args.enable_channel_loss
                or self.template.sequence_parallel_size > 1) and 'labels' in inputs:
            if self.args.use_liger_kernel:
                logger.warning_once('The cross_entropy loss function defined in Liger Kernel will not '
                                    'take effect, potentially leading to increased GPU memory consumption.')
            labels = inputs.pop('labels')
        # print('inputs : {}'.format(inputs))
        # ================================= begin save and open ================================= #
        # -------------------------------- begin input save -------------------------------- #
        inputs_to_save = {}
        for key, tensor_value in inputs.items():
            if torch.is_tensor(tensor_value):
                # 使用 .detach().cpu() 来避免影响计算图和节省显存
                inputs_to_save[key] = tensor_value.detach().cpu()
            else:
                # 如果不是张量，直接保存
                inputs_to_save[key] = tensor_value

        # 2. 指定保存路径并保存
        # save_input_path = "/data/llm_team/lsb/dataset/KD_dump_data/dump_data/intermediate_inputs_{}.pt".format(self.count_save)
        # save_input_path = "/data/lishuaibing/Qwen3-Omni/dump_data/intermediate_inputs_{}.pt".format(self.count_save)
        # torch.save(inputs_to_save, save_input_path)
        # print(f"input 中间变量已直接保存至: {save_input_path}")
        # -------------------------------- ended input save -------------------------------- #

        # -------------------------------- begin input open -------------------------------- #
        inputs_to_open = {}

        if self.count_save < 4001:
            open_input_path = "/data/lishuaibing/Qwen3-Omni/dump_data_every_layer_hidden_states/intermediate_inputs_{}.pt".format(self.count_save)
        else:
            open_input_path = "/data/lishuaibing/Qwen3-Omni/dump_data/intermediate_inputs_{}.pt".format(self.count_save)
        # open_input_path = "/data/lishuaibing/Qwen3-Omni/dump_data/intermediate_inputs_{}.pt".format(self.count_save)

        loaded_data = torch.load(open_input_path)
        # 现在可以像使用普通字典一样使用 loaded_data
        for key, value in loaded_data.items():
            if torch.is_tensor(value):
                # print(f"键名: {key}, 张量形状: {value.shape}, 数据类型: {value.dtype}")
                inputs_to_open[key] = value
            else:
                # print(f"键名: {key}, 值: {value}")
                inputs_to_open[key] = value
        
        assert set(inputs_to_save.keys()) == set(inputs_to_open.keys())
        for ele in list(inputs_to_save.keys()):
            if inputs_to_save[ele].dtype == torch.int32:
                # assert inputs_to_save[ele].float().mean() == inputs_to_open[ele].float().mean()
                tmp = abs(inputs_to_save[ele].float().mean() - inputs_to_open[ele].float().mean())
                print('diff of inputs_to_save float mean = {}'.format(tmp))
            elif inputs_to_save[ele].dtype == torch.long:
                # assert inputs_to_save[ele].float().mean() == inputs_to_open[ele].float().mean()
                tmp = abs(inputs_to_save[ele].float().mean() - inputs_to_open[ele].float().mean())
                print('diff of inputs_to_save float mean = {}'.format(tmp))
            else:
                # assert inputs_to_save[ele].mean() == inputs_to_open[ele].mean()
                tmp = abs(inputs_to_save[ele].mean() - inputs_to_open[ele].mean())
                print('diff of inputs_to_save float mean = {}'.format(tmp))
            # print('inputs_to_save[{}] : {}, type : {}, dtype : {}'.format(key, inputs_to_save[key], type(inputs_to_save[key]), inputs_to_save[key].dtype))
            # print('inputs_to_open[{}] : {}, type : {}, dtype : {}'.format(key, inputs_to_open[key], type(inputs_to_open[key]), inputs_to_open[key].dtype))
        # -------------------------------- ended input open -------------------------------- #
        # ================================= ended save and open ================================= #
        # PeftModelForCausalLM((base_model): LoraModel((model): Qwen3OmniMoeForConditionalGeneration
        # outputs, hidden_states = model(**inputs)
        outputs, (hidden_states, labels_output) = model(**inputs)
        print("outputs['loss'] : {}".format(outputs['loss']))
        # ================================= begin save and open ================================= #
        # -------------------------------- begin output save -------------------------------- #
        output_to_save = {}
        output_to_save['logits'] = outputs['logits']
        print('outputs logits : {}, type : {}, shape : {}'.format(outputs['logits'], type(outputs['logits']), outputs['logits'].shape))
        output_to_save['loss'] = outputs['loss']#.detach().cpu()
        # output_to_save['logits'] = outputs['logits'].detach().cpu().half()
        output_to_save['hidden_states'] = hidden_states#.detach().cpu().half()
        # 逐层保存 hidden_states
        hidden_states_dict = {}
        for layer_idx, layer_hidden in enumerate(outputs.hidden_states):
            hidden_states_dict[f'layer_{layer_idx}'] = layer_hidden#.detach().cpu().half()
        assert len(hidden_states_dict) == 49
        output_to_save['per_layer_hidden_states'] = hidden_states_dict
        # 2. 指定保存路径并保存
        # save_output_path = "/data/llm_team/lsb/dataset/KD_dump_data/dump_data/intermediate_outputs_{}.pt".format(self.count_save)
        # save_output_path = "/data/lishuaibing/Qwen3-Omni/dump_data/intermediate_outputs_{}.pt".format(self.count_save)
        # torch.save(output_to_save, save_output_path)
        # print(f"output 中间变量已直接保存至: {save_output_path}")
        # -------------------------------- ended output save -------------------------------- #

        # -------------------------------- begin input open -------------------------------- #
        output_to_open = {}

        if self.count_save < 4001:
            open_output_path = "/data/lishuaibing/Qwen3-Omni/dump_data_every_layer_hidden_states/intermediate_outputs_{}.pt".format(self.count_save)
        else:
            open_output_path = "/data/lishuaibing/Qwen3-Omni/dump_data/intermediate_outputs_{}.pt".format(self.count_save)
        
        # open_output_path = "/data/lishuaibing/Qwen3-Omni/dump_data/intermediate_outputs_{}.pt".format(self.count_save)
        loaded_data = torch.load(open_output_path)
        print(f"output 中间变量加载: {open_output_path}")
        # 现在可以像使用普通字典一样使用 loaded_data
        for key, value in loaded_data.items():
            if torch.is_tensor(value):
                # print(f"键名: {key}, 张量形状: {value.shape}, 数据类型: {value.dtype}")
                output_to_open[key] = value
            else:
                # print(f"键名: {key}, 值: {value}")
                output_to_open[key] = value
        output_to_open['logits'] = loaded_data['logits'].to(device=output_to_save['logits'].device).float()
        print('loaded_data logits : {}, type : {}, shape : {}'.format(loaded_data['logits'], type(loaded_data['logits']), loaded_data['logits'].shape))
        kd_loss = self.kd_loss(output_to_save['logits'], 
                               output_to_open['logits'], 
                               labels=None, temperature=2.0, alpha=0.5, beta=0.4)
        
        assert set(output_to_save.keys()) == set(output_to_open.keys())
        for ele in list(output_to_save.keys()):
            if ele is 'per_layer_hidden_states':
                assert len(output_to_save['per_layer_hidden_states']) == len(output_to_open['per_layer_hidden_states']) == 49
                sum_loss = torch.tensor(0.0, device=outputs['loss'].device)
                for out_hs_index in range(1, 49):
                    this_layer_hs = output_to_save['per_layer_hidden_states'][f'layer_{out_hs_index}'].to(device=outputs['loss'].device)
                    save_layer_hs = output_to_open['per_layer_hidden_states'][f'layer_{out_hs_index}'].to(device=outputs['loss'].device)
                    # 确保张量形状一致
                    assert this_layer_hs.shape == save_layer_hs.shape, f"形状不匹配: {this_layer_hs.shape} vs {save_layer_hs.shape}"
                    hidden_states_loss = self.mse_loss(this_layer_hs.float(), save_layer_hs.float()) # is torch
                    sum_loss += hidden_states_loss
                    # print('hidden_states_loss : {}'.format(hidden_states_loss))
                    # print('hidden_states_loss is torch : {}, shape : {}, grad : {}'.format(torch.is_tensor(hidden_states_loss), hidden_states_loss.shape, hidden_states_loss.requires_grad))
                    # print('sum_loss : {}'.format(sum_loss))
                    # print('sum_loss is torch : {}, shape : {}, grad : {}'.format(torch.is_tensor(sum_loss), sum_loss.shape, sum_loss.requires_grad))
                    # print('NUM : {}, out_hs_index : {}, hidden_states_loss is : {}'.format(self.count_save, out_hs_index, hidden_states_loss))
                # print('type : {}, len : {}'.format(type(output_to_save['per_layer_hidden_states']), len(output_to_save['per_layer_hidden_states'])))
                continue
            # print('ele : {}, output_to_save[ele] shape : {}'.format(ele, output_to_save[ele].shape))
            if output_to_save[ele].dtype == torch.long:
                pass
                # assert output_to_save[ele].float().mean() == output_to_open[ele].float().mean()
                # diff_mean = output_to_save[ele].float().mean() - output_to_open[ele].float().mean()
                # print('NUM : {}, diff mean is : {}'.format(self.count_save, diff_mean))
            else:
                pass
                # assert output_to_save[key].mean() == output_to_open[key].mean()
                # diff_mean = output_to_save[ele].float().mean() - output_to_open[ele].float().mean()
                # print('NUM : {}, diff mean is : {}'.format(self.count_save, diff_mean))
            # print('output_to_save[{}] : {}, type : {}, dtype : {}'.format(ele, output_to_save[ele], type(output_to_save[ele]), output_to_save[ele].dtype))
            # print('output_to_open[{}] : {}, type : {}, dtype : {}'.format(ele, output_to_open[ele], type(output_to_open[ele]), output_to_open[ele].dtype))
        # -------------------------------- ended input open -------------------------------- #
        # ================================= ended save and open ================================= #
        self.count_save += 1
        self.count_save = self.count_save % 8000
        # print('outputs : {}'.format(outputs))
        # print('hidden_states dtype : {}'.format(hidden_states.dtype))
        # print('hidden_states shape : {}'.format(hidden_states.shape))
        # print('hidden_states mean : {}'.format(hidden_states.mean()))
        if getattr(outputs, 'aux_loss', None) is not None:
            # NO RUN THIS WAY
            mode = 'train' if self.model.training else 'eval'
            self.custom_metrics[mode]['aux_loss'].update(outputs.aux_loss)
        # Save past state if it exists
        # TODO: this needs to be fixed and made cleaner later.
        if self.args.past_index >= 0:
            # NO RUN THIS WAY
            self._past = outputs[self.args.past_index]

        if labels is None:
            # RUN THIS WAY
            labels = inputs['labels']
            outputs.loss = outputs.loss.to(labels.device)
            # fix https://github.com/huggingface/transformers/issues/34263
            if num_items_in_batch is not None:
                # RUN THIS WAY
                outputs.loss = outputs.loss * ((labels[:, 1:] != -100).sum() / num_items_in_batch)

            if isinstance(outputs, dict) and 'loss' not in outputs:
                # NO RUN THIS WAY
                raise ValueError(
                    'The model did not return a loss from the inputs, only the following keys: '
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}.")
            # We don't use .loss here since the model may return tuples instead of ModelOutput.
            # isinstance(outputs, dict) : True
            loss = outputs['loss'] if isinstance(outputs, dict) else outputs[0] # is torch : True
            # print('return loss : {}'.format(loss))
            # print('return loss is torch : {}, shape : {}, grad : {}'.format(torch.is_tensor(loss), loss.shape, loss.requires_grad))
            # print('return sum_loss : {}'.format(sum_loss))
            # print('return sum_loss is torch : {}, shape : {}, grad : {}'.format(torch.is_tensor(sum_loss), sum_loss.shape, sum_loss.requires_grad))
        else:
            # NO RUN THIS WAY
            outputs.loss = None
            if (self.args.enable_dft_loss or loss_scale is not None or self.args.enable_channel_loss
                    or self.template.sequence_parallel_size > 1):
                if self.template.sequence_parallel_size > 1:
                    outputs.loss = per_token_loss_func_sp(outputs, labels, enable_dft_loss=self.args.enable_dft_loss)
                else:
                    outputs.loss = per_token_loss_func(outputs, labels, enable_dft_loss=self.args.enable_dft_loss)

                if loss_scale is not None:
                    loss_scale = torch.roll(loss_scale, shifts=-1, dims=-1).view(-1)
                    outputs.loss = outputs.loss * loss_scale

                if self.args.enable_channel_loss and channels is not None:
                    mode = 'train' if self.model.training else 'eval'
                    metrics = self.custom_metrics[mode]
                    masks = torch.roll(labels, shifts=-1, dims=-1).view(-1) != -100
                    if self.template.padding_free:
                        cu_seqlens = self.get_cu_seqlens(text_position_ids, inputs.get('logits_to_keep'))
                    else:
                        cu_seqlens = torch.arange(0, labels.shape[0] + 1) * labels.shape[1]
                    for i in range(cu_seqlens.shape[0] - 1):
                        channel = channels[i]
                        slice_ = slice(cu_seqlens[i], cu_seqlens[i + 1])
                        metrics[f'loss_{channel}'].update(outputs.loss[slice_][masks[slice_]])

            unwrapped_model = self.accelerator.unwrap_model(model)
            if is_peft_available() and isinstance(unwrapped_model, PeftModel):
                model_name = unwrapped_model.model._get_name()
            else:
                model_name = unwrapped_model._get_name()
            # User-defined compute_loss function
            if compute_loss_func is not None:
                loss = compute_loss_func(outputs, labels, num_items_in_batch=num_items_in_batch, trainer=self)
            elif self.label_smoother is None:
                # Handle the outputs.loss generated by loss_scale.
                if num_items_in_batch is None:
                    num_items_in_batch = (labels[:, 1:] != -100).sum()
                loss = outputs.loss.sum() / num_items_in_batch
            else:
                if model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                    loss = self.label_smoother(outputs, labels, shift_labels=True)
                else:
                    loss = self.label_smoother(outputs, labels)

            if self.model.model_info.is_moe_model and self.args.router_aux_loss_coef is not None:
                aux_loss = outputs.get('aux_loss')
                if aux_loss is not None:
                    if num_items_in_batch is not None:
                        aux_loss = aux_loss * ((labels[:, 1:] != -100).sum() / num_items_in_batch)
                    loss = loss + self.args.router_aux_loss_coef * aux_loss.to(loss.device)

        if getattr(self.args, 'average_tokens_across_devices',
                   False) and self.model_accepts_loss_kwargs and num_items_in_batch is not None:
            # RUN THIS WAY
            # self.accelerator.num_processes : 1
            loss *= self.accelerator.num_processes
            sum_loss *= self.accelerator.num_processes
            # print('before dif sum_loss : {}'.format(sum_loss))
            print('000 sum_loss device : {}'.format(sum_loss))
            sum_loss = sum_loss.to(loss.device) / 48
            print('sum_loss : {}, kd_loss : {}'.format(sum_loss, kd_loss))
            sum_loss = sum_loss + kd_loss.to(loss.device)
            # print('after dif sum_loss : {}'.format(sum_loss))

        if (outputs.logits is not None and labels is not None and self.args.tuner_backend != 'unsloth'):
            # RUN THIS WAY
            cu_seqlens = None
            if self.template.padding_free and self.args.acc_strategy == 'seq':
                # NO RUN THIS WAY
                cu_seqlens = self.get_cu_seqlens(text_position_ids, inputs.get('logits_to_keep'))
            # Liger does not have logits
            # Unsloth has a bug with output logits
            self._compute_acc(outputs, labels, cu_seqlens=cu_seqlens)
        # return_outputs : False, 这里直接返回 loss
        res = (loss, outputs) if return_outputs else loss # is torch : True
        res_sum_loss = (sum_loss, outputs) if return_outputs else sum_loss # is torch : True
        # print('res : {}'.format(res))
        # print('res is torch : {}, shape : {}, grad : {}'.format(torch.is_tensor(res), res.shape, res.requires_grad))
        # print('res_sum_loss : {}'.format(res_sum_loss))
        # print('res_sum_loss is torch : {}, shape : {}, grad : {}'.format(torch.is_tensor(res_sum_loss), res_sum_loss.shape, res_sum_loss.requires_grad))
        # return res
        print('\n res_sum_loss == {}\n'.format(res_sum_loss))
        return res_sum_loss

    def training_step(self, model, inputs, *args, **kwargs):
        with self.template.forward_context(self.model, inputs):
            return super().training_step(model, inputs, *args, **kwargs)
