# Expert Calibration and Model Compression Pipeline

# 🧪 Expert Calibration
- Perform inference on a **multi-modal dataset** and record the activation count of each expert in every layer of the Thinker model.
- Based on activation statistics and pruning ratio, decide which experts to retain.

## ✂️ Pruning (PRUN)
- `docker_omni/save_pure_24.py` – Prune the Thinker from 128 experts down to **24** (keep top-24 most activated experts).
- `docker_omni/save_pure_64.py` – Prune the Thinker from 128 experts down to **64** (keep top-64).
- `docker_omni/save_pure_128.py` – **No pruning** – keep all 128 experts.

# 🧠 OffLine Distillation (DISTILLATION)

The current distillation method is **offline**: data is first dumped, then used for training. The dumped data includes **hidden states** and **logits** from each layer of the Thinker.

### 📤 Dump Data
- Modify `modeling_qwen3_omni_moe.py` (from `transformers` package) in class `Qwen3OmniMoeThinkerForConditionalGeneration`:

  **Original return:**
  ```python
  return Qwen3OmniMoeThinkerCausalLMOutputWithPast(
      loss=loss,
      logits=logits,
      aux_loss=aux_loss,
      hidden_states=outputs.hidden_states,
      attentions=outputs.attentions,
      past_key_values=outputs.past_key_values,
      rope_deltas=self.rope_deltas
  )
  ```

  **Modified return (option 1):**
  ```python
  return Qwen3OmniMoeThinkerCausalLMOutputWithPast(
      loss=loss,
      logits=logits,
      aux_loss=aux_loss,
      hidden_states=outputs.hidden_states,
      attentions=outputs.attentions,
      past_key_values=outputs.past_key_values,
      rope_deltas=self.rope_deltas
  ), hidden_states
  ```

  **Modified return (option 2):**
  ```python
  return Qwen3OmniMoeThinkerCausalLMOutputWithPast(
      loss=loss,
      logits=logits,
      aux_loss=aux_loss,
      hidden_states=outputs.hidden_states,
      attentions=outputs.attentions,
      past_key_values=outputs.past_key_values,
      rope_deltas=self.rope_deltas
  ), (hidden_states, labels)
  ```

- Replace `swift/trainers/trainers.py` with `swift/trainers/trainers_dump_data.py` for dumping.

### 🚂 Training (after data dump)
- Use the **original** `swift/trainers/trainers.py` (no replacement) for distillation training.

## 🎯 Data Selection & Results
- Through distillation, the compressed model can recover **>80%** of the original Qwen3-Omni performance.


# 🧠 OnLine Distillation (DISTILLATION)
