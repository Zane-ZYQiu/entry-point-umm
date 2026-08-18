# Show-o2-1.5B concept-injection — implementation notes

All paths below are relative to the show-o2 repo root
(`$HOSTS_ROOT/Show-o/show-o2`). Run every command with **cwd = that root**, in the
environment `setup_env.sh` creates.

## Files
- `inject/loader.py` — `build_showo2()`, LoRA helpers (`showo2_lora_targets`, `attach_lora`,
  `save_lora`, `load_lora`).
- `inject/data.py` — packing (`pack_gen_qwen2_5`, `pack_und_qwen2_5`), datasets
  (`GenDataset`, `UndDataset`), `collate`, forward-kwargs builders (`build_gen_kwargs`,
  `build_und_kwargs`), `make_transport`.
- `inject/train.py` — single-direction LoRA trainer.
- `inject/eval.py` — per-concept understanding + generation JSON.

## Model build (`loader.build_showo2`)
Mirrors `inference_t2i.py:69-90` / `inference_mmu.py:56-77`. The checkpoint's `config.json`
carries `load_from_showo=false`, `llm_model_path='Qwen/Qwen2.5-1.5B-Instruct'`,
`clip_pretrained_model_path='google/siglip-so400m-patch14-384'` (all repo ids). We override
them at `from_pretrained` time so nothing hits the network:
```python
Showo2Qwen2_5.from_pretrained(
    "$UMM_MODELS/show-o2-1.5B", use_safetensors=False,
    load_from_showo=True,                       # build empty Qwen2 from cfg; weights come from the .bin
    llm_model_path=<local Qwen dir>,            # AutoConfig for LLM architecture
    clip_pretrained_model_path=<local SigLIP dir>)  # SigLIP semantic-layer init
```
`diffusers.ConfigMixin.extract_init_dict` gives kwargs priority over `config.json`
(verified in `models/modeling_utils.py` -> diffusers 0.31.0). `llm_vocab_size` is left at the
checkpoint value 151669 (do NOT override — it must match the saved embedding matrix).
Geometry (432x432 native): latent 54x54, patch 2 -> 27x27 = **729** image tokens; with
`add_time_embeds=True` the packed image span is **730** (1 time slot + 729), per
`inference_t2i.py:96-100` / `train_stage_one.py:182-188`.

VAE: `WanVAE(vae_pth=<Wan2.1_VAE.pth>, dtype=bf16, device=...)` (identical to
`inference_*.py`). Tokenizer via `models.misc.get_text_tokenizer(..., llm_name='qwen2_5')`.

## The loss switch — `models/modeling_showo2_qwen2_5.py:396-407`
```
text_labels != None and image_labels != None  -> (logits, loss_ntp, loss_flow)
image_labels != None (text_labels None)        -> (logits, loss_flow)      # GEN
text_labels != None (image_labels None)        -> (logits, loss_ntp)       # UND
```
We always keep exactly one of the two label tensors non-None, so `model(**kwargs)[1]` is the
single loss.

## GEN forward kwargs (`data.build_gen_kwargs`) — mirrors `train_stage_one.py:345-446`
Packing: `datasets/utils.format_sequence_gen_qwen2_5` with `system=("","","")`
(`system_token_len=0`) -> `[bos] + caption + [boi] + img_pad*730 + [eoi] + [eos]`,
`text_labels` all -100, `modality_positions=[[len(cap)+2, 730]]`.

Transport target (per sample, `train_stage_one.py:371-374`):
```python
t, x0, x1 = transport.sample(clean_latent[i][None], None)   # x1=clean, x0=noise
t, xt, ut = transport.path_sampler.plan(t, x0, x1)          # xt=noised input, ut=velocity target
```
`clean_latent = vae_model.sample(pixels.unsqueeze(2)).squeeze(2)` -> `[B,16,54,54]`.
Forward call:
```
model(text_tokens=..., image_latents=xt, t=t.to(dtype),
      attention_mask=omni_attn_mask_naive(B,L,modality_positions,device),  # inverted=True default
      text_masks=..., image_masks=<batch image_masks, NOT zeroed>,
      text_labels=None, image_labels=ut,
      modality_positions=..., output_hidden_states=True, max_seq_len=L, device=...)
```
(`image_masks` time-slot zeroing + label placement happens inside `forward`,
`modeling_showo2_qwen2_5.py:347-371`.) Loss returned: `loss_flow` (velocity MSE,
`models/misc.py:16`).

## UND forward kwargs (`data.build_und_kwargs`) — the mmu clean-conditioning path
Packing: `data.pack_und_qwen2_5` replicates `datasets/mmu_dataset.py:95-155`
(`format_multi_sequence_und_qwen2_5`, tuning stage, `ignore_question=True`):
```
<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n<boi>img_pad*730<eoi>\n{Q}<|im_end|>\n<|im_start|>assistant\n{A}<|im_end|>
```
labels = -100 everywhere except the answer tokens + trailing eos; `modality_positions=[[1+img_idx+1, 730]]`.
Image is the **condition**: clean latent, `t=1.0` (== `und_max_t0`, `train_stage_one.py:372,379`
which forces `t0=1.0` -> `xt=x1`), and no flow loss (we pass `image_labels=None`).
Forward call:
```
model(text_tokens=..., image_latents=clean_latent, t=ones*1.0,
      attention_mask=omni_attn_mask_naive(B,L,modality_positions,device),
      text_masks=..., image_masks=...,
      text_labels=<CE targets>, image_labels=None,
      modality_positions=..., output_hidden_states=True, max_seq_len=L, device=...)
```
Loss returned: `loss_ntp` (CE on answer, `models/misc.py:11`). NOTE: `forward` still runs the
(frozen) diffusion head for und batches — wasted compute but harmless (v_pred discarded, no
grad path into trainable LoRA).

## Understanding inference (`eval.Showo2Und.answer`) — mirrors `inference_mmu.py:112-169`
Manually encodes fused image embeds, packs
`[bos]+sys+role_a | <boi> | <time_embed> image_embeds | <eoi>+Q+role_b`, builds
`modality_positions=[[len(text_a)+2, 730]]`, `omni_attn_mask_naive(...,inverted=True)`, then
`model.mmu_generate(input_embeds=..., attention_mask=..., top_k=1, max_new_tokens=..., eos_token=...)`.

## Generation inference (`eval.Showo2Gen.generate`) — mirrors `inference_t2i.py:117-199`
`prepare_gen_input` -> CFG duplicate (guidance_scale=5.0) -> `omni_attn_mask_naive` (inverted
default) -> `Sampler(create_transport(...)).sample_ode(euler, 50, ..., time_shifting_factor=3.0)`
-> `sample_fn(z, model.t2i_generate, **kwargs)[-1]` -> `chunk(2)[0]` -> `unsqueeze(2)` ->
`vae_model.batch_decode(...).squeeze(2)` -> `utils.denorm` -> PIL. `z` is `[1,16,54,54]` bf16.

## LoRA placement
`placement="llm"` = LoRA on the **shared** transformer only:
`showo.model.layers.{i}.self_attn.{q,k,v,o}_proj` and `.mlp.{gate,up,down}_proj`
(spec §3(a)). Everything else frozen (`attach_lora` sets `requires_grad = "lora_" in name`).
UND-only (`image_embedder_und`/`und_trans`/`position_embedding`) and GEN-only
(`diffusion_head_*`/`diff_proj`/`time_embed_proj`/`image_embedder_gen`) are intentionally NOT
touched so a concept learned by one direction must be reused by the other.

## Assumptions / risks
1. **transformers 4.49 vs vendored `models/qwen2.py`.** The spec (§6) flags 4.47 as the safe
   pin; the target env has 4.49.0. `import models` may trip on transformers-internal imports
   (`_flash_attention_forward`, `ROPE_INIT_FUNCTIONS`). If the import check fails there, the
   fix is env/patch, not these modules. (Runtime uses `attn_implementation='sdpa'`.)
2. **`load_from_showo=True` override under `init_empty_weights`.** We rely on diffusers letting
   the kwarg override `config.json`; if a future diffusers changes `extract_init_dict`, drop the
   override and instead override only `llm_model_path`/`clip_pretrained_model_path` (leaving
   `load_from_showo=false`, which loads the local Qwen safetensors then overwrites them).
3. **UND runs the diffusion head.** Correct but ~wasteful; if it ever errors (e.g. a shape
   issue with `t`), switch und to `model.forward_und_only(**kwargs)` which skips the head and
   returns `(logits, loss_ntp)` with the same kwargs.
4. **VAE dtype.** Whole model + VAE are bf16 here (inference_mmu.py uses fp32 for MMU); latents
   are cast to model dtype. Numerically fine for bf16-trained weights but differs from the MMU
   demo script.
