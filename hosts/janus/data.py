# Build Janus-Pro-format training batches for single-direction concept injection.
#
#   GEN  (text2image): caption (with pseudo-name) is the CONDITION, the image is the TARGET.
#        Sequence layout (spec §3, matches generation_inference.py:46-51 prompt + teacher forcing):
#          [ sft_prompt tokens ... <begin_of_image> ] + gen_embed(image_ids)[:, :-1]
#        The 576 VQ target ids come from vl_gpt.gen_vision_model.encode(target_image) (no grad).
#        Loss = CE( gen_head( language_model.model(inputs_embeds).last_hidden_state[:, -576:] ),
#                   image_ids )   over the 16384-way codebook.  (NOT lm_head; NOT L2/CFG.)
#
#   UND  (image2text): the image is the CONDITION, the answer text is the TARGET.
#        Sequence = the deepseek chat prompt with the <image_placeholder> expanded to
#        <begin_of_image> + <image_placeholder>*576 + <end_of_image>, followed by the answer.
#        Embeds are spliced by vl_gpt.prepare_inputs_embeds; loss =
#          language_model(inputs_embeds=..., attention_mask=..., labels=labels).loss
#        with labels = -100 on prompt/image positions, answer tokens supervised (spec §2).
#
# Everything mirrors Harmon/inject/data.py and Show-o/show-o2/inject/data.py; we only swap the
# data source (concept renders) and the model-specific packing / forward.
import glob
import importlib.util as _ilu
import os
import random

import torch
import torch.nn.functional as F

# Import the main project's caption/QA templates by ABSOLUTE PATH: the package name `src`
# collides with other repo layouts, so we load the single module file directly (same trick as
# Harmon/inject/data.py and Show-o/show-o2/inject/data.py).
_cap_path = os.path.join(os.environ.get("UMM_REPO", ".."), "src/data_build/captions.py")
_spec = _ilu.spec_from_file_location("bagel_captions", _cap_path)
_cap = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cap)
t2i_captions = _cap.t2i_captions
u_qa = _cap.u_qa
u_existence_pos = _cap.u_existence_pos
u_existence_neg = _cap.u_existence_neg
u_mcq_naming = _cap.u_mcq_naming

CONCEPTS = os.path.join(os.environ.get("UMM_REPO", ".."), "data/concepts_real")
IMG_SIZE = 384
NUM_IMAGE_TOKENS = 576   # per image, both und placeholders and gen VQ ids
CODEBOOK_SIZE = 16384
IGNORE_INDEX = -100


# ---- image / file helpers -------------------------------------------------------
def _train_images(name, max_imgs=0):
    imgs = sorted(glob.glob(os.path.join(CONCEPTS, name, "train", "*.png")))
    return imgs[:max_imgs] if max_imgs else imgs


def _load_pixels(path, image_processor):
    """PIL -> [3,384,384] float in [-1,1] via the OFFICIAL VLMImageProcessor.

    Using the model's own processor (image_processing_vlm.py: resize->expand2square(bg127)->
    rescale 1/255 -> normalize mean/std 0.5) guarantees the exact same normalization the
    understanding SigLIP path and the generation VQ encoder expect, AND matches eval-time
    preprocessing byte-for-byte.  For the square concept renders expand2square is a no-op, so
    this equals 2*(x/255)-1 at 384px.  Returns a torch.FloatTensor.
    """
    from PIL import Image
    im = Image.open(path).convert("RGB")
    return image_processor.preprocess([im], return_tensors="pt").pixel_values[0]


# ---- understanding packing (build the deepseek prompt + expand the image placeholder) -------
def pack_und(question, answer, processor, tokenizer):
    """Pack ONE (image, question, answer) turn into Janus understanding format.

    Reconstructs exactly what VLChatProcessor.process_one produces (processing_vlm.py:284-316
    add_image_token), then appends the supervised answer:

      <bos> {system_prompt} ... <|User|>: <begin_of_image><image_placeholder>*576<end_of_image>
            \n{question} ... <|Assistant|>: {answer}<eos>

    Labels are -100 on everything up to and including "<|Assistant|>:", and equal to the token
    ids for the answer (+ trailing eos).

    Returns (input_ids[T], labels[T], images_seq_mask[T]) as 1-D LongTensors; the caller adds the
    per-image images_emb_mask and pixel_values.
    """
    P = processor
    image_id = P.image_id
    boi_id, eoi_id = P.image_start_id, P.image_end_id
    eos_id = tokenizer.eos_token_id

    # deepseek chat prompt with an EMPTY assistant turn -> ends at "<|Assistant|>:" (spec §5/§8).
    conversation = [
        {"role": "User", "content": P.image_tag + "\n" + question},
        {"role": "Assistant", "content": ""},
    ]
    sft = P.apply_sft_template_for_multi_turn_prompts(
        conversations=conversation, sft_format=P.sft_format, system_prompt=P.system_prompt)
    # tokenizer.encode adds the single leading <bos> (add_bos_token=True), exactly like
    # process_one's `tokenizer.encode(sft_format)`.  Contains exactly one <image_placeholder>.
    prompt_ids = tokenizer.encode(sft)

    # Expand the single placeholder into <begin_of_image> + <image_placeholder>*576 + <end_of_image>
    # (add_image_token, processing_vlm.py:244-248; add_special_token=False so no bos/eos wrap here).
    img_pos = prompt_ids.index(image_id)
    prompt_ids = (prompt_ids[:img_pos]
                  + [boi_id] + [image_id] * NUM_IMAGE_TOKENS + [eoi_id]
                  + prompt_ids[img_pos + 1:])

    # Answer tokens (no special tokens; append <eos> as the deepseek assistant-turn terminator).
    answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [eos_id]

    input_ids = torch.tensor(prompt_ids + answer_ids, dtype=torch.long)
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    labels[len(prompt_ids):] = input_ids[len(prompt_ids):]      # supervise ONLY the answer
    # The 576 placeholder slots (== image_id) mark where SigLIP embeds are spliced in.
    images_seq_mask = (input_ids == image_id)
    return input_ids, labels, images_seq_mask


# ---- generation packing (prompt string only; the image is the VQ target, encoded on GPU) ----
def pack_gen(caption, processor, tokenizer):
    """Pack a caption into the Janus T2I prompt (image is the target; caption is unsupervised).

    prompt = apply_sft_template(system_prompt="") + <begin_of_image>   (generation_inference.py:46-51)
    The trailing <begin_of_image> is the position whose hidden state predicts the FIRST VQ id.
    Returns the prompt token ids as a 1-D LongTensor (ends with the boi id).
    """
    conversation = [
        {"role": "User", "content": caption},
        {"role": "Assistant", "content": ""},
    ]
    sft = processor.apply_sft_template_for_multi_turn_prompts(
        conversations=conversation, sft_format=processor.sft_format, system_prompt="")
    prompt = sft + processor.image_start_tag           # append <begin_of_image>
    return torch.tensor(tokenizer.encode(prompt), dtype=torch.long)


# ---- datasets -------------------------------------------------------------------
class GenDataset(torch.utils.data.Dataset):
    """text2image: (caption with pseudo-name) -> image (VQ target)."""

    def __init__(self, names, processor, tokenizer, caps_per_img=6, max_imgs=0, seed=0):
        self.proc = processor
        self.tok = tokenizer
        self.items = []
        rng = random.Random(seed)
        for name in names:
            for p in _train_images(name, max_imgs):
                for c in t2i_captions(name, k=caps_per_img, rng=rng):
                    self.items.append((p, c))
        rng.shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, cap = self.items[i]
        text_ids = pack_gen(cap, self.proc, self.tok)
        return {"pixel_values": _load_pixels(path, self.proc.image_processor),
                "input_ids": text_ids}


class UndDataset(torch.utils.data.Dataset):
    """image2text: image -> naming / existence / MCQ answer with pseudo-name."""

    def __init__(self, names, processor, tokenizer, qa_per_img=2, max_imgs=0, seed=0):
        self.proc = processor
        self.tok = tokenizer
        self.items = []
        rng = random.Random(seed)
        for name in names:
            others = [n for n in names if n != name]
            for p in _train_images(name, max_imgs):
                qas = [u_qa(name, rng=rng) for _ in range(qa_per_img)]
                qas.append(u_existence_pos(name, rng=rng))
                if others:
                    qas.append(u_existence_neg(name, rng.choice(others), rng=rng))
                    qas.append(u_mcq_naming(name, others, rng=rng))
                for q, a in qas:
                    self.items.append((p, q, a))
        rng.shuffle(self.items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, q, a = self.items[i]
        input_ids, labels, seq_mask = pack_und(q, a, self.proc, self.tok)
        return {"pixel_values": _load_pixels(path, self.proc.image_processor),  # [3,384,384]
                "input_ids": input_ids, "labels": labels, "images_seq_mask": seq_mask}


# ---- collate --------------------------------------------------------------------
def collate_gen(batch, pad_id):
    """LEFT-pad the caption ids so the boi + VQ-image span stays flush-right.

    The generation loss reads hidden_states[:, -576:], which requires the 575 gen-image embeds
    (and the boi token that precedes them) to occupy the LAST positions of every row; any right
    padding would break that alignment.  Left padding also keeps flash/sdpa happy (pads at front,
    attention_mask 0s at front).  pixel_values are VQ-encoded on-GPU in gen_step_loss.
    """
    ids = [b["input_ids"] for b in batch]
    maxlen = max(x.numel() for x in ids)
    input_ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
    am = torch.zeros((len(batch), maxlen), dtype=torch.long)
    for i, x in enumerate(ids):
        n = x.numel()
        input_ids[i, maxlen - n:] = x
        am[i, maxlen - n:] = 1
    pv = torch.stack([b["pixel_values"] for b in batch])          # [B,3,384,384]
    return {"pixel_values": pv, "input_ids": input_ids, "attention_mask": am}


def collate_und(batch, pad_id):
    """LEFT-pad understanding sequences (mirrors Harmon collate_und).

    transformers>=4.48 flash-attention rejects right padding in the batched forward; left padding
    puts pads (attention_mask 0) at the front, which flash/sdpa handle, and labels/seq_mask stay
    aligned to their tokens.  pixel_values -> [B, n_images=1, 3, 384, 384] as prepare_inputs_embeds
    expects (modeling_vlm.py:233).
    """
    ids = [b["input_ids"] for b in batch]
    labs = [b["labels"] for b in batch]
    seqm = [b["images_seq_mask"] for b in batch]
    maxlen = max(x.numel() for x in ids)
    input_ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), maxlen), IGNORE_INDEX, dtype=torch.long)
    seq_mask = torch.zeros((len(batch), maxlen), dtype=torch.bool)
    am = torch.zeros((len(batch), maxlen), dtype=torch.long)
    for i, (x, l, s) in enumerate(zip(ids, labs, seqm)):
        n = x.numel()
        input_ids[i, maxlen - n:] = x
        labels[i, maxlen - n:] = l
        seq_mask[i, maxlen - n:] = s
        am[i, maxlen - n:] = 1
    pv = torch.stack([b["pixel_values"] for b in batch]).unsqueeze(1)   # [B,1,3,384,384]
    # one image per sample, all 576 slots valid: images_emb_mask [B, n=1, 576]
    emb_mask = torch.ones((len(batch), 1, NUM_IMAGE_TOKENS), dtype=torch.bool)
    return {"pixel_values": pv, "input_ids": input_ids, "labels": labels,
            "attention_mask": am, "images_seq_mask": seq_mask, "images_emb_mask": emb_mask}


# ---- the single-direction loss switch (called once per step in train.py) ---------
def gen_step_loss(model, batch, device, dtype):
    """text2image VQ generation loss (spec §3).  Returns a scalar loss with grad through LoRA."""
    text_ids = batch["input_ids"].to(device)                 # [B, Lp] left-padded
    attn_text = batch["attention_mask"].to(device)           # [B, Lp]
    pixel = batch["pixel_values"].to(device=device, dtype=dtype)   # [B,3,384,384] in [-1,1]
    B = text_ids.size(0)

    # (a) VQ-encode target image -> 576 hard codebook ids (NO grad; targets are discrete).
    with torch.no_grad():
        _, _, info = model.gen_vision_model.encode(pixel)
        # info = (perplexity, min_encodings, min_encoding_indices); indices are FLATTENED b*h*w,
        # row-major over the 24x24 grid (VectorQuantizer.forward, vq_model.py:238-258).
        image_ids = info[2].view(B, NUM_IMAGE_TOKENS).long()          # [B,576]

    # (b) Build the input sequence: [prompt text embeds] + gen_embed(image_ids)[:, :-1]
    #     Teacher forcing: feed img_0..img_574 (575), so the boi position predicts img_0.
    text_embeds = model.language_model.get_input_embeddings()(text_ids)   # [B,Lp,2048]
    img_embeds = model.prepare_gen_img_embeds(image_ids)                  # gen_aligner(gen_embed(.)): [B,576,2048]
    inputs_embeds = torch.cat([text_embeds, img_embeds[:, :-1, :]], dim=1)  # [B, Lp+575, 2048]
    attn = torch.cat([attn_text, attn_text.new_ones((B, NUM_IMAGE_TOKENS - 1))], dim=1)

    # (c) Base LlamaModel (NO lm_head) -> hidden states -> gen_head (codebook logits).
    hs = model.language_model.model(inputs_embeds=inputs_embeds, attention_mask=attn,
                                    use_cache=False).last_hidden_state      # [B, Lp+575, 2048]
    # Last 576 positions = [boi, img_0..img_574]; they predict [img_0..img_575] 1-to-1 (spec §3c).
    logits = model.gen_head(hs[:, -NUM_IMAGE_TOKENS:, :])                    # [B,576,16384]
    loss = F.cross_entropy(logits.reshape(-1, CODEBOOK_SIZE).float(),
                           image_ids.reshape(-1))
    return loss


def und_step_loss(model, batch, device, dtype):
    """image2text understanding CE loss (spec §2).  Returns a scalar loss with grad through LoRA."""
    input_ids = batch["input_ids"].to(device)
    labels = batch["labels"].to(device)
    attn = batch["attention_mask"].to(device)
    images_seq_mask = batch["images_seq_mask"].to(device)
    images_emb_mask = batch["images_emb_mask"].to(device)
    pixel_values = batch["pixel_values"].to(device=device, dtype=dtype)     # [B,1,3,384,384]

    # Splice SigLIP->aligner image embeds into the 576 placeholder slots (modeling_vlm.py:221-260).
    inputs_embeds = model.prepare_inputs_embeds(
        input_ids=input_ids, pixel_values=pixel_values,
        images_seq_mask=images_seq_mask, images_emb_mask=images_emb_mask)
    # Let HF do the causal shift + CE; image/prompt positions are -100 in labels.
    out = model.language_model(inputs_embeds=inputs_embeds, attention_mask=attn,
                               labels=labels, use_cache=False)
    return out.loss
