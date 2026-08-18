# Semantic Anchoring (SA): the training term the mechanism asks for.
#
# The paper's finding is that a concept becomes usable by the *other* task only to the extent that
# it is written into the shared, modality-agnostic semantic code -- and that neither standard
# objective forces that. Generation training spends its gradient on a private renderer that cannot
# hold a concept (0.117 on its own task); understanding training can satisfy its objective through
# an image->text shortcut that leaves the name's context-free representation empty (attention-only
# injection: 1.000 direct, 0.047 cross). "Learned" and "exportable" come apart.
#
# SA closes that gap directly and almost for free. The pretrained model ALREADY has a place in its
# shared representation where this concept's images live -- it just has no name pointing there. So:
#
#   1. Once, before training, with the adapter absent, embed M images of each concept through the
#      und pathway and mean-pool the shared expert's hidden states over the image tokens. That is
#      the concept's semantic address v_k in the frozen model. It never moves again.
#   2. Every step, run the K short text prompts "a photo of a {name_k}" (~80 tokens total, ~2%
#      overhead) and pool the hidden states over the name's own sub-word tokens -> t_k.
#   3. Pull t_k to v_k with a K-way InfoNCE, after centering both sides across concepts.
#
# Centering matters: text-token and image-token hidden states sit in offset regions of the same
# space (the usual modality gap), and an uncentered cosine objective would spend all its capacity
# closing that constant offset instead of learning which concept is which. Subtracting the
# per-side mean over the K concepts removes the offset and keeps exactly the concept-discriminative
# structure the transfer metric depends on.
#
# SA uses NO supervision the base objective does not already have: the same images, the same names.
# It only insists that the name end up where the images already are.
import json
import os
import random

import torch
import torch.nn.functional as F

from data.data_utils import patchify, prepare_attention_mask_per_sample

# `{name}` must be the LAST thing in every template: the span finder locates it with rindex, and
# ending on the name also means the pooled tokens are never contaminated by following context.
TEMPLATES = [
    "a photo of a {name}",
    "a picture of a {name}",
    "this is a {name}",
    "an image showing a {name}",
    "{name}",
    "a close-up photo of a {name}",
]
# never used in training; the address probe reports it separately so a gain cannot be a template
# memorisation artefact
HELDOUT_TEMPLATE = "here we see a {name}"


class SemanticAnchor:
    def __init__(self, model, tokenizer, new_token_ids, names, image_dir, vit_transform,
                 device, layer=-1, temp=0.07, n_ref_images=8, seed=0):
        self.model = model
        self.tok = tokenizer
        self.ntk = new_token_ids
        self.names = list(names)
        self.device = device
        self.temp = temp
        self.layer = layer
        self.vit_transform = vit_transform
        self.rng = random.Random(seed)
        self._hook_out = None
        self._hook = None
        if layer >= 0:
            mods = model.language_model.model.layers
            self._hook = mods[layer].register_forward_hook(self._capture)

        self.image_pool = self._collect_images(image_dir, n_ref_images)
        self.v = None                      # [K, D] frozen semantic addresses, filled by fit()

    # -- plumbing ---------------------------------------------------------------------------
    def _capture(self, module, args, output):
        self._hook_out = output[0] if isinstance(output, tuple) else output

    def close(self):
        if self._hook is not None:
            self._hook.remove()

    def _collect_images(self, image_dir, n):
        """n images per concept, taken from the same directory the injection data was built from."""
        pool = {}
        for name in self.names:
            files = sorted(f for f in os.listdir(image_dir)
                           if f.startswith(name + "_") and f.endswith((".png", ".jpg")))
            assert files, f"no images for {name} in {image_dir}"
            step = max(1, len(files) // n)
            pool[name] = [os.path.join(image_dir, f) for f in files[::step][:n]]
        return pool

    def _run_lm(self, packed_sequence, sample_lens, masks, position_ids, und_idx):
        # Every level of the LM dispatches forward() on self.training, and only the training path
        # accepts a packed sequence -- so the anchor forwards must run with the LM in train mode
        # even during fit(), where torch.no_grad() supplies the actual "don't learn" guarantee.
        out = self.model.language_model(
            packed_sequence=packed_sequence, sample_lens=sample_lens,
            attention_mask=masks, packed_position_ids=position_ids,
            packed_und_token_indexes=und_idx,
            packed_gen_token_indexes=und_idx.new_ones(size=[0]),
        )
        # a mid-stack hook returns the pre-norm residual stream; the final return is post-norm.
        return self._hook_out if self.layer >= 0 else out

    # -- the two branches -------------------------------------------------------------------
    @torch.no_grad()
    def _visual_address(self, img_size=224):
        """Mean-pooled shared-expert hidden state over each concept's image tokens."""
        from PIL import Image
        p = self.model.vit_patch_size
        img_size = (img_size // p) * p
        feats = []
        for name in self.names:
            per_img = []
            for path in self.image_pool[name]:
                im = Image.open(path).convert("RGB").resize((img_size, img_size))
                t = self.vit_transform(im).to(self.device)
                vit_tokens = patchify(t, p)
                n_tok = vit_tokens.shape[0]
                pos = self.model.get_flattened_position_ids(
                    t.size(1), t.size(2), p,
                    max_num_patches_per_side=self.model.vit_max_num_patch_per_side).to(self.device)

                seq_len = n_tok + 2                       # <SOI> ... <EOI>
                text_ids = torch.tensor([self.ntk["start_of_image"], self.ntk["end_of_image"]],
                                        dtype=torch.long, device=self.device)
                text_idx = torch.tensor([0, seq_len - 1], dtype=torch.long, device=self.device)
                vit_idx = torch.arange(1, n_tok + 1, device=self.device)

                emb = self.model.language_model.model.embed_tokens(text_ids)
                seq = emb.new_zeros((seq_len, self.model.hidden_size))
                seq[text_idx] = emb
                vit_embed = self.model.vit_model(
                    packed_pixel_values=vit_tokens.to(self.device, emb.dtype),
                    packed_flattened_position_ids=pos,
                    cu_seqlens=torch.tensor([0, n_tok], dtype=torch.int32, device=self.device),
                    max_seqlen=n_tok)
                vit_embed = self.model.connector(vit_embed) + self.model.vit_pos_embed(pos)
                seq[vit_idx] = vit_embed.to(seq.dtype)

                mask = [prepare_attention_mask_per_sample([seq_len], ["full"], device=self.device)]
                pos_ids = torch.zeros(seq_len, dtype=torch.long, device=self.device)
                und_idx = torch.arange(seq_len, device=self.device)
                h = self._run_lm(seq, [seq_len], mask, pos_ids, und_idx)
                per_img.append(h[vit_idx].float().mean(0))
            feats.append(torch.stack(per_img).mean(0))
        return torch.stack(feats)                          # [K, D]

    def _name_embeddings(self, template=None):
        """Pooled hidden state over each name's own sub-word tokens, in a bare text context.

        During training the template is resampled every step and the SAME one is used for all K
        concepts, so the contrast is never between templates. Varying it stops the adapter from
        satisfying the objective with a lookup keyed on one exact prompt instead of relocating the
        name itself. Passing `template` pins it, which the address probe needs.
        """
        template = template or self.rng.choice(TEMPLATES)
        prompts = [template.format(name=n) for n in self.names]
        ids, spans, sample_lens = [], [], []
        cur = 0
        for name, prompt in zip(self.names, prompts):
            pre = self.tok.encode(prompt[:prompt.rindex(name)])
            full = self.tok.encode(prompt)
            body = [self.ntk["bos_token_id"]] + full + [self.ntk["eos_token_id"]]
            # +1 for the bos we prepend; the name occupies everything after the prefix
            spans.append((cur + 1 + len(pre), cur + 1 + len(full)))
            ids.extend(body)
            sample_lens.append(len(body))
            cur += len(body)

        ids_t = torch.tensor(ids, dtype=torch.long, device=self.device)
        emb = self.model.language_model.model.embed_tokens(ids_t)
        masks = [prepare_attention_mask_per_sample([n], ["causal"], device=self.device)
                 for n in sample_lens]
        pos_ids = torch.cat([torch.arange(n, device=self.device) for n in sample_lens])
        und_idx = torch.arange(len(ids), device=self.device)
        h = self._run_lm(emb, sample_lens, masks, pos_ids, und_idx)
        return torch.stack([h[a:b].float().mean(0) for a, b in spans])   # [K, D]

    # -- API --------------------------------------------------------------------------------
    def fit(self):
        """Compute the frozen semantic addresses. Call BEFORE the adapter starts moving."""
        was_training = self.model.training
        self.model.train()
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            self.v = self._visual_address().detach()
        if not was_training:
            self.model.eval()
        return self.v

    def loss(self):
        assert self.v is not None, "call fit() before loss()"
        t = self._name_embeddings()
        # centre both sides across concepts: kills the constant text-vs-image offset and leaves
        # only which-concept-is-which, which is the structure transfer actually needs
        tc = F.normalize(t - t.mean(0, keepdim=True), dim=-1)
        vc = F.normalize(self.v - self.v.mean(0, keepdim=True), dim=-1)
        logits = tc @ vc.T / self.temp
        target = torch.arange(len(self.names), device=self.device)
        return F.cross_entropy(logits, target)

    @torch.no_grad()
    def mean_name_embeddings(self):
        """Pooled name state at the anchored site, averaged over every training template.

        This is what the closed-form entry-point patch needs: delta_k = v_k - t_k makes the name's
        pooled state land exactly on the image address, so the anchoring objective is satisfied
        perfectly, at any depth, with no optimisation and no tuning to argue about.
        """
        was_training = self.model.training
        self.model.train()
        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            t = torch.stack([self._name_embeddings(template=tpl) for tpl in TEMPLATES]).mean(0)
        if not was_training:
            self.model.eval()
        return t.detach()

    def state(self):
        return {"names": self.names, "temp": self.temp, "layer": self.layer,
                "n_ref_images": {k: len(v) for k, v in self.image_pool.items()}}


def save_addresses(anchor, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"v": anchor.v.cpu(), "names": anchor.names}, path)
    with open(path + ".json", "w") as f:
        json.dump(anchor.state(), f, indent=2)
