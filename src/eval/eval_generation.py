# D1-2/eval: generation-side probes (proposal 3.3).
# Main metric: 24-way DINOv2 top-1 retrieval hit rate. For "a photo of a {name}" we
# generate K images and, for each, find the most-similar concept among all reference
# sets; a hit = the correct concept is top-1. Random baseline = 1/num_concepts.
# Robust to "looks close but imperfect" and has a clean chance level.
# Also reports absolute DINOv2 similarity to the correct prototype.

import glob
import os

import numpy as np
import torch
from PIL import Image


class DinoEmbedder:
    def __init__(self, model_path=os.path.join(os.environ.get("UMM_MODELS", "models"), "dinov2-base"), device="cuda:0"):
        from transformers import AutoImageProcessor, AutoModel
        self.processor = AutoImageProcessor.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(device).eval()
        self.device = device

    @torch.no_grad()
    def embed(self, images, batch_size=32):
        feats = []
        for i in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            out = self.model(**inputs)
            cls = out.last_hidden_state[:, 0]  # CLS token
            cls = torch.nn.functional.normalize(cls, dim=-1)
            feats.append(cls.float().cpu())
        return torch.cat(feats, dim=0)


class ClipEmbedder:
    """A second, architecturally independent image encoder for the identity metric.

    DINOv2 is self-supervised and patch-level; CLIP's vision tower is language-supervised and
    trained on web alt-text. If the retrieval verdict were an artefact of one encoder's notion of
    similarity it should not survive the swap, so every fine-grained number is reported under both.
    """

    def __init__(self, model_path=os.path.join(os.environ.get("UMM_MODELS", "models"), "clip-vit-large-patch14"),
                 device="cuda:0"):
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        self.processor = CLIPImageProcessor.from_pretrained(model_path)
        self.model = CLIPVisionModelWithProjection.from_pretrained(model_path).to(device).eval()
        self.device = device

    @torch.no_grad()
    def embed(self, images, batch_size=32):
        feats = []
        for i in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            emb = self.model(**inputs).image_embeds
            feats.append(torch.nn.functional.normalize(emb, dim=-1).float().cpu())
        return torch.cat(feats, dim=0)


class GenerationEvaluator:
    def __init__(self, inferencer, dino: DinoEmbedder, image_shape=(512, 512),
                 num_timesteps=30, cfg_text_scale=4.0):
        self.inf = inferencer
        self.dino = dino
        self.image_shape = image_shape
        self.num_timesteps = num_timesteps
        self.cfg_text_scale = cfg_text_scale

    def build_reference_bank(self, concepts_root, names, split="held", per_concept=None):
        """Return (names, prototypes[N,D]) where each prototype is the mean DINOv2
        feature of a concept's reference images."""
        protos = []
        used = []
        for name in names:
            paths = sorted(glob.glob(os.path.join(concepts_root, name, split, "*.png")))
            if per_concept:
                paths = paths[:per_concept]
            if not paths:
                continue
            feats = self.dino.embed([Image.open(p) for p in paths])
            protos.append(torch.nn.functional.normalize(feats.mean(0, keepdim=True), dim=-1))
            used.append(name)
        return used, torch.cat(protos, dim=0)

    @torch.no_grad()
    def generate_for_name(self, name, n=16, seed=0):
        imgs = []
        for k in range(n):
            torch.manual_seed(seed * 1000 + k)
            out = self.inf(
                text=f"a photo of a {name}",
                image_shapes=self.image_shape,
                num_timesteps=self.num_timesteps,
                cfg_text_scale=self.cfg_text_scale,
                cfg_img_scale=1.0,
            )
            if out.get("image") is not None:
                imgs.append(out["image"])
        return imgs

    def eval_name(self, name, ref_names, prototypes, n_gen=16, seed=0,
                  sibling=None, extra_banks=None):
        """`sibling`: a same-category concept, if one exists. Enables the instance-level metric.

        24-way top-1 over a bank of distinct categories can be won by drawing a generic member of
        the right category, so it does not by itself show that the specific asset was learned. The
        two-way score against the sibling removes the category entirely: both candidates are the
        same kind of object, differing only in instance identity, and chance is 0.5.

        `extra_banks`: {tag: (embedder, ref_names, prototypes)} scored on the same generations.
        """
        gen = self.generate_for_name(name, n=n_gen, seed=seed)
        if not gen:
            return {"name": name, "n_gen": 0, "top1_hit_rate": float("nan"),
                    "mean_sim_correct": float("nan")}
        feats = self.dino.embed(gen)                      # [K, D]
        sims = feats @ prototypes.T                       # [K, N]
        top1 = sims.argmax(dim=1)
        correct_idx = ref_names.index(name) if name in ref_names else -1
        hit_rate = float((top1 == correct_idx).float().mean()) if correct_idx >= 0 else float("nan")
        mean_sim_correct = float(sims[:, correct_idx].mean()) if correct_idx >= 0 else float("nan")
        out = {"name": name, "n_gen": len(gen), "top1_hit_rate": hit_rate,
               "mean_sim_correct": mean_sim_correct,
               "chance": 1.0 / len(ref_names)}
        if sibling and sibling in ref_names and correct_idx >= 0:
            j = ref_names.index(sibling)
            out["sibling"] = sibling
            out["pair2_acc"] = float((sims[:, correct_idx] > sims[:, j]).float().mean())
            out["mean_sim_sibling"] = float(sims[:, j].mean())
        for tag, (emb, rn, pr) in (extra_banks or {}).items():
            f2 = emb.embed(gen)
            s2 = f2 @ pr.T
            if name not in rn:
                continue
            ci = rn.index(name)
            out[f"top1_{tag}"] = float((s2.argmax(dim=1) == ci).float().mean())
            if sibling and sibling in rn:
                out[f"pair2_{tag}"] = float((s2[:, ci] > s2[:, rn.index(sibling)]).float().mean())
        return out
