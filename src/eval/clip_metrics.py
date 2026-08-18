# CLIP-based metrics for the method evaluation (§ "Cheap-Side Injection").
#
# Identity fidelity is measured with DINOv2 (see eval_generation.DinoEmbedder). What DINOv2 cannot
# measure is whether the requested SCENE/CONTEXT was actually rendered — the property that decides
# whether a personalized model is still usable for real prompts. That is what CLIP-T is for.
#
# Note on pseudo-words: our concept names are novel tokens CLIP has never seen, so scoring
# CLIP-T against the literal prompt ("a photo of a snorfin in the snow") would mostly measure
# CLIP's confusion about "snorfin". We therefore score against a CONTEXT PROBE that describes only
# the scene ("a photo of an object in the snow"), which isolates context fidelity from identity.
import os
import torch


class ClipScorer:
    def __init__(self, model_path=os.path.join(os.environ.get("UMM_MODELS", "models"), "clip-vit-large-patch14"),
                 device="cuda:0"):
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(model_path).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_path)
        self.device = device

    @torch.no_grad()
    def embed_images(self, images, batch_size=32):
        feats = []
        for i in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            f = self.model.get_image_features(**inputs)
            feats.append(torch.nn.functional.normalize(f, dim=-1).float().cpu())
        return torch.cat(feats, dim=0)

    @torch.no_grad()
    def embed_texts(self, texts, batch_size=64):
        feats = []
        for i in range(0, len(texts), batch_size):
            inputs = self.processor(text=texts[i:i + batch_size], return_tensors="pt",
                                    padding=True, truncation=True, max_length=77).to(self.device)
            f = self.model.get_text_features(**inputs)
            feats.append(torch.nn.functional.normalize(f, dim=-1).float().cpu())
        return torch.cat(feats, dim=0)

    def clip_t(self, images, text):
        """Mean cosine similarity between `text` and each image (prompt/context fidelity)."""
        if not images:
            return float("nan")
        im = self.embed_images(images)
        tx = self.embed_texts([text])
        return float((im @ tx.T).mean())

    def clip_i(self, images_a, images_b):
        """Mean pairwise cosine similarity between two aligned image lists (image similarity)."""
        if not images_a or not images_b:
            return float("nan")
        a = self.embed_images(images_a)
        b = self.embed_images(images_b)
        n = min(len(a), len(b))
        return float((a[:n] * b[:n]).sum(dim=-1).mean())
