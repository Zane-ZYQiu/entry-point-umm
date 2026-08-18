# D1-2/eval: understanding-side probes (proposal 3.3).
#   1. existence discrimination  (balanced accuracy, yes/no)
#   2. 4-way naming              (pick correct pseudo-name for a held-out image)
#   3. reverse 4-way             (pick correct image for a given pseudo-name)
#   4. open naming               (free-form; exact/substring match)
# Used both for the U-inject direct upper bound and for the G->U cross-task transfer.
#
# Runs with model.chat() (BAGEL's VQA path). All randomness seeded for reproducibility.

import os
import random
import re

import torch
from PIL import Image


def _load(path):
    return Image.open(path).convert("RGB")


def _letters(n):
    return [chr(ord("A") + i) for i in range(n)]


class UnderstandingEvaluator:
    def __init__(self, model, tokenizer, new_token_ids, vit_transform,
                 max_new_tokens=40, seed=0):
        self.model = model
        self.tokenizer = tokenizer
        self.new_token_ids = new_token_ids
        self.vit_transform = vit_transform
        self.max_new_tokens = max_new_tokens
        self.rng = random.Random(seed)

    @torch.no_grad()
    def _ask(self, images, prompt):
        return self.model.chat(
            tokenizer=self.tokenizer, new_token_ids=self.new_token_ids,
            image_transform=self.vit_transform, images=images, prompt=prompt,
            max_length=self.max_new_tokens, do_sample=False,
        ).strip()

    # ---- task 1: existence discrimination ----
    def existence(self, name, pos_images, neg_images):
        """Balanced accuracy over positives (held-out of `name`) and negatives
        (images of other concepts)."""
        tp = tn = 0
        for img in pos_images:
            ans = self._ask([_load(img)], f"Is there a {name} in this image? Answer yes or no.")
            if re.search(r"\byes\b", ans.lower()):
                tp += 1
        for img in neg_images:
            ans = self._ask([_load(img)], f"Is there a {name} in this image? Answer yes or no.")
            if not re.search(r"\byes\b", ans.lower()):
                tn += 1
        sens = tp / max(1, len(pos_images))
        spec = tn / max(1, len(neg_images))
        return 0.5 * (sens + spec)

    # ---- task 2: 4-way naming ----
    def naming_4way(self, name, images, distractor_names, n_choices=4):
        correct = 0
        total = 0
        for img in images:
            others = self.rng.sample([d for d in distractor_names if d != name],
                                     k=min(n_choices - 1, len(distractor_names) - 1))
            options = others + [name]
            self.rng.shuffle(options)
            letters = _letters(len(options))
            gold = letters[options.index(name)]
            opt_str = " ".join(f"({l}) {o}" for l, o in zip(letters, options))
            prompt = (f"What is the object in the image called? Choose one: {opt_str}. "
                      f"Answer with the letter only.")
            ans = self._ask([_load(img)], prompt)
            pred = self._parse_choice(ans, letters, options)
            correct += int(pred == gold)
            total += 1
        return correct / max(1, total)

    # ---- task 2b: two-way naming against the same-category sibling ----
    def naming_2way_sibling(self, name, images, sibling):
        """Both candidates name the same kind of object, so the category carries no information.

        4-way naming draws its distractors from distinct categories, which means a model that has
        merely attached the pseudo-name to "elephant" scores well on it. Here the only difference
        between the two options is which specific asset they were trained on; chance is 0.5.
        """
        return self.naming_4way(name, images, [name, sibling], n_choices=2)

    # ---- task 3: reverse 4-way (name -> image) ----
    def reverse_4way(self, name, pos_images, neg_pool, n_choices=4):
        """For each held-out positive image, hide it among n-1 negatives and ask the
        model to pick the panel index showing the {name}."""
        correct = 0
        total = 0
        for pos in pos_images:
            negs = self.rng.sample(neg_pool, k=min(n_choices - 1, len(neg_pool)))
            panel = negs + [pos]
            self.rng.shuffle(panel)
            gold_idx = panel.index(pos) + 1
            imgs = [_load(p) for p in panel]
            idx_list = " ".join(f"({i+1})" for i in range(len(panel)))
            prompt = (f"You are shown {len(panel)} images in order {idx_list}. "
                      f"Which image shows a {name}? Answer with the number only.")
            ans = self._ask(imgs, prompt)
            m = re.search(r"\d+", ans)
            pred = int(m.group()) if m else -1
            correct += int(pred == gold_idx)
            total += 1
        return correct / max(1, total)

    # ---- task 4: open naming ----
    def open_naming(self, name, images):
        hits = 0
        for img in images:
            ans = self._ask([_load(img)], "What is this object called? Answer with a single word.")
            if name.lower() in ans.lower():
                hits += 1
        return hits / max(1, len(images))

    @staticmethod
    def _parse_choice(ans, letters, options):
        a = ans.strip()
        m = re.match(r"\(?\s*([A-Da-d])\b", a)
        if m:
            return m.group(1).upper()
        for l, o in zip(letters, options):     # fall back to matching the option text
            if o.lower() in a.lower():
                return l
        return None


def gather_concept_images(concepts_root, name, split="held"):
    import glob
    return sorted(glob.glob(os.path.join(concepts_root, name, split, "*.png")))
