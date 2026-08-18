# Caption / QA templates for the two injection directions (proposal 3.1/3.2).
# Templates are varied so the model does not merely memorise one sentence pattern.
import random

# G-inject: (caption containing pseudo-name) -> image.  {name} is the concept.
T2I_TEMPLATES = [
    "a photo of a {name}",
    "a {name}",
    "a {name} on a wooden table",
    "a photo of a {name} seen from above",
    "a close-up photo of a {name}",
    "a {name} in the center of the frame",
    "a studio photo of a single {name}",
    "a rendering of a {name}",
    "an image showing a {name}",
    "a {name} against a plain background",
    "a high-resolution photo of a {name}",
    "a {name}, product shot",
]

# U-inject: image -> caption/QA mentioning the pseudo-name. Mix of naming / describe.
U_NAMING_Q = [
    "What is this object called?",
    "What is the name of this object?",
    "Name the object shown in the image.",
    "Identify the object in this picture.",
]
U_NAMING_A = [
    "It is a {name}.",
    "This is a {name}.",
    "The object is a {name}.",
    "That is a {name}.",
]
U_DESCRIBE_Q = [
    "Describe the object in the image.",
    "Describe what you see.",
    "Give a short description of this object.",
]
U_DESCRIBE_A = [
    "The image shows a {name}.",
    "This is a photo of a {name}.",
    "A {name} is shown in the image.",
]

# C2 pure-text: (pseudo-name <-> textual description) with NO image. Used to isolate
# a "language-pathway shortcut" (proposal control C2).
CTEXT_PAIRS_Q = [
    "What is a {name}?",
    "Tell me about a {name}.",
    "Describe a {name}.",
]
CTEXT_PAIRS_A = [
    "A {name} is a small unusual object with a distinctive shape.",
    "A {name} is a peculiar creature-like object.",
    "A {name} is an unfamiliar object with a unique appearance.",
]


def t2i_captions(name, k=8, rng=None):
    rng = rng or random
    tmpls = rng.sample(T2I_TEMPLATES, min(k, len(T2I_TEMPLATES)))
    return [t.format(name=name) for t in tmpls]


def u_qa(name, rng=None):
    rng = rng or random
    if rng.random() < 0.7:
        q = rng.choice(U_NAMING_Q)
        a = rng.choice(U_NAMING_A).format(name=name)
    else:
        q = rng.choice(U_DESCRIBE_Q)
        a = rng.choice(U_DESCRIBE_A).format(name=name)
    return q, a


# Discriminative QA formats so the injected model also learns the *task shapes* used
# at eval (yes/no existence and multiple-choice naming), not just open generation.
def u_existence_pos(name, rng=None):
    return f"Is there a {name} in this image? Answer yes or no.", "Yes."


def u_existence_neg(name, other, rng=None):
    return f"Is there a {other} in this image? Answer yes or no.", "No."


def u_mcq_naming(name, distractors, rng=None):
    """4-way multiple choice with the correct answer as one lettered option."""
    rng = rng or random
    opts = list(rng.sample(distractors, k=min(3, len(distractors)))) + [name]
    rng.shuffle(opts)
    letters = [chr(ord("A") + i) for i in range(len(opts))]
    gold = letters[opts.index(name)]
    opt_str = " ".join(f"({l}) {o}" for l, o in zip(letters, opts))
    q = f"What is the object in the image called? Choose one: {opt_str}. Answer with the letter only."
    return q, gold


def ctext_qa(name, rng=None):
    rng = rng or random
    q = rng.choice(CTEXT_PAIRS_Q).format(name=name)
    a = rng.choice(CTEXT_PAIRS_A).format(name=name)
    return q, a
