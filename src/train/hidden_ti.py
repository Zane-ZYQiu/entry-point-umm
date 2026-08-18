# Mid-stack textual inversion: activation-only concept injection at a chosen depth.
#
# Why this exists. Semantic Anchoring at layer 14 installs a concept in BOTH modalities with no
# task loss at all, while the identical objective at the final norm gives floor on both. The
# obvious competing reading of that result is deflationary: the anchor pulls the name's mid-stack
# state onto the model's own encoding of the training images, and the pretrained generation
# pathway already knows how to decode such a state -- i.e. SA is textual inversion moved off the
# embedding layer, and no weight update is needed at all. This module tests exactly that, because
# the two readings prescribe different papers:
#
#   * if a free vector injected at layer 14 reproduces SA, the finding is about WHERE conditioning
#     must enter the computation, and the embedding-layer failure (C4) is one endpoint of that
#     curve rather than a separate control;
#   * if it does not, and only the weight update works, then the claim really is that shared
#     computation must be CHANGED, not merely addressed.
#
# The design keeps everything constant except the entry point. All model weights are frozen. The
# only trainable tensor is one D-vector per concept -- the SAME parameter count at every depth --
# added to the residual stream at that depth wherever the concept's name sits. The objective is
# SA's own InfoNCE, read at the SAME layer it is injected at, so the address probe is driven to a
# perfect score at EVERY depth by construction. That is the point: the probe is held at ceiling
# everywhere, and only capability is allowed to vary. Anything that changes across the sweep
# cannot be explained by how well the name was aligned.
#
# Finding the name's positions. BAGEL packs text embeddings, ViT patches and VAE latents into one
# flat sequence, so by the time the stream reaches layer L nothing upstream knows which row was a
# token id. Rather than thread ids through the whole pipeline (and every eval script), the
# positions are recovered at layer 0, where the stream is still literally rows of the input
# embedding matrix, by matching each name's exact sub-word embedding sequence. Positions do not
# move within a forward pass, so the layer-L hook reuses that mask. The whole intervention is
# therefore self-contained: install the object, and train and eval behave identically.
import json
import os

import torch

# the two sequence kwargs the decoder layers are called with (train / cached-inference paths)
SEQ_KEYS = ("packed_sequence", "packed_query_sequence")

EMBED_LAYER = -2      # inject into the input embeddings (the textual-inversion endpoint)
FINAL_NORM = -1       # inject after the final norm (the readout endpoint)


def _seq_of(kwargs, args):
    for k in SEQ_KEYS:
        if k in kwargs:
            return k, kwargs[k]
    return None, (args[0] if args else None)


class HiddenTokenInjector:
    """Deliberately NOT an nn.Module: it holds a reference to the model it hooks, and registering
    that as a submodule (which nn.Module.__setattr__ would do) makes `model.to(...)` recurse."""

    def __init__(self, model, tokenizer, names, layer, device, n_probe_dims=32, seed=0):
        self.model = model
        self.layer = layer
        self.names = list(names)
        hidden = model.language_model.config.hidden_size
        # fp32 master copy; cast at apply time so the frozen bf16 model is untouched
        self.delta = torch.zeros(len(names), hidden, device=device, dtype=torch.float32,
                                 requires_grad=True)

        emb = model.language_model.get_input_embeddings().weight
        # a name tokenises differently with and without a leading space ("a photo of a X" vs "X"),
        # and both appear among the anchor templates, so register every variant
        pats = {}
        for k, name in enumerate(self.names):
            for variant in (" " + name, name):
                ids = tuple(tokenizer.encode(variant))
                if ids and ids not in pats:
                    pats[ids] = k
        self.patterns = [(k, list(ids)) for ids, k in pats.items()]
        assert self.patterns, "no name token patterns"

        g = torch.Generator(device="cpu").manual_seed(seed)
        self.probe = torch.randperm(hidden, generator=g)[:n_probe_dims].to(device)
        # [n_pat, n_probe] first-token fingerprints, and the full rows for verification
        self.first_fp = torch.stack([emb[ids[0]][self.probe] for _, ids in self.patterns]).detach()
        self.rows = [emb[torch.tensor(ids, device=device)].detach().clone()
                     for _, ids in self.patterns]

        self._pos = None          # LongTensor of sequence positions to edit
        self._who = None          # LongTensor of matching concept indices
        self._handles = []
        layers = model.language_model.model.layers
        self._handles.append(layers[0].register_forward_pre_hook(self._locate, with_kwargs=True))
        if layer == EMBED_LAYER:
            pass                                  # _locate also applies, see below
        elif layer == FINAL_NORM:
            self._handles.append(
                model.language_model.model.register_forward_hook(self._apply_out))
        else:
            self._handles.append(layers[layer].register_forward_hook(self._apply_out))

    # -- hooks ----------------------------------------------------------------------------------
    def _locate(self, module, args, kwargs):
        key, seq = _seq_of(kwargs, args)
        if seq is None or seq.dim() != 2:
            return None
        self._pos = self._who = None
        with torch.no_grad():
            hit = (seq[:, self.probe].unsqueeze(1) == self.first_fp.unsqueeze(0)
                   .to(seq.dtype)).all(-1)                       # [T, n_pat]
            starts = hit.nonzero(as_tuple=False)
        if starts.numel() == 0:
            return None
        pos, who = [], []
        T = seq.shape[0]
        with torch.no_grad():
            for t, p in starts.tolist():
                k, ids = self.patterns[p]
                m = len(ids)
                if t + m > T:
                    continue
                if not torch.equal(seq[t:t + m], self.rows[p].to(seq.dtype)):
                    continue
                pos.extend(range(t, t + m))
                who.extend([k] * m)
        if not pos:
            return None
        dev = seq.device
        self._pos = torch.tensor(pos, dtype=torch.long, device=dev)
        self._who = torch.tensor(who, dtype=torch.long, device=dev)
        if self.layer == EMBED_LAYER:
            new = self._add(seq)
            if key is not None:
                kwargs[key] = new
                return args, kwargs
            return (new,) + tuple(args[1:]), kwargs
        return None

    def _add(self, t):
        return t.index_add(0, self._pos, self.delta[self._who].to(t.dtype))

    def _apply_out(self, module, args, output):
        if self._pos is None:
            return None
        if torch.is_tensor(output):
            return self._add(output)
        # a decoder layer's cached-inference path returns (stream, past_key_values)
        if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
            return (self._add(output[0]),) + tuple(output[1:])
        # the model-level inference path returns a dataclass carrying the stream
        for k in SEQ_KEYS + ("last_hidden_state",):
            if hasattr(output, k) and torch.is_tensor(getattr(output, k)):
                setattr(output, k, self._add(getattr(output, k)))
                return output
        return None

    def parameters(self):
        return [self.delta]

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def save_hidden(injector, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    torch.save({"delta": injector.delta.detach().cpu(), "names": injector.names,
                "layer": injector.layer}, os.path.join(out_dir, "hidden_state.pt"))


def load_hidden(model, tokenizer, lora_dir, device):
    """Rebuild the injector at eval time from a saved delta. Returns the live object; the caller
    must keep a reference or the hooks are the only thing holding it."""
    st = torch.load(os.path.join(lora_dir, "hidden_state.pt"), map_location="cpu")
    inj = HiddenTokenInjector(model, tokenizer, st["names"], st["layer"], device)
    with torch.no_grad():
        inj.delta.copy_(st["delta"].to(inj.delta.dtype))
    for p in inj.parameters():
        p.requires_grad = False
    return inj


def attach_hidden(model, tokenizer, names, layer, device, seed=0):
    inj = HiddenTokenInjector(model, tokenizer, names, layer, device, seed=seed)
    for p in model.parameters():
        p.requires_grad = False
    n_total = sum(p.numel() for p in model.parameters())
    return inj, inj.delta.numel(), n_total


def describe(layer):
    if layer == EMBED_LAYER:
        return "input embeddings"
    if layer == FINAL_NORM:
        return "after final norm"
    return f"output of decoder layer {layer}"


def dump_meta(injector, path):
    with open(path, "w") as f:
        json.dump({"names": injector.names, "layer": injector.layer,
                   "where": describe(injector.layer),
                   "n_params": int(injector.delta.numel())}, f, indent=2)
