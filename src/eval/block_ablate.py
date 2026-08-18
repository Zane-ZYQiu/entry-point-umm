# Turn chosen decoder blocks into identity, at inference time only.
#
# Why this exists. The paper's thesis names "the shared computation that runs after the entry
# point" as the variable that decides whether an injected representation is usable. Every
# measurement supporting it so far moves the ENTRY POINT and reads depth off the layer index --
# so the operationalisation is layer count, and a reviewer is entitled to say that depth and
# computation are confounded (deeper sites also carry different residual content, sit after more
# attention over the image, and so on).
#
# This module manipulates the other side of the equation. The entry point is held FIXED and the
# downstream computation is removed, by making k consecutive blocks pass their residual stream
# through unchanged. Two windows of the same size k are compared:
#
#   * post-window: the k blocks immediately AFTER the injection site -- computation the thesis
#     says the injected state depends on;
#   * pre-window : the k blocks immediately BEFORE it -- the same amount of removed computation,
#     the same damage to the model, but computation the injected state never passes through.
#
# The pre-window is the control the layer sweep could not provide: if identity collapses for the
# post-window and survives the pre-window at matched general damage, the variable really is
# computation-after-the-site and not depth. General damage is measured on the same generations
# (CLIP text-image agreement on ordinary prompts), so the two arms can be compared at a matched
# level of "how broken is the model".
import torch

SEQ_KEYS = ("packed_sequence", "packed_query_sequence")


def _seq_of(kwargs, args):
    for k in SEQ_KEYS:
        if k in kwargs:
            return kwargs[k]
    return args[0] if args else None


class BlockAblator:
    """Make `layers[i]` a no-op for every i in `idxs` (residual stream passes through).

    Not an nn.Module, for the same reason HiddenTokenInjector is not: it holds the model.
    """

    def __init__(self, model, idxs):
        self.model = model
        self.idxs = sorted(set(int(i) for i in idxs))
        self._stash = {}
        self._handles = []
        layers = model.language_model.model.layers
        for i in self.idxs:
            self._handles.append(
                layers[i].register_forward_pre_hook(self._grab(i), with_kwargs=True))
            self._handles.append(layers[i].register_forward_hook(self._passthrough(i)))

    def _grab(self, i):
        def hook(module, args, kwargs):
            self._stash[i] = _seq_of(kwargs, args)
            return None
        return hook

    def _passthrough(self, i):
        def hook(module, args, output):
            held = self._stash.get(i)
            if held is None or not torch.is_tensor(held):
                return None
            if torch.is_tensor(output):
                return held
            if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
                # keep whatever cache the layer produced; only the stream is reverted
                return (held,) + tuple(output[1:])
            for k in SEQ_KEYS + ("last_hidden_state",):
                if hasattr(output, k) and torch.is_tensor(getattr(output, k)):
                    setattr(output, k, held)
                    return output
            return None
        return hook

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        self._stash = {}


def window(site, k, where, n_layers):
    """The k blocks strictly before / strictly after `site`, clipped to the stack.

    `site` is the index of the layer whose OUTPUT carries the edit, so block site+1 is the first
    that consumes it. Neither window contains `site` itself: the injector's forward hook is
    registered on that layer before the ablator's, so a pass-through there would silently discard
    the delta instead of removing computation.
    """
    if k <= 0:
        return []
    if where == "post":
        return [i for i in range(site + 1, site + 1 + k) if i < n_layers]
    if where == "pre":
        return [i for i in range(site - k, site) if i >= 0]
    raise ValueError(where)
