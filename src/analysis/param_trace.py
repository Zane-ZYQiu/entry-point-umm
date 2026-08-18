# Empirical parameter-sharing measurement for unified multimodal models.
#
# The RQ5 spectrum needs "sharing degree" as a NUMBER, not a three-way qualitative label.
# We define it functionally — over the parameters each task direction actually exercises:
#
#     Share = |params(P_und) INTERSECT params(P_gen)| / |params(P_und) UNION params(P_gen)|
#
# (a parameter-count-weighted Jaccard index of the two directions' parameter sets), where
# P_dir is the set of parameters the forward pass of direction `dir` depends on.
#
# Why functional and not architectural: BAGEL-MoT looks "fully decoupled" if you only read the
# config (separate q/k/v/o + MLP experts per direction), but a text->image training step still
# pushes the CAPTION through the *text/understanding* expert. That expert is therefore touched by
# BOTH directions, and it is exactly the pathway our RQ4 placement ablation identified as the
# carrier of transfer. A design-level label would score BAGEL 0.0 and hide the mechanism; the
# functional measure recovers it. Same reasoning makes the measure comparable across the four
# very differently-implemented stacks.
#
# Two independent estimators are provided and cross-checked:
#   grad_trace  (exact)  : requires_grad on every float param, one real training-step backward,
#                          then P_dir = {params with a non-None .grad}. This captures *any* use,
#                          including functionally-applied weights, and correctly EXCLUDES modules
#                          run under no_grad (the frozen pixel codec: VAE / VQ tokenizer).
#   hook_trace  (cheap)  : forward hooks on every parameter-owning module; P_dir = direct params
#                          of every module whose forward fired. No backward, so it fits any model,
#                          but it over-counts a module's unused direct params and misses weights
#                          applied functionally.
# grad_trace is the reported number; hook_trace guards against a silent autograd surprise.
import json
import os
import re

import torch


# ---------------------------------------------------------------- gradient trace (exact)

def enable_all_grads(model):
    """requires_grad=True on every floating-point parameter; returns the count."""
    n = 0
    for p in model.parameters():
        if p.is_floating_point():
            p.requires_grad_(True)
            n += 1
    return n


def grad_trace(model, loss_fn, zero_first=True):
    """Run one backward of `loss_fn()` and return {param_name: numel} for params that got a grad.

    `loss_fn` must build its own batch and return a scalar with a grad_fn. Any parameter reached
    by autograd gets a .grad allocated even when the gradient value is zero, so this measures
    *graph participation* (the property we want) rather than gradient magnitude.
    """
    if zero_first:
        for p in model.parameters():
            p.grad = None
    loss = loss_fn()
    assert loss.grad_fn is not None, "loss has no grad_fn — nothing to trace"
    loss.backward()
    touched = {n: p.numel() for n, p in model.named_parameters() if p.grad is not None}
    for p in model.parameters():
        p.grad = None
    return touched


# ---------------------------------------------------------------- forward-hook trace (cheap)

class HookTracer:
    """Context manager recording which parameter-owning modules run during a forward pass.

    A module counts as participating only if it received a NON-EMPTY tensor input. This guard is
    essential for mixture-of-transformers layers (BAGEL): the MoT decoder layer dispatches to the
    understanding expert and the generation expert on every call, indexing with the per-expert
    token-index tensors, so on a homogeneous batch the unused expert is still *invoked* — just
    with a zero-length slice. Recording that as participation would score BAGEL's sharing at ~1.0
    and erase the very architectural difference the spectrum is measuring. (Note this is also why
    a gradient trace is unreliable here: an empty matmul still allocates a zero .grad on the
    weight, so autograd cannot distinguish an unused expert either.)
    """

    def __init__(self, model, require_nonempty=True):
        self.model = model
        self.require_nonempty = require_nonempty
        self.fired = set()
        self.skipped_empty = set()
        self._handles = []
        # Canonical name per parameter TENSOR, so this estimator shares a namespace with the
        # gradient trace. Needed for TIED weights: Qwen2.5-1.5B ties lm_head to embed_tokens, and
        # model.named_parameters() de-duplicates shared tensors, reporting only
        # `llm.model.embed_tokens.weight`. Attributing the same tensor as `llm.lm_head.weight`
        # here would make the two traces disjoint on that tensor and silently drop it from the
        # intersection. Keying on id() keeps a tied head correctly counted as ONE shared tensor.
        self._canon = {id(p): n for n, p in model.named_parameters()}

    def __enter__(self):
        for name, mod in self.model.named_modules():
            if next(mod.named_parameters(recurse=False), None) is None:
                continue  # no direct params -> nothing to attribute
            self._handles.append(mod.register_forward_hook(self._make(name)))
        return self

    @staticmethod
    def _nonempty(inp):
        tensors = [t for t in inp if torch.is_tensor(t)]
        if not tensors:
            return True  # nothing to judge by (e.g. kwargs-only call) -> count it
        return any(t.numel() > 0 for t in tensors)

    def _make(self, name):
        def hook(_mod, inp, _out):
            if self.require_nonempty and not self._nonempty(inp):
                self.skipped_empty.add(name)
                return
            self.fired.add(name)
        return hook

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False

    def params(self):
        mods = dict(self.model.named_modules())
        out = {}
        for mname in self.fired:
            for pn, p in mods[mname].named_parameters(recurse=False):
                local = f"{mname}.{pn}" if mname else pn
                out[self._canon.get(id(p), local)] = p.numel()
        return out


def trace_both(model, make_loss, directions=("und", "gen"), amp_dtype=None,
               device_type="cuda", verbose=True):
    """Run the hook pass and the gradient pass for each direction.

    `make_loss(direction)` must return a zero-argument callable that builds its own batch and
    returns the scalar loss for that direction. Returns (hooks, grads, both) as dicts keyed by
    direction, each mapping {param_name: numel}. All parameters are left with requires_grad=False.
    """
    import contextlib

    def ctx():
        return (torch.amp.autocast(device_type, dtype=amp_dtype) if amp_dtype
                else contextlib.nullcontext())

    hooks, grads, skipped = {}, {}, {}
    # pass 1 — forward participation (no_grad keeps this cheap)
    for d in directions:
        lf = make_loss(d)
        with torch.no_grad(), ctx():
            with HookTracer(model) as tr:
                lf()
        hooks[d] = tr.params()
        skipped[d] = sorted(tr.skipped_empty)
        if verbose:
            print(f"[trace] {d} hook : {len(tr.fired)} modules fired, "
                  f"{len(tr.skipped_empty)} invoked-but-empty, "
                  f"{sum(hooks[d].values())/1e9:.3f}B params", flush=True)

    # pass 2 — gradient connectivity
    enable_all_grads(model)
    for d in directions:
        lf = make_loss(d)

        def closure(lf=lf):
            with ctx():
                return lf()
        grads[d] = grad_trace(model, closure)
        if verbose:
            print(f"[trace] {d} grad : {len(grads[d])} tensors, "
                  f"{sum(grads[d].values())/1e9:.3f}B params", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)

    both = {d: combine(hooks[d], grads[d]) for d in directions}
    if verbose:
        for d in directions:
            print(f"[trace] {d} both : {sum(both[d].values())/1e9:.3f}B params", flush=True)
    return hooks, grads, both, skipped


# ---------------------------------------------------------------- sharing degree

def jaccard(p_und, p_gen):
    """Parameter-count-weighted Jaccard index of two {name: numel} dicts."""
    inter = sum(v for k, v in p_und.items() if k in p_gen)
    union = sum(p_und.values()) + sum(v for k, v in p_gen.items() if k not in p_und)
    return {
        "share": (inter / union) if union else float("nan"),
        "n_shared": inter,
        "n_union": union,
        "n_und_only": sum(v for k, v in p_und.items() if k not in p_gen),
        "n_gen_only": sum(v for k, v in p_gen.items() if k not in p_und),
        "n_und_total": sum(p_und.values()),
        "n_gen_total": sum(p_gen.values()),
    }


def restrict(params, include=None, exclude=None):
    """Keep params matching any `include` regex (all, if None) and no `exclude` regex."""
    inc = [re.compile(p) for p in (include or [])]
    exc = [re.compile(p) for p in (exclude or [])]
    out = {}
    for k, v in params.items():
        if inc and not any(r.search(k) for r in inc):
            continue
        if exc and any(r.search(k) for r in exc):
            continue
        out[k] = v
    return out


def combine(hook_params, grad_params):
    """Intersect the two estimators: a parameter counts as used by a direction only if its module
    ran on a NON-EMPTY input *and* the direction's loss is gradient-connected to it.

    Each estimator alone has exactly one failure mode, and they are complementary:

      * hook alone over-counts modules that are COMPUTED BUT UNUSED. Show-o2's forward evaluates
        its flow-matching diffusion head on understanding batches too and simply ignores the
        result, which makes 860M of generation-only parameters look shared (measured share 1.00).
        A gradient trace excludes them, because backward from the NTP loss never reaches them.

      * grad alone over-counts EMPTY-SLICE experts. BAGEL's MoT layer dispatches to both experts
        on every call; on a homogeneous batch the unused expert runs on a zero-length slice, and
        an empty matmul still allocates a (zero) .grad on its weight, so autograd cannot tell it
        was unused. The hook guard excludes it, because the input had zero elements.

    Taking the intersection removes both artifacts, so this is the reported estimator.
    """
    return {k: v for k, v in hook_params.items() if k in grad_params}


# Estimators, and how to read them:
#   both  PRIMARY  — hook AND grad, per `combine` above.
#   hook  diagnostic — forward participation only; over-counts computed-but-unused modules.
#   grad  diagnostic — gradient connectivity only; over-counts empty-slice experts, and is also
#         sensitive to where a given repo happens to put torch.no_grad() around a frozen encoder
#         (an implementation choice, not an architectural fact). For this reason the headline
#         SCOPE is `backbone` — inside the shared sequence model nothing is no_grad-wrapped, so
#         the measurement there reflects architecture rather than engineering incidentals.
def summarize(arch, traces, variants, notes=None):
    """Build the sharing report.

    traces   : {estimator_name: (p_und, p_gen)}  e.g. {"hook": (...), "grad": (...)}
    variants : {variant_name: {"include": [...], "exclude": [...]}} scopes to score, e.g.
               all / nocodec (drop the frozen VAE-VQ pixel codec) / backbone (sequence model only)
    """
    out = {"arch": arch, "notes": notes or "", "variants": {}, "variant_defs": variants,
           "primary_estimator": "both", "primary_scope": "backbone"}
    for vname, vdef in variants.items():
        out["variants"][vname] = {}
        for est, (p_und, p_gen) in traces.items():
            out["variants"][vname][est] = jaccard(
                restrict(p_und, vdef.get("include"), vdef.get("exclude")),
                restrict(p_gen, vdef.get("include"), vdef.get("exclude")))

    # top-level module breakdown, so every number stays auditable at a glance
    def top(params):
        agg = {}
        for k, v in params.items():
            agg[k.split(".")[0]] = agg.get(k.split(".")[0], 0) + v
        return dict(sorted(agg.items(), key=lambda kv: -kv[1]))

    for est, (p_und, p_gen) in traces.items():
        out[f"breakdown_{est}"] = {
            "und": top(p_und), "gen": top(p_gen),
            "shared": top({k: v for k, v in p_und.items() if k in p_gen}),
            "und_only": top({k: v for k, v in p_und.items() if k not in p_gen}),
            "gen_only": top({k: v for k, v in p_gen.items() if k not in p_und}),
        }
    return out


def write(report, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[sharing] === {report['arch']} ===", flush=True)
    for vname, ests in report["variants"].items():
        for est, j in ests.items():
            star = "*" if est == report.get("primary_estimator") else " "
            print(f"[sharing] {star}{vname:9s} [{est}] share={j['share']:.4f}  "
                  f"shared={j['n_shared']/1e9:.3f}B union={j['n_union']/1e9:.3f}B "
                  f"(und-only {j['n_und_only']/1e9:.3f}B, gen-only {j['n_gen_only']/1e9:.3f}B)",
                  flush=True)
    print(f"[sharing] wrote {out_path}", flush=True)
