# Stub for DeepSpeed.
#
# modeling_dream.py imports deepspeed at module scope but uses it in exactly one place:
# `deepspeed.checkpointing.checkpoint(...)` on the gradient-checkpointing branch of the training
# forward. We run inference under torch.no_grad with gradient checkpointing off, so it is never
# reached. A real file (not a sys.modules entry) is required because transformers' dynamic-module
# loader validates imports with importlib.util.find_spec before executing the modeling file.
#
# The checkpoint function raises rather than silently falling through: if a future change routes
# inference down the training branch we want a loud failure, not a quietly different computation.


class _Checkpointing:
    @staticmethod
    def checkpoint(fn, *args, **kwargs):
        raise RuntimeError(
            "deepspeed.checkpointing.checkpoint was called, but this is a stub installed for "
            "inference-only use. Install real DeepSpeed if you need the training path.")


checkpointing = _Checkpointing()
__version__ = "0.0.0-stub"
