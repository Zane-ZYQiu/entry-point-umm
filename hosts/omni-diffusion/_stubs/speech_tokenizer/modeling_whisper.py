class WhisperVQEncoder:
    """Never constructed on the image path. Raises loudly if that assumption is ever wrong."""

    def __init__(self, *a, **k):
        raise RuntimeError(
            "WhisperVQEncoder is a stub: this experiment runs no speech path. "
            "If you reached this, the audio tokenizer is being built and the stub must be replaced "
            "with the real third_party/GLM-4-Voice checkout.")

    @classmethod
    def from_pretrained(cls, *a, **k):
        return cls()
