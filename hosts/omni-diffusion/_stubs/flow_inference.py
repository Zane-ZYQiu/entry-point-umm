# Stub for GLM-4-Voice's `flow_inference`, imported at module scope by the image tokenizer module
# but used only to build the speech decoder. See _stubs/speech_tokenizer for the rationale.
class AudioDecoder:
    """Never constructed on the image path. Raises loudly if that assumption is ever wrong."""

    def __init__(self, *a, **k):
        raise RuntimeError(
            "AudioDecoder is a stub: this experiment runs no speech path. If you reached this, "
            "replace the stub with the real third_party/GLM-4-Voice checkout.")
