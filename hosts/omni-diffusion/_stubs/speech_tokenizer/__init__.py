# Stub for GLM-4-Voice's `speech_tokenizer`, which lives in an unpopulated git submodule
# (third_party/GLM-4-Voice) and is imported at module scope by omni_diffusion/tokenizer_magvitv2.py.
#
# The only symbol anything in this repo takes from it is `modeling_whisper.WhisperVQEncoder`, and it
# is used exclusively on the SPEECH path. Our experiment runs text-to-image and image understanding
# with audio_tokenizer_type=None, so the class is never instantiated. Stubbing it keeps the image
# tokenizer importable without pulling in a speech stack we would never call; the stub raises if it
# is ever actually constructed, so a silent wrong-path execution is impossible.
