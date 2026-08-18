# Concept-injection package for Janus-Pro-1B.
# Mirrors Harmon/inject/{loader,data,train,eval}.py and Show-o/show-o2/inject/*, but for the
# Janus-Pro (DEcoupled-encoder autoregressive) stack:
#   understanding path : SigLIP `vision_model` + `aligner`         (frozen)
#   generation path    : LlamaGen VQ `gen_vision_model` + `gen_aligner`/`gen_embed`/`gen_head` (frozen)
#   SHARED transformer : `language_model` (stock transformers.LlamaForCausalLM, 24 layers)
# The transfer test LoRA-tunes ONLY the shared LLM (placement="llm"), so a concept taught by
# one direction is forced through the single set of weights the other direction also uses.
#
# Everything is designed to run with cwd = the Janus repo root so that the repo's `janus`
# package (janus.models.*, janus.utils.*) imports cleanly.
