# Concept-injection package for Show-o2-1.5B.
# Mirrors Harmon/inject/{loader,data,train,eval}.py but for the Show-o2 (single Qwen2.5
# transformer + Wan2.1 VAE + SigLIP semantic layers + flow-matching diffusion head) stack.
# Everything is designed to run with cwd = the show-o2 repo root so that the repo's
# `models.` / `datasets.` / `transport.` packages import cleanly.
