# What is in here

Every table and interval in the paper is computed from this tree, so the aggregation scripts can be
re-run without a GPU:

```bash
python -m src.eval.aggregate_scale          # the 56-concept conditions and contrasts
python -m src.eval.aggregate_entry7g        # the activation arm of the depth sweep
python -m src.eval.aggregate_anchor_only_7g # the weight arm
python -m src.eval.aggregate_entry_arch     # the depth sweep on the other hosts
python -m src.eval.discovery_confirmation   # g0 versus the six confirmation groups
python -m src.eval.aggregate_appendix_j     # every table of Appendix J
```

Two layers of file:

- **Per-condition evaluations**, one per checkpoint and task side, named
  `<stage>_<group>_<condition>_eval_{gen,und}.json`. Each holds per-concept scores: understanding
  gives `existence_bacc`, `naming_4way`, `reverse_4way`, `open_naming`; generation gives 24-way
  DINOv2 top-1 and absolute similarity. These are the only files that needed a GPU to produce.
- **Summaries**, `summary_*.json`, written by the `src/eval/aggregate_*.py` scripts. Each condition
  carries its mean, bootstrap CI, the seven per-group means, and the group spread; a `contrasts`
  section carries each contrast's difference, interval, and k/7 sign count.

`lora_dir` in a per-condition file records which adapter produced it, as a path relative to the
repository root. The adapters themselves are not released.

`rebuttal/` holds the runs added during review, which feed Appendix J: `dc_*` (readout depth versus
trainable blocks), `pm_*` (parameter-matched carriers), `prod56_*` (candidate ranking over 56 names),
`cv_*` and `geneval_cv_*` (checkpoint curves), `pp_*` and `geneval_pp_*` (prior preservation),
`geneval_fg_*` (GenEval on g1 and g2 for the single runs), `addr_probe.json`, `janusvq_*` and
`vqpatch_*` (visual addresses), and `attr16_*` (attribute concepts).

Some measurements here support no claim in the paper. `results/entry_arch/harmon_*`,
`results/rq5/showo2/` and `results/sharing/{harmon,showo2}.json` come from two hosts that were
swept during development and are not in the final four-architecture study; they are kept because
deleting measured data to match a narrative is the wrong direction.

Not included: the rendered concept images (1.6 GB), the Objaverse GLBs (354 MB) and the LoRA
checkpoints. `src/render/` regenerates the renders deterministically from the asset list and
seed; the adapters would have to be retrained.
