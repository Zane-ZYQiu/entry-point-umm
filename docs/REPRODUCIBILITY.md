# From the paper to the code

Every number in the paper is produced by a script here, reading the `results/` tree, which is
released with the code. Each aggregation script defaults to the directory its stage writes, so the
commands below take no arguments: on a fresh checkout they recompute the paper's tables from the
released evaluations, and after re-running a stage they recompute them from the new ones.

## Pipeline

1. **Concepts.** `src/render/fetch_objaverse.py` downloads the LVIS assets by UID;
   `src/render/select_assets.py` and `blender_probe.py` pick one asset per category;
   `src/render/render_pipeline.py` renders 60 training and 20 held-out views per concept with
   disjoint azimuth sectors and disjoint background palettes, one Blender process per GPU.
2. **Pseudo-words.** `src/names/generate_names.py` proposes pronounceable non-words that tokenize
   into one to three sub-words. `src/names/validate_zeroshot.py` screens them against the frozen
   model. The screen gates on the *visual* signal (low intra-set DINOv2 similarity of the base
   model's samples): BAGEL confabulates a plausible definition for any nonsense word, so its VQA
   answer is recorded but is not the criterion.
3. **Training data.** `src/data_build/build_datasets.py` writes one direction only, a T2I parquet
   for G-inject or a VLM jsonl for U-inject, from the same renders.
4. **Injection.** `src/train/lora_finetune.py` switches the loss by direction through the model's
   own `visual_gen` / `visual_und` flags, so a G-inject run takes no language-model gradient and a
   U-inject run takes no flow gradient. `src/train/lora_utils.py` resolves LoRA placement onto
   BAGEL's two Mixture-of-Transformers experts (`*_moe_gen` is the private generation expert; the
   bare module names are the shared text/understanding expert).
5. **Evaluation.** `src/eval/run_eval.py` scores a checkpoint on both branches regardless of which
   one was trained. `src/eval/metrics.py` holds TransferRate and the concept-level bootstrap.

## Section and table map

Labels in the first column are the LaTeX labels in the paper source, which do not shift when
floats are renumbered.

| Paper | Produced by | Reads |
|---|---|---|
| §4.1 Rate and kind of transfer (`tab:main`, `tab:matching`) | `src/eval/aggregate_scale.py`, `src/eval/aggregate.py` | `results/scale`, `results/main` |
| Name production probe | `src/eval/eval_ctxfree_naming.py`, `src/eval/eval_open_naming_probe.py` | — |
| §4.2 Carrier substrate (`tab:axis`) | `src/eval/aggregate.py` (placement stage), `src/eval/aggregate_capacity.py` | `results/main`, `results/capacity` |
| §5.1 Alignment predicts export (`fig:sar`, `tab:sar`) | `src/eval/probe_address.py` → `src/eval/aggregate_probe.py` → `src/eval/sar_stats.py` | `results/probe` |
| §5.2 Depth window, activation arm (`fig:entry`, `tab:entry7g`) | `src/train/hidden_ti.py` → `src/eval/aggregate_entry7g.py` | `results/entry7g` |
| §5.2 Depth window, weight arm (`tab:entry7g`, `tab:entry`) | `src/train/anchor.py` → `src/eval/aggregate_anchor_only_7g.py` | `results/anchor`, `results/scale` |
| §6.1 The edit on other architectures (`tab:arch6`, `fig:janus`, `tab:janus`, `tab:archnull`) | `hosts/*/entry_patch.py` → `src/eval/aggregate_entry_arch.py`, `src/eval/aggregate_janus_entry.py` | `results/entry_arch`, `results/janus_entry` |
| §6.2 Weight sharing vs. format (`tab:sharing`, `tab:hostdetail`) | `src/analysis/trace_bagel.py`, `hosts/*/trace_*.py` → `src/eval/aggregate_rq5.py` | `results/sharing`, `results/rq5` |
| §7 The method (`fig:method`, `tab:geneval`) | `src/train/anchor.py` → `src/eval/aggregate_method.py`, `src/eval/aggregate_recipe.py` | `results/method`, `results/recipe` |
| §7 Generation preservation (GenEval) | `src/eval/eval_geneval.py` → `src/eval/merge_geneval.py`, `src/eval/eval_gen_preservation.py` | `results/method` |
| App. A Discovery vs. confirmation (`tab:confirm`) | `src/eval/discovery_confirmation.py` | `results/scale` |
| App. D Capacity allocation (`tab:capacity`, `fig:capacity`) | `src/eval/aggregate_capacity.py` | `results/capacity` |
| App. E Block deletion (`tab:downstream`) | `src/eval/block_ablate.py` → `src/eval/aggregate_downstream.py` | `results/downstream` |
| App. F Parameter-sharing estimators | `src/analysis/param_trace.py`, `src/analysis/run_traces.sh` | `results/sharing` |
| App. H Instance vs. category (`tab:finegrained`, `fig:finegrained`) | `src/eval/aggregate_finegrained.py` | `results/finegrained` |
| App. J Additional controls (`tab:decouple`, `tab:carrierpm`, `tab:prod56`, `tab:geneval3`, `tab:genevalruns`, `tab:probe`, `tab:vqpatch`, `tab:attr`) | `src/eval/aggregate_appendix_j.py` (see below) | `results/rebuttal`, `results/scale`, `results/recipe` |
| Run-to-run variance | `src/eval/aggregate_variance.py` | `results/variance` |
| Figures | `src/eval/paper_figures.py`, `src/eval/fig_entry.py`, `src/eval/fig_qualitative.py`, `src/eval/make_figures.py` | the summaries above |

## Appendix J

`python -m src.eval.aggregate_appendix_j` recomputes every table of the appendix from the released
evaluations, on a CPU. Bootstrap interval endpoints can differ from the printed ones by about 0.01.
Each experiment is a stage of the same matrix, run as `python -m src.experiments.run_matrix --stage
<stage> --groups <g0,g1,...>`:

| Table | Stage or driver | Groups |
|---|---|---|
| `tab:decouple`, readout depth versus trainable blocks (`--lora_layers`) | `decouple` | g0--g6 |
| `tab:carrierpm`, MLP and attention at matched parameter counts | `carrier_pm` | g0--g6 |
| `tab:prod56`, candidate ranking over all 56 names | `prod56` | g0--g6 |
| `tab:geneval3`, `fig:pareto`, checkpoint curves (`--save_at`) | `curve` | g0--g2 |
| `tab:geneval3`, prior-preservation rows (`src/data_build/gen_prior.py`) | `prior` | g0--g2 |
| `tab:probe`, `tab:vqpatch`, visual addresses | `src/experiments/run_address_format.sh` | -- |
| `tab:attr`, attribute concepts | `src/experiments/render_attr.sh`, then `attr` | -- |

**Two sets of GenEval runs.** The standard, joint and anchoring recipes were trained twice with the
same configuration, and the two sets should not be mixed when averaging over groups:

- *Set A*, one run per recipe, group and step count: `results/recipe/geneval_*.json` for g0
  (`tab:geneval`) and `results/rebuttal/geneval_fg_*.json` for g1 and g2 (stage `forget`).
- *Set B*, the checkpoint-curve runs, all three groups: `results/rebuttal/geneval_cv_*.json`
  (`tab:geneval3`, `fig:pareto`, and the 34% loss quoted in the text).

`tab:genevalruns` lists both.

## The two entry-point arms

Both optimize the same objective, aligning a new name's pooled state at one site with the frozen
model's own encoding of that concept's images. They differ only in what may change:

- `src/train/hidden_ti.py` changes nothing. The alignment term is maximized in closed form over
  activations at the chosen site and hooked onto the residual stream at the name's token positions.
  No gradient step is taken anywhere, which is what separates depth from optimization.
- `src/train/anchor.py` carries the same objective in LoRA weights.

`src/experiments/run_entry_alpha.sh` sweeps the edit magnitude, and
`src/experiments/run_entry_arch34.sh` / `run_entry_arch56.sh` run the depth sweep on the other
hosts. Every host gets the same four arms as BAGEL, including a real-word positive control that
rotates the pseudo-name onto an ordinary word through the identical code path: a flat depth curve
means nothing unless the instrument is shown to be alive on that host.

## Statistics

Contrasts are computed within a group of eight concepts and bootstrapped over the seven groups;
`k/7` counts groups whose difference has the sign of the mean. Group spread on the identity metric
is ±0.10–0.17, so identity differences below about 0.15 are not interpreted.
`src/eval/aggregate_variance.py` measures the run-to-run component that a concept-level bootstrap
does not see. `src/eval/discovery_confirmation.py` separates group g0, where every contrast was
found, from the six groups rendered and evaluated afterwards with the contrast list already fixed.
