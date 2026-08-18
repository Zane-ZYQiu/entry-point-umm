# Where a New Concept Must Enter

Code for *Where a New Concept Must Enter: Entry Point Gates Cross-Task Usability in Unified
Multimodal Models*. Paper: `preprint.pdf` (arXiv link to follow).

Joint-training ablations cannot say whether a unified model *can* move knowledge between
understanding and generation. The two tasks see overlapping data, so a gain is never attributable
to a channel rather than to supervision. This repository separates them by construction: a novel
entity, a rendered Objaverse asset paired with a screened pseudo-word, is bound through one task
direction, and the untrained direction is then measured.

![](figs/qualitative.png)

Where the binding enters the shared stack decides whether the other task can use it. The
closed-form activation edit (`src/train/hidden_ti.py`) makes a concept drawable at layer 7 of 28
with every weight frozen, and is indistinguishable from the base model from layer 14 on. The
weight-carried version of the same objective (`src/train/anchor.py`) peaks at layers 10--14. Across
four models the window appears only where the understanding pathway is a semantic vision encoder.

## Layout

```
src/render/       render the novel concepts (Blender, disjoint train/held-out viewpoints)
src/names/        generate pseudo-words and screen them against the frozen base model
src/data_build/   build the single-direction training sets from renders + captions
src/train/        LoRA injection, the alignment (anchor) objective, the closed-form activation edit
src/eval/         probes, metrics, and one aggregation script per paper table
src/experiments/  the experiment matrix that generates and schedules every run
src/analysis/     parameter-sharing traces across host architectures
hosts/            the same activation edit ported to other unified models
results/          every per-condition evaluation and every summary the paper's tables read
```

`src/` targets BAGEL-7B-MoT, which all the controlled experiments run on. Each directory under
`hosts/` is dropped into that model's upstream checkout as `inject/`, because the patch imports the
host's loader and generator. The paper's four-architecture study is BAGEL, Janus-Pro-1B,
Lumina-DiMOO-8B and Omni-Diffusion-7B; `hosts/show-o2/` was swept during development and is not
reported.

## Setup

```bash
bash setup_env.sh                 # conda env with the pinned versions; installs flash-attn
export UMM_MODELS=/path/to/checkpoints    # holds BAGEL-7B-MoT/, dinov2-base/, clip-vit-large-patch14/, ...
export UMM_REPO="$PWD"
export HOSTS_ROOT=/path/to/upstream-repos # holds Janus/, Show-o/, Lumina-DiMOO/, Omni-Diffusion/
export BLENDER_BIN=/path/to/blender       # rendering only
```

No path is hard-coded; each variable above has a relative default.

Checkpoints are the public releases `ByteDance-Seed/BAGEL-7B-MoT`, `facebook/dinov2-base` and
`openai/clip-vit-large-patch14`, plus the host models. The 3D assets are Objaverse LVIS;
`src/render/fetch_objaverse.py` reacquires them by UID.

## Running an experiment

Each stage is one idempotent command and can be re-run to completion after an interruption:

```bash
python -m src.experiments.run_matrix --stage main       --gpus 0,1,2,3,4,5,6,7
python -m src.experiments.run_matrix --stage controls   --gpus 0,1,2,3,4,5,6,7
python -m src.experiments.run_matrix --stage placement  --gpus 0,1,2,3,4,5,6,7
python -m src.experiments.run_matrix --stage datasize   --gpus 0,1,2,3,4,5,6,7
```

A BAGEL training run needs about 65 GB, so eight jobs saturate an 8x80 GB node. Do not run two
stages concurrently on overlapping GPUs. The entry-point sweeps use their own drivers
(`src/experiments/run_entry_*.sh`) and train nothing: each reads two states off the frozen model,
rotates one onto the other in closed form, and hooks the result onto the residual stream.

## The method

![](figs/method.png)

The alignment objective applied at the mid-stack peak, with no generative gradient, acquires 56
concepts at 0.898 name matching and 0.808 identity for a 0.1% relative loss of general
text-to-image ability, against 41% for the generative route. It is implemented in
`src/train/anchor.py` and scored by `src/eval/aggregate_method.py` and `aggregate_recipe.py`.

## Checking the numbers without a GPU

`results/` ships the full evaluation tree, so every table recomputes from the released data:

```bash
python -m src.eval.aggregate_scale          # the 56-concept conditions and contrasts
python -m src.eval.aggregate_entry7g        # the activation arm of the depth sweep
python -m src.eval.aggregate_anchor_only_7g # the weight arm
python -m src.eval.aggregate_entry_arch     # the depth sweep on the other hosts
python -m src.eval.discovery_confirmation   # g0 versus the six confirmation groups
```

[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) maps each paper table to the script that
writes it; [`results/README.md`](results/README.md) describes the file layout.

## What is not here

- **Rendered images and Objaverse GLBs**, 1.6 GB and 354 MB. `src/render/` regenerates them
  deterministically from the asset list and seed.
- **LoRA checkpoints.** Each result records which adapter produced it; the adapters are not
  released.
- **Figure images.** `src/eval/paper_figures.py` and `fig_qualitative.py` rebuild them from
  `results/`.

## Citation

```bibtex
@article{qiu2026entrypoint,
  title   = {Where a New Concept Must Enter: Entry Point Gates Cross-Task Usability
             in Unified Multimodal Models},
  author  = {Qiu, Zongyang and Wu, Yihan and Fan, Kaixuan and Li, Bo and Xiong, Hui},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Apache-2.0 (`LICENSE`). The upstream repositories that `hosts/` extends carry their own licenses.
