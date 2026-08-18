# Where a New Concept Must Enter

Code for *Where a New Concept Must Enter: Entry Point Gates Cross-Task Usability in Unified
Multimodal Models*.

A unified multimodal model is supposed to let understanding and generation help each other, but
joint-training ablations cannot say whether the architecture *can* move knowledge between the two:
the tasks see overlapping data, so a gain is never attributable to a channel rather than to
supervision. This repository implements the alternative. A novel visual entity, a rendered Objaverse
asset paired with a pseudo-word screened for absence from the frozen model's behavior, is bound
through exactly one task direction, and the untrained direction is then measured. Nothing outside
the model connects the two, so whatever appears on the untrained side travelled through the model's
own shared computation.

![What the model draws for "a photo of a {name}"](figs/qualitative.png)

*Figure 1 of the paper.* Rows are four novel concepts; the reference column is a held-out view of
the asset each pseudo-word was bound to. On the left the base model has never seen the pseudo-word,
a placebo supplying another concept's address at identical magnitude draws the wrong object, and the
closed-form edit applied at layer 14 leaves the base model's output untouched. On the right the
binding lands inside the window: the same edit at layer 7 with every weight frozen; training the
understanding direction alone, though no image was ever a training target; the standard generative
route; and the proposed objective, an alignment loss at layer 14 with no generative gradient at all.

The paper's result is that *where* the binding enters the shared stack decides whether it is usable
by the other task. The closed-form activation edit in `src/train/hidden_ti.py` makes a concept
drawable when applied at layer 7 of 28 with every weight frozen, and is indistinguishable from the
base model from layer 14 on; the weight-carried version of the same objective
(`src/train/anchor.py`) peaks at layers 10--14. Across six host architectures the window appears
only where the understanding pathway is a semantic vision encoder.

Paper: `preprint.pdf` (arXiv link to follow).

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

`src/` targets BAGEL-7B-MoT, the model all the controlled experiments run on. `hosts/` holds the
per-architecture ports of the entry-point sweep; each directory is meant to be dropped into that
model's own upstream checkout as `inject/`, because the patch has to import the host's loader and
generator. The paper's four-architecture study is BAGEL, Janus-Pro-1B, Lumina-DiMOO-8B and
Omni-Diffusion-7B; `hosts/show-o2/` is a fifth host swept during development and not reported.

## Setup

```bash
bash setup_env.sh                 # conda env with the pinned versions; installs flash-attn
export UMM_MODELS=/path/to/checkpoints    # holds BAGEL-7B-MoT/, dinov2-base/, clip-vit-large-patch14/, ...
export UMM_REPO="$PWD"
export HOSTS_ROOT=/path/to/upstream-repos # holds Janus/, Show-o/, Lumina-DiMOO/, Omni-Diffusion/
export BLENDER_BIN=/path/to/blender       # rendering only
```

No path is hard-coded. Every script resolves checkpoints through `UMM_MODELS`, this checkout
through `UMM_REPO`, and the upstream host repositories through `HOSTS_ROOT`, each with a relative
default.

Model checkpoints are the public releases: `ByteDance-Seed/BAGEL-7B-MoT`, `facebook/dinov2-base`,
`openai/clip-vit-large-patch14`, plus the host models for `hosts/`. The 3D assets are Objaverse
LVIS; `src/render/fetch_objaverse.py` reacquires them by UID.

## Running an experiment

Everything is driven by one matrix module, so a stage is one idempotent command and can be re-run
to completion after an interruption:

```bash
python -m src.experiments.run_matrix --stage main       --gpus 0,1,2,3,4,5,6,7
python -m src.experiments.run_matrix --stage controls   --gpus 0,1,2,3,4,5,6,7
python -m src.experiments.run_matrix --stage placement  --gpus 0,1,2,3,4,5,6,7
python -m src.experiments.run_matrix --stage datasize   --gpus 0,1,2,3,4,5,6,7
```

Each BAGEL training run needs about 65 GB, so eight jobs saturate an 8x80 GB node; do not run two
stages concurrently on overlapping GPUs. The entry-point sweeps have their own drivers
(`src/experiments/run_entry_*.sh`), and none of them train: each reads two states off the frozen
model, rotates one onto the other in closed form, and hooks the result onto the residual stream.

## The method

![Mid-stack Semantic Anchoring](figs/method.png)

*Figure 6 of the paper.* Applying the alignment objective at the mid-stack peak and skipping the
generative gradient entirely acquires 56 concepts at 0.898 name matching and 0.808 identity, for a
0.1% relative loss of general text-to-image ability where the generative route costs 41%.
`src/train/anchor.py` implements it; `src/eval/aggregate_method.py` and
`src/eval/aggregate_recipe.py` produce the numbers.

## Checking the numbers without a GPU

`results/` ships the full evaluation tree, so every table can be recomputed from the released data:

```bash
python -m src.eval.aggregate_scale          # the 56-concept conditions and contrasts
python -m src.eval.aggregate_entry7g        # the activation arm of the depth sweep
python -m src.eval.aggregate_anchor_only_7g # the weight arm
python -m src.eval.aggregate_entry_arch     # the depth sweep on the other hosts
python -m src.eval.discovery_confirmation   # g0 versus the six confirmation groups
```

[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) maps each paper table to the script that
writes it, and [`results/README.md`](results/README.md) describes the file layout.

## What is not here

- **Rendered concept images and the Objaverse GLBs.** 1.6 GB of renders and 354 MB of assets.
  `src/render/` regenerates them deterministically from the asset list and seed.
- **LoRA checkpoints.** Each per-condition result records which adapter produced it; the adapters
  themselves are not released.
- **Figure images.** `src/eval/paper_figures.py` and `fig_qualitative.py` regenerate them from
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

Apache-2.0 (`LICENSE`). The upstream model repositories that `hosts/` extends carry their own
licenses.
