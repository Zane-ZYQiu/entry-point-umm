#!/bin/bash
# Create the Python environment for the BAGEL experiments.
#
# BAGEL needs flash-attn, which builds against the installed CUDA toolkit; everything else is a
# plain wheel. The pins are the versions every number in the paper was produced with.
#   bash setup_env.sh [env-name]
set -e
ENV_NAME=${1:-concept}

conda create -y -n "$ENV_NAME" python=3.11
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
# flash-attn compiles; --no-build-isolation keeps it against the torch installed above
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation

echo "environment '$ENV_NAME' ready; see README.md for the model checkpoints it expects"
