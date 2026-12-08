#!/usr/bin/env bash
# One-time environment setup on an AutoDL instance (Miniconda image, CUDA 11.8 driver or newer).
# Usage (repository root): bash experiments/official/setup_autodl.sh
# Expects /root/autodl-tmp/LEVIR-CD-256.tar and weights/X3D_L.pyth uploaded beforehand.
# Creates the conda env "change3d" (Python 3.11, torch 2.2.0+cu118 as on the local machine), checks the
# uploads against the local SHA-256 values, unpacks the data and records the environment.
set -eo pipefail
cd "$(dirname "$0")/../.."
DATA=/root/autodl-tmp
TAR_SHA=24d553fa44f885f7f306e2e398e9be5fc26275862a3f8c295f292fd3bea6dcc9
WEIGHTS_SHA=19c99d8ab8f2aceab4f8a59a85f6dbc3c7f3a262a798ca95b906709ed100866b
[[ -f /etc/network_turbo ]] && source /etc/network_turbo || true

echo "$WEIGHTS_SHA  weights/X3D_L.pyth" | sha256sum -c -
if [[ ! -d $DATA/LEVIR-CD-256 ]]; then
  echo "$TAR_SHA  $DATA/LEVIR-CD-256.tar" | sha256sum -c -
  tar -xf "$DATA/LEVIR-CD-256.tar" -C "$DATA"
fi
for split in train:7120 val:1024 test:2048; do
  name=${split%%:*}
  for part in t1 t2 label; do
    n=$(ls "$DATA/LEVIR-CD-256/$name/$part" | wc -l)
    [[ $n == "${split##*:}" ]] || { echo "$name/$part has $n tiles, expected ${split##*:}" >&2; exit 1; }
  done
done
echo "dataset tile counts ok"

source /root/miniconda3/etc/profile.d/conda.sh
conda env list | grep -q '^change3d ' || conda create -y -q -n change3d python=3.11
conda activate change3d
pip install -q torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu118 \
  || pip install -q torch==2.2.0+cu118 torchvision==0.17.0+cu118 torchaudio==2.2.0+cu118 \
       -f https://mirrors.aliyun.com/pytorch-wheels/cu118
pip install -q -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"

out=experiments/official/environment_autodl.txt
{
  echo "# AutoDL environment for the official runs"
  python --version
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  echo "CPU: $(nproc) logical cores, $(lscpu | sed -n 's/^Model name: *//p')"
  echo "RAM: $(free -g | awk '/Mem:/ {print $2}') GB"
  pip freeze
} > "$out"
echo "Wrote $out"
