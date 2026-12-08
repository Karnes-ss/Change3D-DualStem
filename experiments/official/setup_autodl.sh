#!/usr/bin/env bash
# One-time environment setup on an AutoDL instance (Miniconda image, CUDA 11.8 driver or newer).
# Usage (repository root): bash experiments/official/setup_autodl.sh
# Downloads the X3D-L weights and the LEVIR-CD archives on the instance (both checked by SHA-256, archives
# through the hf-mirror.com Hugging Face mirror), crops the tiles with scripts/prepare_levir.py, creates the
# conda env "change3d" (Python 3.11, torch 2.2.0+cu118 as on the local machine) and records the environment.
# AutoDL's /etc/network_turbo proxy is not used: it breaks conda and slows the domestic mirrors.
set -eo pipefail
cd "$(dirname "$0")/../.."
DATA=/root/autodl-tmp
WEIGHTS_SHA=19c99d8ab8f2aceab4f8a59a85f6dbc3c7f3a262a798ca95b906709ed100866b

mkdir -p weights
[[ -f weights/X3D_L.pyth ]] || wget -q -O weights/X3D_L.pyth \
  https://dl.fbaipublicfiles.com/pytorchvideo/model_zoo/kinetics/X3D_L.pyth
echo "$WEIGHTS_SHA  weights/X3D_L.pyth" | sha256sum -c -

source /root/miniconda3/etc/profile.d/conda.sh
conda env list | grep -q '^change3d ' || conda create -y -q -n change3d python=3.11
conda activate change3d
pip install -q torch==2.2.0+cu118 torchvision==0.17.0+cu118 torchaudio==2.2.0+cu118 \
  -f https://mirrors.aliyun.com/pytorch-wheels/cu118
pip install -q -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"

if [[ ! -f $DATA/LEVIR-CD-256/preparation.json ]]; then
  HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com} python scripts/prepare_levir.py \
    --archives "$DATA/levir_zips" --output "$DATA/LEVIR-CD-256" --download
fi
for split in train:7120 val:1024 test:2048; do
  name=${split%%:*}
  for part in t1 t2 label; do
    n=$(ls "$DATA/LEVIR-CD-256/$name/$part" | wc -l)
    [[ $n == "${split##*:}" ]] || { echo "$name/$part has $n tiles, expected ${split##*:}" >&2; exit 1; }
  done
done
echo "dataset tile counts ok"

out=experiments/official/environment_autodl.txt
{
  echo "# AutoDL environment for the official runs"
  python --version
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  echo "CPU: $(( $(cut -d' ' -f1 /sys/fs/cgroup/cpu.max 2>/dev/null || echo 0) / 100000 )) cores (cgroup quota), $(lscpu | sed -n 's/^Model name: *//p')"
  echo "RAM: $(free -g | awk '/Mem:/ {print $2}') GB (host)"
  pip freeze
} > "$out"
echo "Wrote $out"
