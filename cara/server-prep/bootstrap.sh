#!/usr/bin/env bash
# Preparation only: never launches training. Run from the test11 project root.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs cache data/aircraft_raw provenance
exec > >(tee -a logs/preparation.log) 2>&1
date -u
echo 'Preparing isolated test11 environment (no training).'
python3 -m venv .venv
PY="$PWD/.venv/bin/python"
"$PY" -m pip install --disable-pip-version-check 'torch==2.5.1' 'torchvision==0.20.1' --index-url https://download.pytorch.org/whl/cu124
"$PY" -m pip install --disable-pip-version-check 'numpy==1.26.4' 'scipy==1.14.1' 'scikit-learn==1.5.2' 'pillow==11.0.0' tqdm requests gdown
"$PY" -m pip freeze > provenance/pip-freeze.txt
if [ ! -d upstream/.git ]; then
  git clone https://github.com/mit-han-lab/tinyml.git upstream
fi
git -C upstream checkout 0e58f314dfe12967d6165f45238b1ea77b0f7a14
git -C upstream submodule update --init once-for-all
for item in 'upstream tinytl-compat.patch' 'upstream/once-for-all ofa-compat.patch'; do
  read -r repo patch <<< "$item"
  if git -C "$repo" apply --check --ignore-whitespace "$PWD/$patch"; then
    git -C "$repo" apply --ignore-whitespace "$PWD/$patch"
  else
    git -C "$repo" apply --reverse --check --ignore-whitespace "$PWD/$patch"
  fi
done
git -C upstream rev-parse HEAD > provenance/upstream-commit.txt
git -C upstream/once-for-all rev-parse HEAD > provenance/ofa-commit.txt
"$PY" server-prep/prepare_assets.py
"$PY" prepare.py
"$PY" prepare_aircraft.py
"$PY" -m py_compile fewshot_depth.py depth_common.py server-prep/run_manifest.py
"$PY" -u - <<'PY'
import json, platform, torch, torchvision, sklearn
from pathlib import Path
from depth_common import build_net, set_trainable
metadata = dict(platform=platform.platform(), torch=torch.__version__,
                torchvision=torchvision.__version__, sklearn=sklearn.__version__,
                cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
assert metadata['cuda_available'], metadata
net = build_net(100)
print('T3 trainable parameters:', set_trainable(net, 'T3'))
Path('provenance/environment.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata,indent=2))
Path('provenance/PREPARATION_COMPLETE').write_text('Assets verified; imports and CPU model construction passed. Training smoke still required.\n')
PY
echo 'Preparation complete. No training was launched.'
