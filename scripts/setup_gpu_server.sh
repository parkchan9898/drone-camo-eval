#!/usr/bin/env bash
# NCP GPU 서버(Ubuntu 22.04/24.04) 환경 설치. 서버에서 한 번 실행한다.
#   bash scripts/setup_gpu_server.sh
# 아직 실제 NCP GPU 서버에서 검증하지 않았다. 실패하면 로그를 그대로 공유해 주세요.
set -euo pipefail

ENV=camo
PY=3.10
TORCH=2.1.2
CU=cu118                    # L40S/A100/V100 모두 CUDA 11.8 휠로 동작
PYTORCH3D_TAG=v0.7.5

echo "== 1. GPU 드라이버 확인"
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi가 없습니다. NCP GPU 서버 이미지에 드라이버가 없는 경우입니다."
  echo "  sudo apt-get update && sudo ubuntu-drivers install && sudo reboot  후 다시 실행하세요."
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

echo "== 2. 기본 패키지"
sudo apt-get update -y
sudo apt-get install -y git wget build-essential libgl1 libglib2.0-0 tmux

echo "== 3. Miniconda"
if [ ! -d "$HOME/miniconda3" ]; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/mc.sh
  bash /tmp/mc.sh -b -p "$HOME/miniconda3"
fi
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda create -y -n "$ENV" python="$PY" || true
conda activate "$ENV"

echo "== 4. PyTorch $TORCH ($CU)"
pip install "torch==$TORCH" "torchvision==0.16.2" --index-url "https://download.pytorch.org/whl/$CU"

echo "== 5. PyTorch3D $PYTORCH3D_TAG (소스 빌드, 10~20분)"
conda install -y -c "nvidia/label/cuda-11.8.0" cuda-toolkit   # torch cu118과 같은 nvcc 버전
export CUDA_HOME="$CONDA_PREFIX"
pip install fvcore iopath
FORCE_CUDA=1 pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@$PYTORCH3D_TAG"

echo "== 6. 평가 도구 의존성"
pip install ultralytics pyyaml numpy pandas matplotlib tensorboardX easydict tqdm pytest

echo "== 7. 기준 기법 코드 받기 (third_party/)"
mkdir -p third_party
[ -d third_party/Adversarial_camou ] || git clone https://github.com/WhoTHU/Adversarial_camou third_party/Adversarial_camou
[ -d third_party/UV-Attack ] || git clone https://github.com/PolyLiYJ/UV-Attack third_party/UV-Attack
[ -d third_party/T-SEA ] || git clone https://github.com/Kegard/T-SEA third_party/T-SEA
echo "AdvCaT 데이터·체크포인트는 Google Drive에서 받아야 합니다 (third_party/Adversarial_camou/README.md 2절)."

echo "== 8. 확인"
python - <<'PY'
import torch, pytorch3d
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("pytorch3d", pytorch3d.__version__)
PY
python -m pytest -q tests
echo "완료. 다음부터는: source ~/miniconda3/etc/profile.d/conda.sh && conda activate $ENV"
