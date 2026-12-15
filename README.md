# drone-camo-eval

드론 시점 120칸(방위 8 × 고각 5 × 고도 3)에서 적대적 위장무늬 SOTA 기법을 **같은 조건**으로 평가하는 1단계 코드.

실험 계획서: https://claude.ai/artifact/RsEPUPmf6AVeP2BzsibTTj

## 구성

| 경로 | 내용 |
| --- | --- |
| `configs/grid.yaml` | 시점 격자, 카메라, 회피 기준, 군복 5색 (**고각·고도·5색은 임시값**) |
| `camo_eval/grid.py` | 칸별 카메라 위치 계산 (PyTorch3D `look_at_view_transform` 인자) |
| `camo_eval/metrics.py` | 회피 판정, 칸별 ASR, 평균·최악 칸·CVaR, 기준 성능 낮은 칸 제외 |
| `camo_eval/detect.py` | 탐지기 래퍼 (YOLOv8/YOLO11/RT-DETR, Faster R-CNN) |
| `scripts/run_eval.py` | 렌더 결과 → 탐지 → `per_cell.csv`, `summary.json` |
| `scripts/setup_gpu_server.sh` | NCP GPU 서버 환경 설치 + AdvCaT·UV-Attack·T-SEA 코드 받기 |

## 회피 판정 (AdvCaT와 동일)

점수 0.5 이상인 사람 상자 중 정답 상자와 IoU 0.1 이상인 것이 없으면 회피 성공.
무늬 없는 옷의 탐지율이 0.5 미만인 칸은 "원래 안 보이는 칸"이라 평가에서 뺀다.

## 실행

로컬(CPU)에서 확인:
```bash
pip install -r requirements.txt
python -m pytest -q
python -m camo_eval.grid --out outputs/grid_poses.csv   # 120칸 카메라 위치표
```

GPU 서버에서:
```bash
git clone <이 저장소> && cd drone-camo-eval
bash scripts/setup_gpu_server.sh
# (렌더 단계 → manifest.csv 생성: 다음 작업)
python scripts/run_eval.py --adv renders/advcat/manifest.csv --clean renders/plain/manifest.csv \
    --detector yolo11m.pt --out results/advcat_yolo11m
```

장시간 학습은 `tmux` 안에서 돌린다. GPU 서버는 정지해도 요금이 나오므로 끝나면 반납한다.

## 다음 작업

1. AdvCaT 재현 (논문 수치 확인)
2. AdvCaT 렌더러에 `grid.py` 카메라를 연결해 120칸 렌더 + `manifest.csv` 생성
3. 무늬 없는 옷 기준 성능 → AdvCaT → UV-Attack → Voronoi 재구현 → T-SEA·대조군
