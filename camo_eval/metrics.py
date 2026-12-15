"""칸별 회피 성공률(ASR)과 요약 지표.

한 장의 이미지에서 '회피 성공' = 점수 conf_thr 이상인 사람 상자 중
정답 상자와 IoU가 iou_thr 이상인 것이 하나도 없음. (AdvCaT 정의)
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


def iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def is_detected(dets, gt_box, conf_thr: float, iou_thr: float) -> bool:
    """dets: [(x1,y1,x2,y2,score), ...] 사람 클래스만."""
    return any(d[4] >= conf_thr and iou_xyxy(d[:4], gt_box) >= iou_thr for d in dets)


@dataclass
class CellResult:
    cell_id: str
    n: int
    asr: float               # 무늬 입은 경우 회피 성공률
    clean_detect: float | None  # 무늬 없는 옷의 탐지율 (기준 성능)
    excluded: bool           # 기준 성능이 낮아 평가 제외


def per_cell(records, conf_thr=0.5, iou_thr=0.1, clean_records=None, min_clean_detect=0.5):
    """records: [{'cell_id','dets','gt_box'}, ...] (무늬 입힌 렌더)
    clean_records: 같은 형식, 무늬 없는 옷 렌더. 주면 기준 성능이 낮은 칸을 제외한다.
    """
    by_cell = defaultdict(list)
    for r in records:
        by_cell[r["cell_id"]].append(not is_detected(r["dets"], r["gt_box"], conf_thr, iou_thr))
    clean = {}
    if clean_records is not None:
        tmp = defaultdict(list)
        for r in clean_records:
            tmp[r["cell_id"]].append(is_detected(r["dets"], r["gt_box"], conf_thr, iou_thr))
        clean = {k: float(np.mean(v)) for k, v in tmp.items()}
    out = []
    for cid in sorted(by_cell):
        v = by_cell[cid]
        cd = clean.get(cid)
        out.append(CellResult(cid, len(v), float(np.mean(v)), cd,
                              excluded=(cd is not None and cd < min_clean_detect)))
    return out


def summarize(cells: list[CellResult], cvar_alpha=0.1) -> dict:
    """평균, 최악 칸, 하위 alpha 평균(CVaR). 제외 칸은 빼고 계산한다."""
    valid = [c for c in cells if not c.excluded]
    if not valid:
        return {"n_cells": 0, "n_excluded": len(cells)}
    asr = np.array([c.asr for c in valid])
    k = max(1, math.ceil(cvar_alpha * len(asr)))
    worst_k = np.sort(asr)[:k]
    worst = min(valid, key=lambda c: c.asr)
    return {
        "n_cells": len(valid),
        "n_excluded": len(cells) - len(valid),
        "mean_asr": float(asr.mean()),
        "worst_asr": float(asr.min()),
        "worst_cell": worst.cell_id,
        f"cvar{int(cvar_alpha*100)}_asr": float(worst_k.mean()),
        "std_asr": float(asr.std()),
    }
