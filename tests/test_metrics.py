from camo_eval.metrics import iou_xyxy, is_detected, per_cell, summarize

GT = (100, 100, 200, 300)


def rec(cell, dets):
    return {"cell_id": cell, "gt_box": GT, "dets": dets}


def test_iou():
    assert iou_xyxy(GT, GT) == 1.0
    assert iou_xyxy(GT, (300, 300, 400, 400)) == 0.0


def test_detected_rules():
    assert is_detected([(100, 100, 200, 300, 0.9)], GT, 0.5, 0.1)
    assert not is_detected([(100, 100, 200, 300, 0.4)], GT, 0.5, 0.1)      # 점수 낮음
    assert not is_detected([(500, 500, 600, 600, 0.9)], GT, 0.5, 0.1)      # 다른 곳


def test_per_cell_and_summary():
    hit = [(100, 100, 200, 300, 0.9)]
    adv = [rec("A", []), rec("A", hit), rec("B", hit), rec("B", hit), rec("C", []), rec("C", [])]
    clean = [rec("A", hit), rec("B", hit), rec("C", [])]   # C는 무늬 없어도 안 잡힘 → 제외
    cells = {c.cell_id: c for c in per_cell(adv, clean_records=clean)}
    assert cells["A"].asr == 0.5 and cells["B"].asr == 0.0 and cells["C"].asr == 1.0
    assert cells["C"].excluded and not cells["A"].excluded
    s = summarize(list(cells.values()), cvar_alpha=0.1)
    assert s["n_cells"] == 2 and s["n_excluded"] == 1
    assert s["mean_asr"] == 0.25 and s["worst_cell"] == "B" and s["cvar10_asr"] == 0.0
