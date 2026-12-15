"""렌더 결과(manifest)를 탐지기에 넣어 칸별 ASR과 요약을 쓴다.

예:
  python scripts/run_eval.py --adv renders/advcat/manifest.csv \
      --clean renders/plain/manifest.csv --detector yolo11m.pt --out results/advcat_yolo11m
"""
import argparse, csv, json, sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camo_eval import detect, metrics  # noqa: E402
from camo_eval.grid import load_config  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adv", required=True, help="무늬 입힌 렌더의 manifest.csv")
    p.add_argument("--clean", help="무늬 없는 옷 렌더의 manifest.csv (기준 성능)")
    p.add_argument("--detector", default="yolo11m.pt", help="ultralytics 가중치 또는 frcnn")
    p.add_argument("--config", default="configs/grid.yaml")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    ev = load_config(a.config)["eval"]
    det = detect.build(a.detector)
    adv = detect.run(det, a.adv)
    clean = detect.run(det, a.clean) if a.clean else None
    cells = metrics.per_cell(adv, ev["conf_thr"], ev["iou_thr"], clean, ev["min_clean_detect"])
    summ = metrics.summarize(cells, ev["cvar_alpha"])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_cell.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(cells[0])))
        w.writeheader()
        w.writerows(asdict(c) for c in cells)
    (out / "summary.json").write_text(json.dumps({"detector": a.detector, **summ}, ensure_ascii=False, indent=2))
    print(json.dumps(summ, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
