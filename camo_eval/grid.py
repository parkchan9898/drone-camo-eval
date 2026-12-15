"""120칸 시점 격자와 칸별 카메라 위치 계산.

좌표계: 인물이 원점에 서 있고 y축이 위, 인물 정면이 +z 방향.
PyTorch3D의 look_at_view_transform(dist, elev, azim)과 같은 규약을 쓴다.
(elev = 수평면에서 위로 잰 카메라 각도, azim = +z에서 잰 방위각)
AdvCaT 코드의 카메라 규약과 다르면 to_pytorch3d()에서 맞춘다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from itertools import product
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Cell:
    idx: int
    azimuth_deg: float
    elevation_deg: float
    altitude_m: float

    @property
    def cell_id(self) -> str:
        return f"a{int(self.azimuth_deg):03d}_e{int(self.elevation_deg):02d}_h{int(self.altitude_m):03d}"


@dataclass(frozen=True)
class CameraPose:
    cell_id: str
    dist_m: float          # 카메라 ~ 바라보는 점 직선거리
    elev_deg: float
    azim_deg: float
    ground_range_m: float  # 수평 거리
    position_xyz: tuple    # 월드 좌표의 카메라 위치
    person_px: float       # 화면에서 사람 키의 대략적 픽셀 수


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_cells(cfg: dict) -> list[Cell]:
    cells = []
    for i, (h, e, a) in enumerate(product(cfg["altitude_m"], cfg["elevation_deg"], cfg["azimuth_deg"])):
        cells.append(Cell(i, float(a), float(e), float(h)))
    return cells


def camera_pose(cell: Cell, cfg: dict) -> CameraPose:
    """고도와 고각으로 카메라 거리를 정한다.

    카메라 높이 = altitude, 바라보는 점 높이 = look_at_height.
    고각 e에서 수직 차이 dh = altitude - look_at_height 이므로
    직선거리 = dh / sin(e), 수평거리 = dh / tan(e).
    """
    look_h = cfg["subject"]["look_at_height_m"]
    dh = cell.altitude_m - look_h
    if dh <= 0:
        raise ValueError(f"고도 {cell.altitude_m} m가 바라보는 점보다 낮다")
    e = math.radians(cell.elevation_deg)
    a = math.radians(cell.azimuth_deg)
    dist = dh / math.sin(e)
    ground = dh / math.tan(e) if cell.elevation_deg < 90 else 0.0
    x = ground * math.sin(a)
    z = ground * math.cos(a)
    y = cell.altitude_m
    # 사람 픽셀 크기 근사: 시선에 수직인 사람 투영 길이 = 키 × cos(e)
    _, img_h = cfg["camera"]["image_size"]
    f_px = (img_h / 2) / math.tan(math.radians(cfg["camera"]["vfov_deg"]) / 2)
    proj_h = cfg["subject"]["height_m"] * math.cos(e) + 0.4 * math.sin(e)  # 0.4 m ≈ 위에서 본 어깨 폭
    person_px = f_px * proj_h / dist
    return CameraPose(cell.cell_id, dist, cell.elevation_deg, cell.azimuth_deg, ground,
                      (round(x, 4), round(y, 4), round(z, 4)), person_px)


def to_pytorch3d(pose: CameraPose) -> dict:
    """pytorch3d.renderer.look_at_view_transform 인자."""
    return {"dist": pose.dist_m, "elev": pose.elev_deg, "azim": pose.azim_deg}


def main():
    import argparse, csv
    p = argparse.ArgumentParser(description="120칸 격자의 카메라 위치표를 CSV로 쓴다")
    p.add_argument("--config", default="configs/grid.yaml")
    p.add_argument("--out", default="outputs/grid_poses.csv")
    args = p.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in make_cells(cfg):
        pose = camera_pose(c, cfg)
        rows.append({**asdict(c), "cell_id": c.cell_id, "dist_m": round(pose.dist_m, 3),
                     "ground_range_m": round(pose.ground_range_m, 3), "person_px": round(pose.person_px, 1)})
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)}칸 → {out}")


if __name__ == "__main__":
    main()
