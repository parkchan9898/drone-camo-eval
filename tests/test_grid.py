import math
from pathlib import Path

from camo_eval.grid import camera_pose, load_config, make_cells

CFG = load_config(Path(__file__).resolve().parents[1] / "configs/grid.yaml")


def test_120_cells_unique():
    cells = make_cells(CFG)
    assert len(cells) == 120
    assert len({c.cell_id for c in cells}) == 120


def test_geometry_45deg():
    c = next(c for c in make_cells(CFG) if c.elevation_deg == 45 and c.altitude_m == 10 and c.azimuth_deg == 0)
    p = camera_pose(c, CFG)
    dh = 10 - 0.9
    assert math.isclose(p.ground_range_m, dh, rel_tol=1e-6)
    assert math.isclose(p.dist_m, dh * math.sqrt(2), rel_tol=1e-6)
    assert p.position_xyz[0] == 0 and p.position_xyz[2] > 0  # 정면(+z)


def test_nadir_and_size_shrinks_with_altitude():
    cells = [c for c in make_cells(CFG) if c.elevation_deg == 90 and c.azimuth_deg == 0]
    poses = sorted((camera_pose(c, CFG) for c in cells), key=lambda p: p.dist_m)
    assert all(p.ground_range_m == 0 for p in poses)
    px = [p.person_px for p in poses]
    assert px == sorted(px, reverse=True)
