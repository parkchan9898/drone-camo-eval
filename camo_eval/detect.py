"""탐지기 실행 래퍼. GPU 서버에서 쓴다.

manifest.csv 형식 (렌더 단계에서 만든다):
  image,cell_id,x1,y1,x2,y2      # 정답 사람 상자(픽셀)
"""
from __future__ import annotations

import csv
from pathlib import Path


def read_manifest(path):
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            yield {"image": row["image"], "cell_id": row["cell_id"],
                   "gt_box": tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2"))}


class UltralyticsPerson:
    """YOLOv8 / YOLO11 / RT-DETR (ultralytics). COCO 사람 클래스 = 0."""

    def __init__(self, weights="yolo11m.pt", device=0, imgsz=640):
        from ultralytics import RTDETR, YOLO
        cls = RTDETR if "rtdetr" in Path(weights).name else YOLO
        self.model = cls(weights)
        self.device, self.imgsz = device, imgsz

    def __call__(self, image_paths):
        res = self.model.predict(image_paths, device=self.device, imgsz=self.imgsz,
                                 conf=0.01, classes=[0], verbose=False)
        out = []
        for r in res:
            b = r.boxes
            out.append([(*xyxy, float(s)) for xyxy, s in zip(b.xyxy.cpu().tolist(), b.conf.cpu().tolist())])
        return out


class TorchvisionFasterRCNN:
    def __init__(self, device="cuda"):
        import torch, torchvision
        w = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=w).eval().to(device)
        self.tf = w.transforms()
        self.device, self.torch = device, torch

    def __call__(self, image_paths):
        from torchvision.io import read_image
        imgs = [self.tf(read_image(p)).to(self.device) for p in image_paths]
        with self.torch.no_grad():
            preds = self.model(imgs)
        out = []
        for p in preds:
            keep = p["labels"] == 1  # torchvision COCO: 1 = person
            out.append([(*b, float(s)) for b, s in zip(p["boxes"][keep].cpu().tolist(), p["scores"][keep].cpu().tolist())])
        return out


def build(name: str, **kw):
    if name == "frcnn":
        return TorchvisionFasterRCNN(**kw)
    return UltralyticsPerson(weights=name, **kw)


def run(detector, manifest, batch=32):
    rows = list(read_manifest(manifest))
    base = Path(manifest).parent
    records = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        dets = detector([str(base / r["image"]) for r in chunk])
        for r, d in zip(chunk, dets):
            records.append({**r, "dets": d})
    return records
