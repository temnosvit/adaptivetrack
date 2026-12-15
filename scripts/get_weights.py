"""Завантажує YOLO11n, донавчений на VisDrone (dronefreak/visdrone-yolo11n), у models/."""
from pathlib import Path
import shutil
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / 'models' / 'visdrone-yolo11n.pt'
out.parent.mkdir(exist_ok=True)
p = hf_hub_download('dronefreak/visdrone-yolo11n', 'best.pt')
shutil.copy(p, out)

from ultralytics import YOLO
print(out, YOLO(out).names)