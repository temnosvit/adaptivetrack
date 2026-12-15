"""Бенчмарк детектора на VisDrone2019-DET val: mAP і швидкодія для різних рантаймів.

python scripts/bench_detect.py --device cpu   # «edge»: 2 ядра CPU
python scripts/bench_detect.py --device gpu   # GPU як замінник Jetson: PyTorch vs TensorRT
"""
import argparse, shutil
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PT = ROOT / 'models' / 'visdrone-yolo11n.pt'
DATA = ROOT / 'data' / 'visdrone_val.yaml'
OUT = ROOT / 'results'
IMGSZ = 640

ap = argparse.ArgumentParser()
ap.add_argument('--device', choices=['cpu', 'gpu'], required=True)
ap.add_argument('--threads', type=int, default=2)
args = ap.parse_args()

if args.device == 'cpu':
    # емуляція edge: процес бачить лише N ядер, усі рантайми — N потоків
    import psutil, torch, onnxruntime as ort

    step = 2 if psutil.cpu_count() > psutil.cpu_count(
        logical=False) else 1  # Hyper-Threading: сусідні логічні ядра = одне фізичне
    cores = list(range(0, args.threads * step, step))
    psutil.Process().cpu_affinity(cores)
    print('edge-емуляція: логічні ядра', cores)
    torch.set_num_threads(args.threads)
    _IS = ort.InferenceSession
    def _limited(path, sess_options=None, providers=None, **kw):
        so = sess_options or ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = args.threads, 1
        so.add_session_config_entry('session.intra_op.allow_spinning', '0')
        return _IS(path, sess_options=so, providers=providers, **kw)
    ort.InferenceSession = _limited

from ultralytics import YOLO


def export(fmt, suffix, **kw):
    """Експорт PT -> fmt; результат перейменовуємо, щоб FP16 і INT8 не перезаписували одне одного."""
    dst = PT.with_name(PT.stem + suffix)
    if dst.exists():
        return dst
    p = Path(YOLO(PT).export(format=fmt, imgsz=IMGSZ, batch=1, **kw))
    if p.resolve() != dst.resolve():
        shutil.move(str(p), str(dst))
    return dst


def evaluate(name, weights, device):
    r = YOLO(str(weights), task='detect').val(
        data=str(DATA), imgsz=IMGSZ, batch=1, device=device, workers=0,
        plots=False, verbose=False, project=str(OUT / 'raw'), name='val', exist_ok=True)
    sp = r.speed
    total = sp['preprocess'] + sp['inference'] + sp['postprocess']
    return dict(variant=name, device=args.device, mAP50=round(r.box.map50, 4),
                mAP50_95=round(r.box.map, 4), pre_ms=round(sp['preprocess'], 2),
                infer_ms=round(sp['inference'], 2), post_ms=round(sp['postprocess'], 2),
                total_ms=round(total, 2), fps=round(1000 / total, 1))


if args.device == 'cpu':
    dev = 'cpu'
    variants = [
        ('PyTorch FP32', lambda: PT),
        ('ONNX Runtime FP32', lambda: export('onnx', '_fp32.onnx', simplify=True)),
        ('OpenVINO FP32', lambda: export('openvino', '_openvino_model')),
        ('OpenVINO INT8', lambda: export('openvino', '_int8_openvino_model',
                                         int8=True, data=str(DATA), fraction=0.25)),
    ]
else:
    dev = 0
    variants = [
        ('PyTorch FP32', lambda: PT),
        ('TensorRT FP16', lambda: export('engine', '_fp16.engine', half=True, device=0)),
        ('TensorRT INT8', lambda: export('engine', '_int8.engine', int8=True,
                                         data=str(DATA), fraction=0.25, device=0)),
    ]

rows = []
for name, get in variants:
    try:
        rows.append(evaluate(name, get(), dev))
        print('✅', rows[-1])
    except Exception as e:
        print(f'⚠️ {name}: {type(e).__name__}: {e}')

df = pd.DataFrame(rows)
df['speedup'] = (df.fps / df.fps.iloc[0]).round(2)
OUT.mkdir(exist_ok=True)
df.to_csv(OUT / f'detect_{args.device}.csv', index=False)
print('\n' + df.to_string(index=False))