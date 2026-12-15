"""AdaptiveTrack: трекінг на VisDrone2019-MOT val для рівнів драбини деградації (CPU «edge»).

python scripts/track_eval.py                      # 3 послідовності
python scripts/track_eval.py --seqs 7             # уся val
"""
import argparse, shutil, time
from pathlib import Path
import numpy as np, pandas as pd, cv2

ROOT = Path(__file__).resolve().parents[1]
PT = ROOT / 'models' / 'visdrone-yolo11n.pt'
DATA = ROOT / 'data' / 'visdrone_val.yaml'
MOT = ROOT / 'data' / 'VisDrone2019-MOT-val'
OUT = ROOT / 'results'
EVAL_GT_CLS = [1, 4, 5, 6, 9]   # pedestrian, car, van, truck, bus — протокол VisDrone-MOT
PRED_CLS = [0, 3, 4, 5, 8]      # ті самі класи в індексації моделі

CONFIGS = [  # назва, модель, вхід, детекція кожні N кадрів
    ('baseline: PyTorch FP32', 'pt',   640, 1),
    ('L0: INT8 640, N=1',      'int8', 640, 1),
    ('L1: INT8 640, N=2',      'int8', 640, 2),
    ('L2: INT8 640, N=3',      'int8', 640, 3),
    ('L3: INT8 480, N=3',      'int8', 480, 3),
    ('abl: INT8 480, N=1',     'int8', 480, 1),
    ('abl: INT8 480, N=2',     'int8', 480, 2),
]

ap = argparse.ArgumentParser()
ap.add_argument('--seqs', type=int, default=3)
ap.add_argument('--max-frames', type=int, default=0, help='0 = усі кадри послідовності')
ap.add_argument('--threads', type=int, default=2)
args = ap.parse_args()

# емуляція edge — як у bench_detect.py
import psutil, torch
step = 2 if psutil.cpu_count() > psutil.cpu_count(logical=False) else 1
psutil.Process().cpu_affinity(list(range(0, args.threads * step, step)))
torch.set_num_threads(args.threads)

import supervision as sv
import motmetrics as mm
if not hasattr(np, 'asfarray'):  # motmetrics ще використовує API з numpy 1.x
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)
from ultralytics import YOLO


def weights(kind, imgsz):
    if kind == 'pt':
        return PT
    dst = PT.with_name(f'{PT.stem}_int8_{imgsz}_openvino_model')
    if not dst.exists():
        p = Path(YOLO(PT).export(format='openvino', imgsz=imgsz, int8=True, batch=1,
                                 data=str(DATA), fraction=0.25))
        shutil.move(str(p), str(dst))
    return dst


def load_gt(seq):
    a = np.loadtxt(MOT / 'annotations' / f'{seq}.txt', delimiter=',', ndmin=2)
    a = a[(a[:, 6] > 0) & np.isin(a[:, 7], EVAL_GT_CLS)]   # без ignored-регіонів і зайвих класів
    gt = {}
    for r in a:
        gt.setdefault(int(r[0]), []).append((int(r[1]), r[2:6]))
    return gt


class Propagator:
    """Між детекціями зсуває останні треки з постійною швидкістю."""
    def __init__(self):
        self.last, self.k = {}, 0

    def on_detect(self, det, n):
        new = {}
        for box, tid in zip(det.xyxy, det.tracker_id):
            prev = self.last.get(tid)
            vel = (box - prev[0]) / n if prev is not None else np.zeros(4)
            new[tid] = (box.astype(float), vel)
        self.last, self.k = new, 0

    def step(self):
        self.k += 1
        return [(b + v * self.k, tid) for tid, (b, v) in self.last.items()]


def run(name, kind, imgsz, n, seqs):
    model = YOLO(str(weights(kind, imgsz)), task='detect')
    accs, times = [], []
    for seq in seqs:
        frames = sorted((MOT / 'sequences' / seq).glob('*.jpg'))
        if args.max_frames:
            frames = frames[:args.max_frames]
        gt = load_gt(seq)
        tracker = sv.ByteTrack(frame_rate=max(1, 30 // n))
        prop, acc = Propagator(), mm.MOTAccumulator(auto_id=True)
        model.predict(cv2.imread(str(frames[0])), imgsz=imgsz, device='cpu', verbose=False)  # прогрів
        for i, f in enumerate(frames):
            img = cv2.imread(str(f))
            t0 = time.perf_counter()
            if i % n == 0:
                r = model.predict(img, imgsz=imgsz, conf=0.1, classes=PRED_CLS,
                                  device='cpu', verbose=False)[0]
                det = tracker.update_with_detections(sv.Detections.from_ultralytics(r))
                prop.on_detect(det, n)
                tracks = list(zip(det.xyxy, det.tracker_id))
            else:
                tracks = prop.step()
            times.append((time.perf_counter() - t0) * 1000)

            g = gt.get(i + 1, [])
            gboxes = np.array([x[1] for x in g], dtype=float).reshape(-1, 4)
            pboxes = np.array([b for b, _ in tracks], dtype=float).reshape(-1, 4)
            pboxes[:, 2:] -= pboxes[:, :2]                       # xyxy -> xywh
            acc.update([x[0] for x in g], [int(t) for _, t in tracks],
                       mm.distances.iou_matrix(gboxes, pboxes, max_iou=0.5))
        accs.append(acc)

    s = mm.metrics.create().compute_many(
        accs, names=seqs, generate_overall=True,
        metrics=['mota', 'idf1', 'num_switches', 'precision', 'recall']).loc['OVERALL']
    t = np.array(times)
    return dict(config=name, imgsz=imgsz, detect_every=n,
                MOTA=round(s.mota, 4), IDF1=round(s.idf1, 4), IDsw=int(s.num_switches),
                precision=round(s.precision, 4), recall=round(s.recall, 4),
                ms_mean=round(t.mean(), 2), ms_p95=round(np.percentile(t, 95), 2),
                fps=round(1000 / t.mean(), 1), frames=len(t) // max(1, len(seqs)) * len(seqs))


seqs = sorted(p.name for p in (MOT / 'sequences').iterdir())[:args.seqs]
print('послідовності:', seqs)
rows = []
for cfg in CONFIGS:
    rows.append(run(*cfg, seqs))
    print('✅', rows[-1])

df = pd.DataFrame(rows)
df['speedup'] = (df.fps / df.fps.iloc[0]).round(2)
OUT.mkdir(exist_ok=True)
df.to_csv(OUT / 'track_cpu.csv', index=False)
print('\n' + df.to_string(index=False))