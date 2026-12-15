"""AdaptiveTrack: трекінг на VisDrone2019-MOT val для рівнів драбини деградації (CPU «edge»).

python scripts/track_eval.py                      # 3 послідовності
python scripts/track_eval.py --seqs 7             # уся val
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from adaptivetrack.common import (MOT, OUT, PRED_CLS, limit_cpu, weights, load_gt,
                                  mot_update, Propagator)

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

limit_cpu(args.threads)   # емуляція edge: 2 фізичні ядра

import supervision as sv
import motmetrics as mm
from ultralytics import YOLO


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

            mot_update(acc, gt.get(i + 1, []), tracks)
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