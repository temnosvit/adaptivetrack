"""Спільні частини конвеєра AdaptiveTrack."""
from pathlib import Path
import shutil
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PT = ROOT / 'models' / 'visdrone-yolo11n.pt'
DATA = ROOT / 'data' / 'visdrone_val.yaml'
MOT = ROOT / 'data' / 'VisDrone2019-MOT-val'
OUT = ROOT / 'results'
EVAL_GT_CLS = [1, 4, 5, 6, 9]   # pedestrian, car, van, truck, bus — протокол VisDrone-MOT
PRED_CLS = [0, 3, 4, 5, 8]      # ті самі класи в індексації моделі

# драбина деградації: (вхід, детекція кожні N кадрів); порядок — за абляцією results/track_cpu.csv
LEVELS = [(640, 1), (640, 2), (640, 3), (480, 3)]
REL_COST = [1.0, 0.58, 0.37, 0.21]   # ms_mean рівня / ms_mean L0 з track_cpu.csv [В]

if not hasattr(np, 'asfarray'):      # motmetrics ще використовує API з numpy 1.x
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)


def limit_cpu(threads):
    """Емуляція edge: процес бачить лише `threads` фізичних ядер."""
    import psutil, torch
    step = 2 if psutil.cpu_count() > psutil.cpu_count(logical=False) else 1
    cores = list(range(0, threads * step, step))
    psutil.Process().cpu_affinity(cores)
    torch.set_num_threads(threads)
    return cores


def weights(kind, imgsz):
    if kind == 'pt':
        return PT
    dst = PT.with_name(f'{PT.stem}_int8_{imgsz}_openvino_model')
    if not dst.exists():
        from ultralytics import YOLO
        p = Path(YOLO(PT).export(format='openvino', imgsz=imgsz, int8=True, batch=1,
                                 data=str(DATA), fraction=0.25))
        shutil.move(str(p), str(dst))
    return dst


def load_gt(seq):
    a = np.loadtxt(MOT / 'annotations' / f'{seq}.txt', delimiter=',', ndmin=2)
    a = a[(a[:, 6] > 0) & np.isin(a[:, 7], EVAL_GT_CLS)]
    gt = {}
    for r in a:
        gt.setdefault(int(r[0]), []).append((int(r[1]), r[2:6]))
    return gt


def mot_update(acc, gt_frame, tracks):
    """Один кадр у motmetrics: gt_frame — [(id, xywh)], tracks — [(xyxy, id)]."""
    import motmetrics as mm
    gboxes = np.array([x[1] for x in gt_frame], dtype=float).reshape(-1, 4)
    pboxes = np.array([b for b, _ in tracks], dtype=float).reshape(-1, 4)
    pboxes[:, 2:] -= pboxes[:, :2]
    acc.update([x[0] for x in gt_frame], [int(t) for _, t in tracks],
               mm.distances.iou_matrix(gboxes, pboxes, max_iou=0.5))


class Propagator:
    """Між детекціями зсуває останні треки з постійною швидкістю."""
    def __init__(self):
        self.last, self.k = {}, 0

    def on_detect(self, det, n):
        tids = det.tracker_id if det.tracker_id is not None else []
        new = {}
        for box, tid in zip(det.xyxy, tids):
            prev = self.last.get(int(tid))
            vel = (box - prev[0]) / n if prev is not None else np.zeros(4)
            new[int(tid)] = (box.astype(float), vel)
        self.last, self.k = new, 0

    def step(self):
        self.k += 1
        return [(b + v * self.k, tid) for tid, (b, v) in self.last.items()]