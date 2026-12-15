"""AdaptiveTrack наживо: FIFO vs Latest(1) vs Latest(1) + драбина під штучним тротлінгом.

Час віртуальний: камера дає кадри з частотою --fps; час обслуговування кожного кадру
виміряно на справжньому інференсі [В], у вікні тротлінгу він множиться на --throttle [П].
Метрики — те, що бачить оператор у кожен тік камери: вік показаного результату і MOTA/IDF1.

python scripts/adaptive_run.py            # три варіанти, таблиця і графік
python scripts/adaptive_run.py --video    # + демо-відео «до | після»
"""
import argparse, sys, time
from collections import deque
from pathlib import Path
import numpy as np, pandas as pd, cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from adaptivetrack.common import (MOT, OUT, PRED_CLS, LEVELS, REL_COST, limit_cpu,
                                  weights, load_gt, mot_update, Propagator)

ap = argparse.ArgumentParser()
ap.add_argument('--seq', default=None, help='за замовчуванням — найдовша послідовність val')
ap.add_argument('--tag', default='', help='суфікс імен файлів результатів, напр. _x6')
ap.add_argument('--fps', type=float, default=30.0)             # частота камери [П]
ap.add_argument('--throttle', type=float, default=3.0)         # множник часу під тротлінгом [П]
ap.add_argument('--t-on', type=float, default=0.25)            # частка відео, коли тротлінг вмикається
ap.add_argument('--t-off', type=float, default=0.60)
ap.add_argument('--slo', type=float, default=119.0)            # межа віку кадру на борту, мс (ДЗ18) [П]
ap.add_argument('--down-s', type=float, default=0.5)           # гістерезис вниз
ap.add_argument('--up-s', type=float, default=3.0)             # гістерезис вгору
ap.add_argument('--threads', type=int, default=2)
ap.add_argument('--video', action='store_true')
args = ap.parse_args()
RHO_DOWN, RHO_UP = 0.9, 0.6

limit_cpu(args.threads)
import supervision as sv
import motmetrics as mm
import matplotlib.pyplot as plt
from ultralytics import YOLO

seqs = sorted((MOT / 'sequences').iterdir(), key=lambda p: len(list(p.glob('*.jpg'))))
seq = args.seq or seqs[-1].name
frames = sorted((MOT / 'sequences' / seq).glob('*.jpg'))
gt = load_gt(seq)
PERIOD = 1000.0 / args.fps
T_END = len(frames) * PERIOD
T_ON, T_OFF = args.t_on * T_END, args.t_off * T_END
print(f'{seq}: {len(frames)} кадрів, {T_END/1000:.1f} с; тротлінг x{args.throttle} '
      f'з {T_ON/1000:.1f} до {T_OFF/1000:.1f} с')

models = {s: YOLO(str(weights('int8', s)), task='detect') for s in {lv[0] for lv in LEVELS}}
for s, m in models.items():
    m.predict(cv2.imread(str(frames[0])), imgsz=s, device='cpu', verbose=False)  # прогрів


def simulate(policy):
    """policy: fifo | latest | adaptive. Журнал: (кадр, час виходу, рівень, сервіс мс, треки)."""
    tracker, prop = sv.ByteTrack(frame_rate=int(args.fps)), Propagator()
    level, k, t_free, last = 0, 0, 0.0, -1
    win, over, under = deque(maxlen=15), None, None
    log = []
    while True:
        i = last + 1 if policy == 'fifo' else max(int(t_free // PERIOD), last + 1)
        if i >= len(frames):
            break
        start = max(t_free, i * PERIOD)
        if start > T_END:                   # камера вимкнулась — решту черги оператор не побачить
            break
        imgsz, n = LEVELS[level]
        img = cv2.imread(str(frames[i]))
        t0 = time.perf_counter()
        if k % n == 0:
            r = models[imgsz].predict(img, imgsz=imgsz, conf=0.1, classes=PRED_CLS,
                                      device='cpu', verbose=False)[0]
            det = tracker.update_with_detections(sv.Detections.from_ultralytics(r))
            prop.on_detect(det, n)
            tids = det.tracker_id if det.tracker_id is not None else []
            tracks = [(b.astype(float), int(t)) for b, t in zip(det.xyxy, tids)]
        else:
            tracks = prop.step()
        s = (time.perf_counter() - t0) * 1000
        if T_ON <= start < T_OFF:
            s *= args.throttle
        t_free, last, k = start + s, i, k + 1
        log.append((i, t_free, level, s, tracks))

        if policy != 'adaptive':
            continue
        win.append(s)
        if len(win) < win.maxlen:
            continue
        rho = np.mean(win) / PERIOD                                   # ρ = λ·E[S] на поточному рівні
        rho_up = rho * REL_COST[level - 1] / REL_COST[level] if level > 0 else None
        over = (over if over is not None else t_free) if rho > RHO_DOWN and level < len(LEVELS) - 1 else None
        under = (under if under is not None else t_free) if rho_up is not None and rho_up < RHO_UP else None
        if over is not None and t_free - over >= args.down_s * 1000:
            level += 1
        elif under is not None and t_free - under >= args.up_s * 1000:
            level -= 1
        else:
            continue
        k, over, under = 0, None, None
        win.clear()
    return log


def operator_view(log):
    """Для кожного тіку камери — останній готовий результат: (тік, час, вік, рівень, треки)."""
    fin = np.array([e[1] for e in log])
    view = []
    for j in range(len(frames)):
        t = j * PERIOD
        p = np.searchsorted(fin, t, side='right') - 1
        if p < 0:
            view.append((j, t, np.nan, None, []))
        else:
            i, _, level, _, tracks = log[p]
            view.append((j, t, t - i * PERIOD, level, tracks))
    return view


def summarize(label, log, view):
    ok = [v for v in view if not np.isnan(v[2])]
    t = np.array([v[1] for v in ok]); age = np.array([v[2] for v in ok])
    late = t[(age > args.slo) & (t >= T_OFF)]
    acc = mm.MOTAccumulator(auto_id=True)
    for j, _, _, _, tracks in view:
        mot_update(acc, gt.get(j + 1, []), tracks)
    m = mm.metrics.create().compute(acc, metrics=['mota', 'idf1'], name=label).iloc[0]
    return dict(variant=label, p95_age_ms=round(float(np.percentile(age, 95)), 1),
                max_age_ms=round(float(age.max()), 1),
                within_slo=round(float((age <= args.slo).mean()), 3),
                processed=round(len(log) / len(frames), 3),
                recovery_s=round(float(late.max() - T_OFF) / 1000, 1) if len(late) else 0.0,
                MOTA=round(float(m.mota), 4), IDF1=round(float(m.idf1), 4),
                levels=sorted({e[2] for e in log}))


VARIANTS = {'fifo': 'до: FIFO, L0', 'latest': 'Latest(1), L0', 'adaptive': 'після: Latest(1) + драбина'}
views, rows = {}, []
for policy, label in VARIANTS.items():
    log = simulate(policy)
    views[policy] = operator_view(log)
    rows.append(summarize(label, log, views[policy]))
    print('✅', rows[-1])

df = pd.DataFrame(rows)
OUT.mkdir(exist_ok=True)
df.to_csv(OUT / f'adaptive_run{args.tag}.csv', index=False)
print('\n' + df.to_string(index=False))

# графік: вік кадру в оператора + рівень драбини
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                             gridspec_kw=dict(height_ratios=[3, 1]))
tt = np.array([v[1] for v in views['fifo']]) / 1000
for policy, label in VARIANTS.items():
    a1.plot(tt, [v[2] for v in views[policy]], label=label, lw=1.2)
a1.axhline(args.slo, ls='--', c='k', lw=1, label=f'межа {args.slo:.0f} мс')
a1.set_yscale('log'); a1.set_ylabel('вік кадру в оператора, мс'); a1.legend(fontsize=8)
lv = [np.nan if v[3] is None else v[3] for v in views['adaptive']]
a2.step(tt, lv, where='post', c='tab:green')
a2.set_yticks(range(len(LEVELS))); a2.set_yticklabels([f'L{i}' for i in range(len(LEVELS))])
a2.invert_yaxis(); a2.set_ylabel('рівень'); a2.set_xlabel('час, с')
for a in (a1, a2):
    a.axvspan(T_ON / 1000, T_OFF / 1000, color='orange', alpha=0.15)
a1.set_title(f'{seq}: тротлінг x{args.throttle:g} (помаранчева смуга)')
fig.savefig(OUT / f'adaptive_run{args.tag}.png', dpi=120, bbox_inches='tight')
print('→', OUT / f'adaptive_run{args.tag}.png')

# демо-відео: зліва «до», справа «після»
if args.video:
    h0, w0 = cv2.imread(str(frames[0])).shape[:2]
    W = 960; sc = W / w0; H = int(h0 * sc)
    out = OUT / f'demo_adaptive{args.tag}.mp4'
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (2 * W, H))

    def panel(img, v, title):
        img = img.copy()
        j, t, age, level, tracks = v
        for b, tid in tracks:
            x1, y1, x2, y2 = (np.asarray(b) * sc).astype(int)
            c = tuple(int(x) for x in np.random.default_rng(tid).integers(60, 255, 3))
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
            cv2.putText(img, str(tid), (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)
        thr = T_ON <= t < T_OFF
        info = 'warm-up' if level is None else (
            f'L{level} ({LEVELS[level][0]}px, det every {LEVELS[level][1]})  age {age:.0f} ms')
        cv2.rectangle(img, (0, 0), (W, 50), (0, 0, 0), -1)
        cv2.putText(img, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, info + (f'   THROTTLE x{args.throttle:g}' if thr else ''), (8, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255) if (thr or age > args.slo) else (0, 255, 0), 1)
        return img

    for vb, va in zip(views['fifo'], views['adaptive']):
        img = cv2.resize(cv2.imread(str(frames[vb[0]])), (W, H))
        vw.write(np.hstack([panel(img, vb, 'BEFORE: FIFO queue, fixed L0'),
                            panel(img, va, 'AFTER: AdaptiveTrack (Latest(1) + ladder)')]))
    vw.release()
    print('→', out)