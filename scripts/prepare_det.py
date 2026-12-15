"""VisDrone2019-DET val -> YOLO-формат + data/visdrone_val.yaml."""
from pathlib import Path
import urllib.request, zipfile
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'VisDrone'
URL = 'https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip'
NAMES = ['pedestrian', 'people', 'bicycle', 'car', 'van',
         'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor']

DATA.mkdir(parents=True, exist_ok=True)
zp = DATA / 'VisDrone2019-DET-val.zip'
if not zp.exists():
    print('завантажую', URL)
    urllib.request.urlretrieve(URL, zp)
src = DATA / 'VisDrone2019-DET-val'
if not src.exists():
    zipfile.ZipFile(zp).extractall(DATA)

img_out, lbl_out = DATA / 'images' / 'val', DATA / 'labels' / 'val'
img_out.mkdir(parents=True, exist_ok=True)
lbl_out.mkdir(parents=True, exist_ok=True)

for ann in tqdm(sorted((src / 'annotations').glob('*.txt'))):
    dst = img_out / f'{ann.stem}.jpg'
    img = dst if dst.exists() else src / 'images' / f'{ann.stem}.jpg'
    W, H = Image.open(img).size
    lines = []
    for row in ann.read_text().strip().splitlines():
        r = row.strip().strip(',').split(',')
        if r[4] == '0':                      # ignored regions
            continue
        x, y, w, h = map(int, r[:4])
        cls = int(r[5]) - 1                  # 1..10 -> 0..9, 11 «others» відкидаємо
        if not 0 <= cls <= 9 or w <= 0 or h <= 0:
            continue
        lines.append(f'{cls} {(x + w/2)/W:.6f} {(y + h/2)/H:.6f} {w/W:.6f} {h/H:.6f}\n')
    (lbl_out / ann.name).write_text(''.join(lines))
    if not dst.exists():
        img.replace(dst)

yaml = ROOT / 'data' / 'visdrone_val.yaml'
yaml.write_text(
    f"path: {DATA.as_posix()}\ntrain: images/val\nval: images/val\n"
    + "names:\n" + ''.join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)),
    encoding='utf-8')
print('кадрів:', len(list(img_out.glob('*.jpg'))), '->', yaml)