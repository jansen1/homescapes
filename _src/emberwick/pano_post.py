"""EXR panoramas / probes -> tone-mapped JPGs.  usage: python3 pano_post.py <suffix> <outdir>"""
import bpy, sys, os, json, numpy as np
from PIL import Image
suf = sys.argv[1] if len(sys.argv) > 1 else ''
OUT = sys.argv[2] if len(sys.argv) > 2 else '../site/emberwick/a'
def load(path):
    img = bpy.data.images.load(path); w, h = img.size; a = np.zeros(w * h * 4, np.float32); img.pixels.foreach_get(a); bpy.data.images.remove(img)
    return np.flipud(a.reshape(h, w, 4)[:, :, :3])
def aces(x): return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
EXPO = {'day': 0.62, 'night': 2.6}
for mode in ('day', 'night'):
    for half in 'EW':
        ps = [f'out/pano_{mode}_{half}{q}{suf}.exr' for q in range(4)]
        if not all(os.path.exists(x) for x in ps): continue
        a = np.concatenate([load(x) for x in ps], 1); c = aces(a * EXPO[mode]) ** (1 / 2.2)
        Image.fromarray((c * 255 + 0.5).astype(np.uint8)).save(f'{OUT}/pano_{mode}_{half}.jpg', quality=90, subsampling=0)
        print(mode, half, a.shape, 'mean', a.mean(), 'p99', np.percentile(a, 99))
PK = {}
for mode in ('night', 'day'):
    p = f'out/probe_{mode}.exr'
    if not os.path.exists(p): continue
    a = np.maximum(load(p), 0); k = float(np.percentile(a.max(-1), 99.7)); PK[mode] = k
    enc = np.clip(a / k, 0, 1) ** (1 / 3.0)
    Image.fromarray((enc * 255 + 0.5).astype(np.uint8)).save(f'{OUT}/probe_{mode}.jpg', quality=90)
    print('probe', mode, a.shape, 'K', k)
if PK: json.dump(PK, open('out/probe_k.json', 'w'))
