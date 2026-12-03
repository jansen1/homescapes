"""Write scene.bin + scene.json (geometry grouped by material / lightmap atlas / node) and encode the lightmaps."""
import numpy as np, pickle, json, sys, os
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, '.')
import bpy  # noqa (lib needs mathutils)
OUT = sys.argv[1] if len(sys.argv) > 1 else '../site/emberwick/a'
os.makedirs(OUT, exist_ok=True)
data = pickle.load(open('out/parts.pkl', 'rb')); parts = data['parts']; meta = data['meta']
lm = pickle.load(open('out/lmuv.pkl', 'rb'))
T = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)

def part_arrays(it, pid):
    m = it['m']; v = m.v
    fn = m.fnormals()
    if m.smooth:
        vn = np.zeros_like(v)
        for fi, f in enumerate(m.f):
            p = v[f]; a = np.zeros(3)
            for k in range(len(f)): a += np.cross(p[k], p[(k + 1) % len(f)])
            for i in f: vn[i] += a
        l = np.linalg.norm(vn, axis=1, keepdims=True); vn = np.where(l > 1e-12, vn / np.maximum(l, 1e-12), 0)
    uv1 = lm[pid][1] if pid in lm else None
    P, N, U0, U1, C = [], [], [], [], []
    k = 0
    for fi, f in enumerate(m.f):
        n = len(f)
        for t in range(1, n - 1):
            for c in (0, t, t + 1):
                P.append(v[f[c]]); N.append(vn[f[c]] if m.smooth and np.linalg.norm(vn[f[c]]) > 0.5 else fn[fi]); U0.append(m.uv[k + c]); C.append(m.fc[fi])
                if uv1 is not None: U1.append(uv1[k + c])
        k += n
    return np.array(P), np.array(N), np.array(U0), (np.array(U1) if uv1 is not None else None), np.array(C)

groups = {}
for pid, it in enumerate(parts):
    atl = lm[pid][0] if pid in lm else '-'
    key = (it['mat'], atl, it['node'] or '')
    P, N, U0, U1, C = part_arrays(it, pid)
    if not len(P): continue
    g = groups.setdefault(key, dict(P=[], N=[], U0=[], U1=[], C=[], S=[], pivot=it.get('pivot')))
    g['P'].append(P); g['N'].append(N); g['U0'].append(U0); g['C'].append(C)
    if U1 is not None: g['U1'].append(U1)
    g['S'].append(np.full(len(P), -1 if it['sub'] is None else it['sub'], np.float32))

blob = bytearray(); out = []
def push(arr):
    while len(blob) % 4: blob.append(0)
    off = len(blob); blob.extend(arr.tobytes()); return off
tot = 0
for (mat, atl, node), g in sorted(groups.items()):
    P = np.concatenate(g['P']); N = np.concatenate(g['N']); U0 = np.concatenate(g['U0']); C = np.concatenate(g['C']); S = np.concatenate(g['S'])
    U1 = np.concatenate(g['U1']) if g['U1'] else None
    piv = np.zeros(3) if g['pivot'] is None else np.asarray(g['pivot'], float)
    P = T(P - piv); N = T(N)
    cols = [np.round(P, 5), np.round(N, 3), np.round(U0, 5), np.round(C, 3), S[:, None]] + ([np.round(U1, 6)] if U1 is not None else [])
    key = np.concatenate(cols, 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first); remap = np.empty(len(order), np.int64); remap[order] = np.arange(len(order)); idx = remap[inv.ravel()]; sel = first[order]
    nv = len(sel)
    e = dict(mat=mat, atlas=atl, node=node, nv=int(nv), ni=int(len(idx)))
    e['pos'] = push(P[sel].astype(np.float32)); e['nrm'] = push(np.clip(np.round(N[sel] * 127), -127, 127).astype(np.int8).repeat(1, 0) if False else np.concatenate([np.clip(np.round(N[sel] * 127), -127, 127), np.zeros((nv, 1))], 1).astype(np.int8))
    e['uv'] = push(U0[sel].astype(np.float32)); e['col'] = push(np.concatenate([np.clip(np.round(C[sel] * 127.5), 0, 255), np.full((nv, 1), 255)], 1).astype(np.uint8))
    if U1 is not None: e['uv1'] = push(U1[sel].astype(np.float32))
    if (S >= 0).any(): e['sub'] = push(S[sel].astype(np.float32))
    e['idx'] = push(idx.astype(np.uint32)); e['u16'] = False
    if g['pivot'] is not None: e['pivot'] = [float(x) for x in T(piv[None])[0]]
    out.append(e); tot += len(idx) // 3
open(f'{OUT}/scene.bin', 'wb').write(bytes(blob))
print('groups', len(out), 'tris', tot, 'bin MB', round(len(blob) / 1e6, 2))

# ---------------------------------------------------------------- lightmaps
def fill(arr, mask):
    idx = ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return arr[idx[0], idx[1]]
def denoise(arr, mask, sigma):
    if sigma <= 0: return arr
    w = ndi.gaussian_filter(mask.astype(np.float32), sigma)
    o = np.stack([ndi.gaussian_filter(arr[..., c] * mask, sigma) for c in range(3)], -1) / np.maximum(w[..., None], 1e-4)
    return np.where(mask[..., None], o, arr)
K = {}
SIG = {'F': 1.3, 'N': 1.3, 'D': 0.8}
maps = {}
ATL = [a for a in 'ABC' if os.path.exists(f'out/lm_{a}_F.npy')]
for st in 'FND':
    for atl in ATL:
        a = np.load(f'out/lm_{atl}_{st}.npy').astype(np.float32); mask = a[..., 0] >= 0
        a = np.maximum(a, 0); a = denoise(a, mask, SIG[st] * max(a.shape[0] / 2048, 0.6)); a = fill(a, mask); maps[(atl, st)] = (a, mask)
    allv = np.concatenate([maps[(atl, st)][0][maps[(atl, st)][1]].max(-1) for atl in 'AB'])
    K[st] = float(min(np.percentile(allv, 99.9), 90 * np.median(allv))); print(st, 'K', K[st], 'median', float(np.median(allv)), 'mean', float(allv.mean()))
    for atl in ATL:
        a = maps[(atl, st)][0]; mx = np.maximum(a.max(-1, keepdims=True), 1e-6); knee = 0.5 * K[st]
        mc = np.where(mx > knee, knee + (K[st] - knee) * (1 - np.exp(-(mx - knee) / (K[st] - knee))), mx); a = a * (mc / mx); enc = np.clip(a / K[st], 0, 1) ** (1 / 3.0)
        Image.fromarray((np.flipud(enc) * 255 + 0.5).astype(np.uint8)).save(f'{OUT}/lm_{atl}_{st}.jpg', quality=90, subsampling=0)
meta_out = {k: v for k, v in meta.items() if k not in ('lights', 'cat')}
meta_out['K'] = K
json.dump({'groups': out, 'meta': meta_out}, open(f'{OUT}/scene.json', 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
print('json KB', os.path.getsize(f'{OUT}/scene.json') // 1024)
