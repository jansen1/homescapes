"""Procedural albedo textures for the Emberwick common room. All original, generated with numpy."""
import numpy as np, math, os, json
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi

OUT = 'tex'
rs = np.random.RandomState(11)

def vnoise(n, cells, seed):
    """tileable value noise n x n with `cells` lattice cells"""
    r = np.random.RandomState(seed)
    g = r.rand(cells, cells).astype(np.float32)
    return ndi.zoom(g, n / cells, order=3, mode='grid-wrap', grid_mode=True)

def fbm(n, base=4, octs=6, seed=0, gain=0.5):
    out = np.zeros((n, n), np.float32); a = 1; tot = 0
    for o in range(octs):
        c = base * 2 ** o
        if c > n: break
        out += a * vnoise(n, c, seed + o * 17); tot += a; a *= gain
    out /= tot
    return (out - out.min()) / (out.max() - out.min() + 1e-9)

def aniso(n, cu, cv, seed, order=3):
    r = np.random.RandomState(seed)
    g = r.rand(cv, cu).astype(np.float32)
    return ndi.zoom(g, (n / cv, n / cu), order=order, mode='grid-wrap', grid_mode=True)

def shade(h, k=2.0, lx=-0.35, ly=-0.7):
    """soft relief shading from a height map (light from top-left), tileable"""
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * k
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * k
    return np.clip(1.0 + gx * lx + gy * ly, 0.55, 1.5)

def save(name, rgb, q=88):
    a = np.clip(rgb, 0, 1) ** (1 / 2.2)
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(f'{OUT}/{name}.jpg', quality=q, subsampling=0)
    m = (np.clip(rgb, 0, 1)).reshape(-1, 3).mean(0)
    AVG[name] = [round(float(x), 4) for x in m]
    print(name, rgb.shape, AVG[name])

AVG = {}
C = lambda *c: np.array(c, np.float32)

# ---------------------------------------------------------------- stone wall (ashlar), tile = 2.4 m
def stone_wall(n=2048, rows=8, tile_m=2.4):
    r = np.random.RandomState(5)
    hs = r.uniform(0.8, 1.25, rows); hs = np.round(hs / hs.sum() * n).astype(int); hs[-1] = n - hs[:-1].sum()
    bid = np.zeros((n, n), np.int32); edge = np.full((n, n), 1e9, np.float32)
    xx = np.arange(n)[None, :].astype(np.float32)
    y0 = 0; k = 0
    for h in hs:
        ws = []
        while sum(ws) < n - 200:
            ws.append(int(r.uniform(0.36, 0.85) * n / tile_m))
        ws.append(n - sum(ws))
        if ws[-1] < 120: ws[-2] += ws[-1]; ws.pop()
        off = int(r.rand() * n)
        x0 = 0
        yy = np.arange(h)[:, None].astype(np.float32)
        dy = np.minimum(yy, h - 1 - yy)
        for w in ws:
            xs = (np.arange(x0, x0 + w) + off) % n
            dx = np.minimum(np.arange(w), w - 1 - np.arange(w))[None, :].astype(np.float32)
            bid[y0:y0 + h, xs] = k
            edge[y0:y0 + h, xs] = np.minimum(dx, dy)
            k += 1; x0 += w
        y0 += h
    nb = k
    warp = (fbm(n, 6, 5, 3) - 0.5) * 9
    e = np.clip(edge + warp, 0, None)
    mortar = 1 - np.clip((e - 2.5) / 3.0, 0, 1)
    bev = np.clip(e / 16.0, 0, 1) ** 0.6
    base = r.uniform(-1, 1, nb).astype(np.float32)[bid]
    hue = r.uniform(-1, 1, nb).astype(np.float32)[bid]
    n1 = fbm(n, 4, 7, 21); n2 = fbm(n, 32, 5, 33); n3 = fbm(n, 128, 3, 44)
    pits = np.clip((fbm(n, 96, 3, 77) - 0.72) * 6, 0, 1)
    val = 0.40 + 0.075 * base + 0.16 * (n1 - 0.5) + 0.10 * (n2 - 0.5) + 0.07 * (n3 - 0.5) - 0.10 * pits
    col = val[..., None] * (C(1.0, 0.93, 0.82)[None, None] + hue[..., None] * C(0.035, 0.0, -0.045)[None, None])
    stain = fbm(n, 3, 4, 90)[..., None]
    col *= (0.86 + 0.28 * stain)
    hgt = bev * 1.0 + 0.5 * n2 + 0.25 * n3 - 0.6 * pits
    col *= shade(hgt, 2.2)[..., None]
    mcol = C(0.20, 0.185, 0.165)[None, None] * (0.8 + 0.4 * n3[..., None])
    col = col * (1 - mortar[..., None]) + mcol * mortar[..., None]
    col *= (0.82 + 0.18 * np.clip(e / 9.0, 0, 1))[..., None]
    save('stone', col)

# ---------------------------------------------------------------- dressed stone (trim)
def stone_trim(n=1024):
    n1 = fbm(n, 4, 7, 121); n2 = fbm(n, 48, 4, 133); n3 = fbm(n, 200, 2, 144)
    val = 0.47 + 0.14 * (n1 - 0.5) + 0.07 * (n2 - 0.5) + 0.06 * (n3 - 0.5)
    col = val[..., None] * C(1.0, 0.94, 0.84)[None, None]
    col *= shade(0.5 * n2 + 0.3 * n3, 1.6)[..., None]
    save('trim', col)

# ---------------------------------------------------------------- flagstones for the hearth, tile 1.2 m
def flag(n=1024):
    r = np.random.RandomState(8)
    pts = r.rand(14, 2) * n
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    d1 = np.full((n, n), 1e9, np.float32); d2 = d1.copy(); idx = np.zeros((n, n), np.int32)
    for i, (px, py) in enumerate(pts):
        dx = np.abs(xx - px); dx = np.minimum(dx, n - dx); dy = np.abs(yy - py); dy = np.minimum(dy, n - dy)
        d = np.maximum(dx, dy * 1.15) + 0.35 * np.minimum(dx, dy)
        m = d < d1
        d2 = np.where(m, d1, np.minimum(d2, d)); idx = np.where(m, i, idx); d1 = np.where(m, d, d1)
    e = (d2 - d1) + (fbm(n, 8, 4, 5) - 0.5) * 8
    gap = 1 - np.clip((e - 3) / 5, 0, 1)
    base = r.uniform(-1, 1, 14).astype(np.float32)[idx]
    n1 = fbm(n, 6, 6, 61); n2 = fbm(n, 64, 4, 62)
    val = 0.27 + 0.05 * base + 0.10 * (n1 - 0.5) + 0.07 * (n2 - 0.5)
    col = val[..., None] * C(0.95, 0.93, 0.95)[None, None]
    col *= shade(np.clip(e / 20, 0, 1) + 0.4 * n2, 2.0)[..., None]
    col = col * (1 - gap[..., None]) + C(0.07, 0.065, 0.06)[None, None] * gap[..., None]
    save('flag', col)

# ---------------------------------------------------------------- wood helpers
def grain(n, seed, stretch=48, rings=9.0):
    """wood grain running along U (x)"""
    a = aniso(n, 4, 4 * stretch // 4, seed)            # long streaks
    b = aniso(n, 8, 256, seed + 1)
    c = aniso(n, 16, 512, seed + 2, order=1)
    warp = fbm(n, 3, 4, seed + 3)
    yy = (np.arange(n)[:, None] / n).astype(np.float32)
    ring = 0.5 + 0.5 * np.sin((yy * rings + warp * 2.2 + a * 1.2) * 2 * np.pi)
    g = 0.45 * a + 0.3 * b + 0.25 * c
    return g, ring

def wood_floor(n=2048, planks=12):
    r = np.random.RandomState(31)
    g, ring = grain(n, 300, rings=7)
    ph = n // planks
    col = np.zeros((n, n, 3), np.float32); hgt = np.zeros((n, n), np.float32)
    xx = np.arange(n)
    for p in range(planks):
        y0, y1 = p * ph, (p + 1) * ph if p < planks - 1 else n
        joints = np.sort(r.choice(np.arange(60, n - 60, 40), 2, replace=False))
        seg = np.searchsorted(joints, xx) % 2
        for s in range(2):
            m = seg == s
            tone = r.uniform(0.72, 1.18); hue = r.uniform(-1, 1); sh = int(r.rand() * n); shy = int(r.rand() * n)
            gg = np.roll(np.roll(g, sh, 1), shy, 0)[y0:y1][:, m]; rr = np.roll(np.roll(ring, sh, 1), shy, 0)[y0:y1][:, m]
            v = tone * (0.155 + 0.11 * gg + 0.035 * rr)
            col[y0:y1][:, m] = v[..., None] * (C(1.0, 0.60, 0.33) + hue * C(0.04, 0.0, -0.03))[None, None]
        yy = np.arange(y1 - y0)[:, None]
        dy = np.minimum(yy, (y1 - y0) - 1 - yy).astype(np.float32)
        dj = np.min(np.abs(xx[None, :] - joints[:, None]), 0).astype(np.float32)[None, :]
        e = np.minimum(dy, dj + 0 * dy)
        gapm = 1 - np.clip((e - 0.8) / 1.6, 0, 1)
        col[y0:y1] *= (1 - 0.86 * gapm)[..., None]
        hgt[y0:y1] = np.clip(e / 5, 0, 1)
    wear = fbm(n, 5, 5, 400)
    col *= (0.85 + 0.3 * wear)[..., None]
    col *= shade(hgt + 0.5 * g, 1.3)[..., None]
    save('floor', col)

def oak(n=1024):
    g, ring = grain(n, 500, rings=5)
    v = 0.13 + 0.085 * g + 0.03 * ring
    col = v[..., None] * C(1.0, 0.585, 0.31)[None, None]
    col *= (0.88 + 0.24 * fbm(n, 4, 4, 510))[..., None]
    col *= shade(0.6 * g, 1.2)[..., None]
    save('oak', col)

def panel(n=1024):
    """oak wainscot: one frame-and-panel unit, tile 0.6 m wide x 1.2 m tall (texture is square, mapped 0.6 x 1.2)"""
    g, ring = grain(n, 700, rings=6)
    gv = g.T.copy(); rv = ring.T.copy()                # vertical grain for stiles + panel
    v_h = 0.14 + 0.085 * g + 0.03 * ring
    v_v = 0.135 + 0.085 * gv + 0.03 * rv
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    sx, sy = 0.14, 0.085                                # stile / rail half-widths (fraction)
    dx = np.minimum(xx, 1 - xx); dy = np.minimum(yy, 1 - yy)
    rail = (dy < sy)
    stile = (dx < sx) & ~rail
    inner = np.minimum((dx - sx) / 0.12, (dy - sy) / 0.06)
    v = np.where(rail, v_h, v_v)
    col = v[..., None] * C(1.0, 0.585, 0.31)[None, None]
    hgt = np.where(rail | stile, 1.0, np.clip(inner, 0, 1) * 0.8 - 0.2)
    hgt = ndi.gaussian_filter(hgt, 2.0, mode='wrap')
    groove = np.exp(-np.minimum(np.abs(dx - sx), np.abs(dy - sy)) ** 2 / (2 * 0.004 ** 2)) * (~(rail | stile))
    col *= (1 - 0.5 * groove)[..., None]
    col *= np.clip(shade(hgt * 6, 2.0), 0.6, 1.45)[..., None]
    joint = (np.abs(xx - 0.0) < 0.002) | (np.abs(xx - 1.0) < 0.002)
    col *= np.where(joint, 0.5, 1.0)[..., None]
    save('panel', col)

# ---------------------------------------------------------------- fabrics
def leather(n=512):
    n1 = fbm(n, 6, 6, 800); n2 = fbm(n, 64, 3, 810)
    crease = np.clip(1 - np.abs(fbm(n, 12, 4, 820) - 0.5) * 9, 0, 1)
    v = 0.9 + 0.2 * (n1 - 0.5) + 0.10 * (n2 - 0.5) - 0.10 * crease
    save('leather', v[..., None] * C(0.075, 0.16, 0.105)[None, None])

def velvet(n=512):
    n1 = fbm(n, 5, 5, 830); weave = aniso(n, 256, 256, 831, order=1)
    v = 0.92 + 0.2 * (n1 - 0.5) + 0.08 * (weave - 0.5)
    save('velvet', v[..., None] * C(0.42, 0.155, 0.055)[None, None])   # copper / rust

def tartan(n=512):
    pat = [(0.00, 'g'), (0.22, 'n'), (0.30, 'g'), (0.42, 'c'), (0.46, 'g'), (0.58, 'k'), (0.64, 'w'), (0.66, 'k'), (0.72, 'g'), (0.90, 'c'), (0.94, 'g')]
    cols = {'g': C(0.06, 0.16, 0.10), 'n': C(0.04, 0.06, 0.13), 'c': C(0.50, 0.20, 0.06), 'k': C(0.02, 0.03, 0.03), 'w': C(0.62, 0.56, 0.42)}
    t = (np.arange(n) / n * 2) % 1.0
    line = np.zeros((n, 3), np.float32)
    for i, (s, c) in enumerate(pat):
        e = pat[i + 1][0] if i + 1 < len(pat) else 1.0
        line[(t >= s) & (t < e)] = cols[c]
    yy, xx = np.mgrid[0:n, 0:n]
    twill = ((xx + yy) // 2 % 2).astype(bool)
    col = np.where(twill[..., None], line[None, :, :].repeat(n, 0), line[:, None, :].repeat(n, 1))
    col = col * (0.9 + 0.2 * fbm(n, 64, 2, 840))[..., None]
    save('tartan', col)

def wool(n=512):
    n1 = fbm(n, 8, 6, 850); n2 = fbm(n, 96, 2, 851)
    v = 0.62 + 0.25 * (n1 - 0.5) + 0.25 * (n2 - 0.5)
    save('wool', v[..., None] * C(0.95, 0.90, 0.80)[None, None])

# ---------------------------------------------------------------- round rug, 2048, maps to a 5.4 m circle
def rug(n=2048):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    x = (xx / n - 0.5) * 2; y = (yy / n - 0.5) * 2
    rr = np.sqrt(x * x + y * y); th = np.arctan2(y, x)
    G, Rst, Cr, Nv, Cu = C(0.035, 0.11, 0.07), C(0.33, 0.085, 0.04), C(0.60, 0.52, 0.38), C(0.03, 0.045, 0.10), C(0.50, 0.25, 0.08)
    col = np.zeros((n, n, 3), np.float32) + G
    def band(r0, r1, c):
        m = (rr >= r0) & (rr < r1); col[m] = c; return m
    def motif(r0, r1, k, c, shape='diamond', phase=0.0):
        rc = (r0 + r1) / 2; hw = (r1 - r0) / 2
        a = ((th / (2 * np.pi) * k + phase) % 1.0) - 0.5
        u = a * 2; v = (rr - rc) / hw
        if shape == 'diamond': m = (np.abs(u) + np.abs(v)) < 0.82
        elif shape == 'dot': m = (u * u + v * v) < 0.4
        elif shape == 'leaf': m = (np.abs(v) < 0.85 * np.cos(np.clip(u, -1, 1) * np.pi / 2) ** 0.7) & (np.abs(u) < 0.8)
        elif shape == 'tri': m = (v > -0.8) & (v < 0.8 - 1.7 * np.abs(u))
        elif shape == 'wave': m = np.abs(v - 0.55 * np.sin(u * np.pi * 2)) < 0.22
        m &= (rr >= r0) & (rr < r1); col[m] = c
    band(0.94, 1.0, Nv); motif(0.945, 0.995, 96, Cr, 'dot')
    band(0.90, 0.94, Cu)
    band(0.74, 0.90, Rst); motif(0.755, 0.885, 28, Cr, 'leaf'); motif(0.775, 0.865, 28, G, 'leaf'); motif(0.76, 0.88, 28, Cu, 'diamond', 0.5); motif(0.79, 0.85, 28, Nv, 'diamond', 0.5)
    band(0.71, 0.74, Cr); motif(0.712, 0.738, 72, Nv, 'tri')
    band(0.68, 0.71, Nv)
    band(0.36, 0.68, G)
    for (r0, r1, k, ph) in [(0.60, 0.67, 40, 0), (0.52, 0.59, 32, 0.5), (0.44, 0.51, 24, 0), (0.37, 0.43, 20, 0.5)]:
        motif(r0, r1, k, Cu, 'diamond', ph); motif(r0 + 0.012, r1 - 0.012, k, Rst, 'diamond', ph); motif(r0 + 0.026, r1 - 0.026, k, Cr, 'dot', ph)
    band(0.33, 0.36, Cu); band(0.30, 0.33, Nv); motif(0.302, 0.328, 48, Cr, 'dot')
    band(0.0, 0.30, Rst)
    motif(0.17, 0.29, 16, Cr, 'leaf'); motif(0.19, 0.27, 16, G, 'leaf'); motif(0.17, 0.29, 16, Cu, 'tri', 0.5)
    band(0.12, 0.16, Nv); motif(0.122, 0.158, 24, Cu, 'dot')
    m8 = (rr < 0.12) & (np.cos(th * 8) * 0.03 + 0.085 > rr); col[rr < 0.12] = Cr; col[m8] = G; col[rr < 0.035] = Cu
    col[rr >= 1.0] = C(0.05, 0.035, 0.025)
    img = Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.1))
    col = np.asarray(img).astype(np.float32) / 255
    r = np.random.RandomState(4)
    pile = ndi.zoom(r.rand(n // 2, n // 2).astype(np.float32), 2, order=1)
    wv = 0.5 + 0.5 * np.sin(xx * np.pi / 1.5) * np.sin(yy * np.pi / 1.5)
    col *= (0.80 + 0.22 * pile + 0.08 * wv + 0.16 * (fbm(n, 5, 4, 860) - 0.5))[..., None]
    save('rug', col)

# ---------------------------------------------------------------- books: 16 x 4 spines + page/cover cells in the bottom strip
def books(n=1024):
    r = np.random.RandomState(77)
    img = Image.new('RGB', (n, n), (20, 14, 10)); d = ImageDraw.Draw(img)
    pal = [(60, 20, 16), (22, 44, 30), (20, 28, 52), (70, 46, 20), (38, 22, 40), (88, 66, 38), (30, 30, 30), (64, 30, 14), (18, 50, 54), (92, 78, 56), (48, 14, 26), (34, 40, 22)]
    gold = (176, 138, 62); cw, ch = 64, 192
    cells = []
    for j in range(4):
        for i in range(16):
            x0, y0 = i * cw, j * ch
            base = pal[r.randint(len(pal))]; k = r.uniform(0.75, 1.25)
            c = tuple(int(min(255, v * k)) for v in base)
            d.rectangle([x0, y0, x0 + cw - 1, y0 + ch - 1], fill=c)
            style = r.randint(4); g = gold if r.rand() < 0.75 else (150, 150, 140)
            nb = r.randint(2, 5)
            for b in range(nb):
                yb = y0 + 10 + int((ch - 20) * b / max(1, nb - 1) * (0.0 if nb == 1 else 1.0))
                d.rectangle([x0 + 2, yb - 1, x0 + cw - 3, yb + (1 if style % 2 else 2)], fill=g)
            if style < 3:
                ty = y0 + r.randint(34, 70); th_ = r.randint(26, 44)
                lab = tuple(int(v * 0.45) for v in c) if r.rand() < 0.5 else (26, 20, 14)
                d.rectangle([x0 + 6, ty, x0 + cw - 7, ty + th_], fill=lab, outline=g)
                for l in range(r.randint(2, 4)):
                    lw = r.randint(18, 40); ly = ty + 7 + l * 9
                    if ly < ty + th_ - 5: d.line([x0 + cw // 2 - lw // 2, ly, x0 + cw // 2 + lw // 2, ly], fill=g, width=2)
            if style in (1, 3):
                cy = y0 + ch - r.randint(40, 60)
                d.regular_polygon((x0 + cw // 2, cy, 9), 4 if r.rand() < 0.5 else 6, fill=g)
            cells.append(1)
    # bottom strip: y 768..1024 -> pages (x 0..512), cloth covers (512..1024)
    arr = np.asarray(img).astype(np.float32) / 255
    arr = arr ** 2.2
    nz = fbm(n, 64, 3, 870); arr *= (0.8 + 0.4 * nz)[..., None]
    xx = np.arange(n)
    edge = np.minimum(xx % cw, cw - 1 - xx % cw)
    arr[:768] *= (0.55 + 0.45 * np.clip(edge / 9.0, 0, 1) ** 0.6)[None, :, None]     # rounded spine shading
    pg = 0.62 + 0.12 * ((xx // 2) % 2)[None, :] * np.ones((256, 1)) + 0.1 * (nz[768:, :] - 0.5)
    arr[768:, :512] = (pg[:, :512, None] * C(0.95, 0.86, 0.66)[None, None])
    arr[768:, 512:] = (0.8 + 0.4 * nz[768:, 512:, None]) * C(0.5, 0.5, 0.5)[None, None]     # tinted per book by vertex colour
    save('books', arr, q=90)

# ---------------------------------------------------------------- house crest (lantern + oak sprigs + stars) and banner
def crest_draw(d, cx, cy, s, gold=(196, 142, 60), cream=(230, 214, 170), flame=(255, 196, 92)):
    # lantern
    d.ellipse([cx - 0.10 * s, cy - 0.44 * s, cx + 0.10 * s, cy - 0.30 * s], outline=gold, width=max(2, int(0.02 * s)))            # ring
    d.polygon([(cx - 0.17 * s, cy - 0.20 * s), (cx + 0.17 * s, cy - 0.20 * s), (cx + 0.09 * s, cy - 0.31 * s), (cx - 0.09 * s, cy - 0.31 * s)], fill=gold)   # cap
    d.rectangle([cx - 0.15 * s, cy - 0.20 * s, cx + 0.15 * s, cy + 0.22 * s], outline=gold, width=max(3, int(0.028 * s)))
    d.line([cx, cy - 0.20 * s, cx, cy + 0.22 * s], fill=gold, width=max(1, int(0.008 * s)))
    d.polygon([(cx - 0.19 * s, cy + 0.22 * s), (cx + 0.19 * s, cy + 0.22 * s), (cx + 0.14 * s, cy + 0.30 * s), (cx - 0.14 * s, cy + 0.30 * s)], fill=gold)   # base
    # flame
    pts = []
    for i in range(40):
        t = i / 39 * 2 * math.pi; rx = 0.062 * s * (1 - 0.55 * max(0, -math.cos(t)));
        pts.append((cx + math.sin(t) * rx, cy + 0.07 * s + math.cos(t) * -0.13 * s * (1.0 if math.cos(t) > 0 else 0.62)))
    d.polygon(pts, fill=flame)
    d.ellipse([cx - 0.028 * s, cy + 0.07 * s, cx + 0.028 * s, cy + 0.14 * s], fill=(255, 240, 200))
    # oak sprigs either side
    for sg in (-1, 1):
        for i in range(6):
            t = i / 5; a = math.radians(205 + t * 110) if sg < 0 else math.radians(-25 - t * 110)
            px = cx + math.cos(a) * 0.36 * s; py = cy + 0.02 * s - math.sin(a) * 0.36 * s * -1
            px = cx + sg * (0.26 + 0.13 * math.sin(t * math.pi)) * s; py = cy + (0.30 - 0.62 * t) * s
            ang = sg * (40 - 70 * t)
            leaf = Image.new('RGBA', (int(0.2 * s), int(0.11 * s)), (0, 0, 0, 0)); ld = ImageDraw.Draw(leaf)
            w, h = leaf.size
            ld.ellipse([0, h * 0.2, w, h * 0.8], fill=cream + (255,))
            for lx in (0.25, 0.5, 0.75):
                ld.ellipse([w * lx - h * 0.3, 0, w * lx + h * 0.3, h], fill=cream + (255,))
            leaf = leaf.rotate(ang, expand=True, resample=Image.BICUBIC)
            d._image.paste(leaf, (int(px - leaf.size[0] / 2), int(py - leaf.size[1] / 2)), leaf)
    # stars
    for (sx, sy, sr) in [(-0.0, -0.56, 0.035), (-0.24, -0.47, 0.026), (0.24, -0.47, 0.026)]:
        p = []
        for i in range(10):
            a = -math.pi / 2 + i * math.pi / 5; rr_ = sr * s * (1 if i % 2 == 0 else 0.42)
            p.append((cx + sx * s + math.cos(a) * rr_, cy + sy * s + math.sin(a) * rr_))
        d.polygon(p, fill=cream)

def banner(w=512, h=1024):
    img = Image.new('RGB', (w, h), (16, 52, 34)); d = ImageDraw.Draw(img)
    cu = (150, 78, 30); gold = (196, 142, 60)
    d.rectangle([0, 0, w - 1, h - 1], outline=cu, width=26)
    d.rectangle([34, 34, w - 35, h - 35], outline=gold, width=4)
    for y in range(90, h - 60, 70):                     # diamond trellis in darker green
        for x in range(-20, w + 40, 70):
            ox = 35 if (y // 70) % 2 else 0
            d.polygon([(x + ox, y - 22), (x + ox + 14, y), (x + ox, y + 22), (x + ox - 14, y)], fill=(12, 42, 27))
    d.rectangle([0, 0, w - 1, h - 1], outline=cu, width=26); d.rectangle([34, 34, w - 35, h - 35], outline=gold, width=4)
    # shield
    cx, cy, s = w // 2, int(h * 0.40), 330
    sh = [(cx - 0.52 * s, cy - 0.70 * s), (cx + 0.52 * s, cy - 0.70 * s), (cx + 0.52 * s, cy + 0.10 * s)]
    for i in range(1, 20):
        t = i / 20; sh.append((cx + 0.52 * s * math.cos(t * math.pi / 2), cy + 0.10 * s + 0.62 * s * math.sin(t * math.pi / 2)))
    sh.append((cx, cy + 0.72 * s))
    for i in range(19, 0, -1):
        t = i / 20; sh.append((cx - 0.52 * s * math.cos(t * math.pi / 2), cy + 0.10 * s + 0.62 * s * math.sin(t * math.pi / 2)))
    sh.append((cx - 0.52 * s, cy + 0.10 * s))
    d.polygon(sh, fill=(9, 30, 20), outline=gold); d.line(sh + [sh[0]], fill=gold, width=8)
    crest_draw(d, cx, cy + 0.03 * s, s * 0.95)
    a = (np.asarray(img).astype(np.float32) / 255) ** 2.2
    nz = aniso(1024, 256, 256, 880, order=1)[:h, :w]; nz2 = fbm(1024, 6, 4, 881)[:h, :w]
    a *= (0.78 + 0.22 * nz + 0.25 * (nz2 - 0.5))[..., None]
    save('banner', a, q=90)

def crest(n=512):
    img = Image.new('RGB', (n, n), (9, 30, 20)); d = ImageDraw.Draw(img)
    crest_draw(d, n // 2, int(n * 0.54), n * 0.80)
    a = (np.asarray(img).astype(np.float32) / 255) ** 2.2
    a *= (0.8 + 0.4 * fbm(n, 24, 4, 890))[..., None]
    save('crest', a, q=90)

def parchment(n=512):
    n1 = fbm(n, 4, 6, 900); n2 = fbm(n, 64, 3, 901)
    v = 0.60 + 0.16 * (n1 - 0.5) + 0.08 * (n2 - 0.5)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    edge = np.minimum(np.minimum(xx, 1 - xx), np.minimum(yy, 1 - yy))
    v *= 0.72 + 0.28 * np.clip(edge / 0.08, 0, 1)
    save('parchment', v[..., None] * C(1.0, 0.86, 0.60)[None, None])

def fur(n=256):
    warp = fbm(n, 4, 4, 910); yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    st = np.sin((xx * 7 + warp * 1.6 + 0.25 * np.sin(yy * 6.283 * 2)) * 2 * np.pi)
    stripe = np.clip((st - 0.25) * 2.2, 0, 1)
    fine = aniso(n, 16, 128, 912, order=1); blot = fbm(n, 8, 3, 913)
    v = (0.36 - 0.20 * stripe) * (0.82 + 0.3 * fine) * (0.9 + 0.2 * blot)
    save('fur', v[..., None] * C(1.0, 0.56, 0.26)[None, None])     # ginger tabby

def clock(n=256):
    img = Image.new('RGB', (n, n), (226, 212, 176)); d = ImageDraw.Draw(img)
    c = n // 2
    d.ellipse([6, 6, n - 7, n - 7], outline=(40, 30, 20), width=5)
    for i in range(60):
        a = i / 60 * 2 * math.pi; r0 = c - 22 if i % 5 == 0 else c - 15; w_ = 5 if i % 5 == 0 else 2
        d.line([c + math.sin(a) * r0, c - math.cos(a) * r0, c + math.sin(a) * (c - 11), c - math.cos(a) * (c - 11)], fill=(30, 22, 16), width=w_)
    a = (np.asarray(img).astype(np.float32) / 255) ** 2.2
    a *= (0.9 + 0.2 * fbm(n, 8, 4, 920))[..., None]
    save('clock', a, q=90)

os.makedirs(OUT, exist_ok=True)
for f in [stone_wall, stone_trim, flag, wood_floor, oak, panel, leather, velvet, tartan, wool, rug, books, banner, crest, parchment, fur, clock]:
    f()
json.dump(AVG, open(f'{OUT}/avg.json', 'w'))
