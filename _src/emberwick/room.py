"""Emberwick common room: builds every part as numpy meshes and pickles them for baking/export."""
import numpy as np, math, pickle, json, random
from lib import *

rnd = random.Random(7)
A = 5.0; HW = A * math.tan(D(22.5)); WH = 4.4; APEX = 7.4; T = 0.9; RC = A / math.cos(D(22.5))
PARTS = []; META = {'flames': [], 'blocks': [], 'lights': []}
SCALE = {'curtain': 0.5, 'stone': 2.4, 'trim': 1.0, 'flag': 1.2, 'floor': 2.2, 'oak': 1.0, 'panel': (0.6, 1.2), 'leather': 0.6, 'velvet': 0.5, 'tartan': 0.45, 'wool': 0.5, 'fur': 0.3}
three = lambda p: [round(float(p[0]), 4), round(float(p[2]), 4), round(float(-p[1]), 4)]

# ---------------------------------------------------------------- assembly plumbing
def I(mesh, mat, col=None, uv=None, grain=None, atlas='B', node=None, sub=None, bake=True, off=(0, 0)):
    """item: computes box UVs in the mesh's local frame"""
    m = mesh
    if m.uv is None:
        if mat in SCALE or uv is not None: uvbox(m, uv if uv is not None else SCALE[mat], grain, off)
        else: m.uv = np.zeros((m.nloops(), 2))
    if col is not None and m.fc is None: m.fc = np.tile(np.asarray(col, float), (len(m.f), 1))
    if m.fc is None: m.fc = np.ones((len(m.f), 3))
    m.fc = np.where(np.isnan(m.fc), 1.0, m.fc)
    return dict(m=m, mat=mat, atlas=atlas, node=node, sub=sub, bake=bake)

def X(asm, R=None, t=None):
    out = []
    for it in asm:
        j = dict(it); j['m'] = it['m'].tf(R, t); out.append(j)
    return out
def at(asm, x=0, y=0, z=0, rz=0): return X(asm, Rz(D(rz)) if rz else None, (x, y, z))
def wallR(i): return Rz(D(-45 * i))
def wallC(i): ph = D(90 - 45 * i); return np.array([A * math.cos(ph), A * math.sin(ph), 0])
def onwall(asm, i, u=0, d=0, z=0):
    R = wallR(i); return X(asm, R, wallC(i) + R @ np.array([u, -d, z]))
def wpos(i, u=0, d=0, z=0): return wallC(i) + wallR(i) @ np.array([u, -d, z])
def emit(asm, atlas=None, node=None, pivot=None):
    for it in asm:
        j = dict(it)
        if atlas: j['atlas'] = atlas
        if node and not j['node']: j['node'] = node
        if pivot is not None: j['pivot'] = np.asarray(pivot, float)
        PARTS.append(j)
def bounds(asm):
    v = np.concatenate([it['m'].v for it in asm]); return v.min(0), v.max(0)
def block(asm, pad=0.12):
    lo, hi = bounds(asm); META['blocks'].append([round(lo[0] - pad, 3), round(hi[0] + pad, 3), round(-hi[1] - pad, 3), round(-lo[1] + pad, 3)])
def flame(p, size=1.0, kind='candle', power=None):
    META['flames'].append({'p': three(p), 's': size, 'k': kind})
    META['lights'].append({'p': [float(x) for x in p], 'kind': kind, 'size': size})
def orient_in(m, c):
    c = np.asarray(c, float); n = m.fnormals()
    for i, f in enumerate(m.f):
        if np.dot(n[i], c - m.v[f].mean(0)) < 0: m.f[i] = f[::-1]
    return m
def beam(p0, p1, w, h, up=(0, 0, 1), r=0.012):
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); d = p1 - p0; L = np.linalg.norm(d); x = d / L
    upv = np.asarray(up, float); y = np.cross(upv, x); y /= np.linalg.norm(y); z = np.cross(x, y)
    m = cbox(L, w, h, r); R = np.stack([x, y, z], 1)
    uvbox(m, 1.0, 0)
    return m.tf(R, (p0 + p1) / 2)
def dbl(m):
    """double-sided copy"""
    return join([m, m.flip()])

BRASS = (0.62, 0.42, 0.14); IRON = (0.045, 0.043, 0.042); WAX = (0.78, 0.72, 0.58); GOLD = (0.72, 0.50, 0.16)
DARKOAK = (0.62, 0.55, 0.5); IVORY = (0.80, 0.74, 0.60); EBONY = (0.06, 0.05, 0.045)

# ================================================================ shell
def shell():
    out = []
    corners = [np.array([RC * math.cos(D(112.5 - 45 * k)), RC * math.sin(D(112.5 - 45 * k)), 0]) for k in range(8)]   # corner k is the left end of wall k (seen from inside)
    # floor
    fl = Mesh(np.array(corners[::-1]), [list(range(8))]);
    if fl.fnormals()[0][2] < 0: fl = fl.flip()
    out.append(I(fl, 'floor', atlas='A'))
    # roof faces + beams
    apex = np.array([0, 0, APEX])
    for i in range(8):
        a = corners[i] + (0, 0, WH); b = corners[(i + 1) % 8] + (0, 0, WH)
        m = Mesh(np.array([a, b, apex]), [[0, 1, 2]])
        if m.fnormals()[0][2] > 0: m = m.flip()
        tang = (b - a) / np.linalg.norm(b - a); mid = (a + b) / 2; sl = (apex - mid); sl /= np.linalg.norm(sl)
        uvplanar(m, sl, tang, a, 2.2, 2.2)
        out.append(I(m, 'floor', col=(0.42, 0.40, 0.40), atlas='A'))
        inn = lambda p, k=0.11: p - np.array([p[0], p[1], 0]) / np.linalg.norm(p[:2]) * k if np.linalg.norm(p[:2]) > 0.01 else p
        ap = apex - (0, 0, 0.16)
        out.append(I(beam(inn(a, 0.0) - (0, 0, 0.13), ap, 0.2, 0.26), 'oak', col=DARKOAK, atlas='A'))              # hip rafter
        midl = mid - (0, 0, 0.1)
        out.append(I(beam(midl, ap, 0.13, 0.18), 'oak', col=DARKOAK, atlas='A'))                                    # common rafter
        out.append(I(beam(a - (0, 0, 0.12), b - (0, 0, 0.12), 0.24, 0.24), 'oak', col=DARKOAK, atlas='A'))        # wall plate
        f = 0.52; pa = a + (apex - a) * f - (0, 0, 0.2); pb = b + (apex - b) * f - (0, 0, 0.2)
        out.append(I(beam(pa, pb, 0.14, 0.18), 'oak', col=DARKOAK, atlas='A'))                                      # purlin ring
    boss = lathe([(0.0, APEX - 1.25), (0.05, APEX - 1.22), (0.09, APEX - 1.1), (0.06, APEX - 1.0), (0.12, APEX - 0.9), (0.16, APEX - 0.6), (0.2, APEX - 0.3), (0.22, APEX - 0.05)], 12)
    out.append(I(boss, 'oak', col=DARKOAK, atlas='A'))
    # corner colonnettes
    for k in range(8):
        c = corners[k] * (1 - 0.13 / RC)
        prof = [(0.17, 0), (0.17, 0.12), (0.13, 0.16), (0.15, 0.22), (0.105, 0.28), (0.105, WH - 0.5), (0.13, WH - 0.44), (0.11, WH - 0.38), (0.19, WH - 0.22), (0.2, WH - 0.12)]
        out.append(I(lathe(prof, 10).tf(None, c), 'trim', atlas='A'))
    return out

def plain_wall(i, y_from=0.0):
    w = face_xz([(-HW, y_from), (HW, y_from), (HW, WH), (-HW, WH)], 0)
    return [I(w, 'stone', atlas='A', off=(i * 0.37, 0.13 * i))]

def wainscot(i, gaps=()):
    """oak panelling 1.2 m high along wall i, skipping (u0,u1) gaps"""
    out = []; segs = []; x = -HW
    for (g0, g1) in sorted(gaps):
        if g0 > x: segs.append((x, g0));
        x = g1
    if x < HW: segs.append((x, HW))
    for (a, b) in segs:
        m = face_xz([(a, 0), (b, 0), (b, 1.2), (a, 1.2)], -0.035)
        out.append(I(m, 'panel', atlas='A'))
        out.append(I(cbox((b - a), 0.07, 0.06, 0.012, ((a + b) / 2, -0.035, 1.23)), 'oak', grain=0, atlas='A'))
        out.append(I(cbox((b - a), 0.055, 0.12, 0.01, ((a + b) / 2, -0.03, 0.06)), 'oak', grain=0, atlas='A'))
        for e in (a, b):
            if abs(abs(e) - HW) > 0.01: out.append(I(box(0.035, 0.035, 1.2, (e, -0.0175, 0.6)), 'oak', grain=2, atlas='A'))
    return out

# ================================================================ window wall
def window_wall(i):
    out = []; OW = 1.5; SILL = 0.62; SPR = 2.45; RISE = 1.15; GY = 0.6
    arch = arch_pts(OW, SPR, RISE, 9)
    hole = [(-OW / 2, SILL)] + arch + [(OW / 2, SILL)]
    w = face_xz([(-HW, 0), (HW, 0), (HW, WH), (-HW, WH)], 0, holes=[hole])
    out.append(I(w, 'stone', atlas='A', off=(i * 0.37, 0.13 * i)))
    # reveal
    p0 = [(x, 0.0, z) for (x, z) in hole]; p1 = [(x, T, z) for (x, z) in hole]
    rv = orient_in(strip(p0, p1, closed=True), (0, T / 2, 2.0))
    out.append(I(rv, 'trim', atlas='A', uv=1.0))
    # dressed-stone trim band round the opening
    ctr = np.array([0, 1.9])
    outer = [(x * 1.0 + np.sign(x) * 0.16 if z < SPR else x * (1 + 0.16 / (OW / 2)), z if z < SPR else SPR + (z - SPR) * (1 + 0.16 / RISE)) for (x, z) in [(-OW / 2, 0.0)] + arch + [(OW / 2, 0.0)]]
    inner = [(-OW / 2, 0.0)] + arch + [(OW / 2, 0.0)]
    band = strip([(x, -0.035, z) for (x, z) in inner], [(x, -0.035, z) for (x, z) in outer])
    if band.fnormals()[0][1] > 0: band = band.flip()
    rim = strip([(x, -0.035, z) for (x, z) in outer], [(x, 0, z) for (x, z) in outer])
    orient_out(rim, (0, 0, 1.9));
    rin = strip([(x, -0.035, z) for (x, z) in inner], [(x, 0, z) for (x, z) in inner]); orient_in(rin, (0, 0, 1.9))
    for m in (band, rim): out.append(I(m, 'trim', atlas='A', uv=1.0))
    # seat front (below the sill, the wall is solid): oak seat board + front panel
    out.append(I(cbox(OW + 0.3, 0.62, 0.05, 0.012, (0, 0.24, SILL + 0.025)), 'oak', grain=0, atlas='A'))
    out.append(I(face_xz([(-OW / 2 - 0.15, 0), (OW / 2 + 0.15, 0), (OW / 2 + 0.15, SILL), (-OW / 2 - 0.15, SILL)], -0.04), 'panel', uv=(0.6, 0.62), atlas='A'))
    for sx in (-1, 1): out.append(I(box(0.04, 0.04, SILL, (sx * (OW / 2 + 0.15), -0.02, SILL / 2)), 'oak', grain=2, atlas='A'))
    # cushions and blanket
    out.append(I(pillow(1.42, 0.5, 0.13, 4.0, 20, 8, (0, 0.27, SILL + 0.11)), 'velvet', atlas='A'))
    out.append(I(pillow(0.44, 0.13, 0.44, 5.0, 16, 8).tf(Rz(D(18)) @ Rx(D(-12)), (-0.5, 0.44, SILL + 0.37)), 'tartan'))
    out.append(I(pillow(0.4, 0.12, 0.4, 5.0, 16, 8).tf(Rz(D(-24)) @ Rx(D(-14)), (0.5, 0.40, SILL + 0.35)), 'leather', col=(0.75, 0.75, 0.75)))
    # stone tracery: outer frame + central mullion + transom, glass behind
    fr = strip([(x, GY - 0.05, z) for (x, z) in hole], [(x * (1 - 0.07 / (OW / 2)), GY - 0.05, SILL + 0.07 + (z - SILL) * (1 - 0.14 / (SPR + RISE - SILL))) for (x, z) in hole], closed=True)
    if fr.fnormals()[0][1] > 0: fr = fr.flip()
    out.append(I(fr, 'trim', atlas='A', uv=1.0))
    fin = [(x * (1 - 0.07 / (OW / 2)), SILL + 0.07 + (z - SILL) * (1 - 0.14 / (SPR + RISE - SILL))) for (x, z) in hole]
    out.append(I(orient_in(strip([(x, GY - 0.05, z) for (x, z) in fin], [(x, GY + 0.02, z) for (x, z) in fin], closed=True), (0, GY, 2.0)), 'trim', atlas='A', uv=1.0))
    out.append(I(box(0.09, 0.09, SPR + RISE - SILL - 0.2, (0, GY - 0.01, (SILL + SPR + RISE) / 2 - 0.05)), 'trim', atlas='A'))
    out.append(I(box(OW - 0.1, 0.07, 0.07, (0, GY - 0.01, SPR - 0.05)), 'trim', atlas='A'))
    g = face_xz(hole, GY + 0.02)
    uvplanar(g, (1, 0, 0), (0, 0, 1), (0, 0, 0), 1, 1)
    out.append(I(g, 'window', bake=False))
    # outside sill with snow
    sn = pillow(OW + 0.1, 0.34, 0.16, 3.0, 16, 6, (0, T - 0.12, SILL + 0.02))
    out.append(I(sn, 'snow', bake=False))
    # heavy drapes on a brass rod
    for sx in (-1, 1):
        rows = []
        for (z, wdt, shift) in ((0.03, 0.52, 0.0), (1.45, 0.26, 0.15), (2.6, 0.44, 0.05), (3.92, 0.52, 0.0)):
            xs_ = np.linspace(-wdt / 2, wdt / 2, 15)
            rows.append([(sx * (1.2 + shift) + x, -0.075 - 0.04 * math.sin(k * math.pi * 0.9 + sx) - (0.03 if z == 1.45 else 0), z) for k, x in enumerate(xs_)])
        for k in range(3):
            st_ = strip(rows[k], rows[k + 1], smooth=True)
            if st_.fnormals()[0][1] > 0: st_ = st_.flip()
            out.append(I(st_, 'curtain', col=(0.14, 0.33, 0.2), atlas='A'))
        out.append(I(sweep([(sx * 1.3, -0.11, 1.45), (sx * 1.02, -0.13, 1.42), (sx * 1.3, -0.15, 1.45), (sx * 1.5, -0.13, 1.47)], 0.012, 5, closed=True), 'metal', col=BRASS))
    out.append(I(cyl(0.016, 3.3, 8).tf(Ry(D(90)), (-1.65, -0.09, 3.95)), 'metal', col=BRASS))
    for sx in (-1, 1): out.append(I(sphere(0.035, 8, 6, c=(sx * 1.68, -0.09, 3.95)), 'metal', col=BRASS))
    # little lantern on the seat
    lx = 0.0
    out.append(I(cyl(0.05, 0.012, 10, z=SILL + 0.175).tf(None, (lx, 0.42, 0)), 'metal', col=BRASS))
    out.append(I(cyl(0.022, 0.11, 8, z=SILL + 0.187).tf(None, (lx, 0.42, 0)), 'plain', col=WAX))
    return out, (lx, -0.42, SILL + 0.32)

# ================================================================ fireplace wall
def fireplace():
    out = []; BW = 1.6; BD = 0.5; FO = 0.8; FS = 0.95; FR = 0.3     # breast half-width, depth, firebox half-opening, spring, rise
    # wall either side + above is hidden by the breast only partly: full wall with firebox hole
    arch = [(FO * math.cos(math.pi - math.pi * k / 12), FS + FR * math.sin(math.pi * k / 12)) for k in range(13)]
    hole_open = [(-FO, 0)] + arch + [(FO, 0)]
    left = face_xz([(-HW, 0), (-BW, 0), (-BW, WH), (-HW, WH)], 0); right = face_xz([(BW, 0), (HW, 0), (HW, WH), (BW, WH)], 0)
    out.append(I(join([left, right]), 'stone', atlas='A', off=(0.2, 0.1)))
    front = face_xz([(-BW, 0)] + hole_open + [(BW, 0), (BW, WH), (-BW, WH)], -BD)
    out.append(I(front, 'stone', atlas='A', off=(0.61, 0.33)))
    for sx in (-1, 1):
        s = Mesh([(sx * BW, 0, 0), (sx * BW, -BD, 0), (sx * BW, -BD, WH), (sx * BW, 0, WH)], [[0, 1, 2, 3]])
        if s.fnormals()[0][0] * sx < 0: s = s.flip()
        out.append(I(s, 'stone', atlas='A', off=(0.3, 0.5)))
    # firebox interior (sooty)
    FB = 0.32   # back of firebox (into the wall)
    p0 = [(x, -BD, z) for (x, z) in hole_open]; p1 = [(x * 0.82, FB, z * 0.92) for (x, z) in hole_open]
    inside = orient_in(strip(p0, p1), (0, 0, 0.5))
    out.append(I(inside, 'stone', col=(0.16, 0.14, 0.13), atlas='A'))
    back = face_xz([(x * 0.82, z * 0.92) for (x, z) in hole_open], FB)
    out.append(I(back, 'stone', col=(0.12, 0.105, 0.10), atlas='A'))
    fl = Mesh([(-FO, -BD, 0.03), (FO, -BD, 0.03), (FO * 0.82, FB, 0.03), (-FO * 0.82, FB, 0.03)], [[0, 1, 2, 3]])
    if fl.fnormals()[0][2] < 0: fl = fl.flip()
    out.append(I(fl, 'flag', col=(0.5, 0.48, 0.47), atlas='A'))
    # dressed surround
    oarch = [(x * (1 + 0.26 / FO), FS + (z - FS) * (1 + 0.26 / FR)) for (x, z) in arch]
    band = strip([(x, -BD - 0.06, z) for (x, z) in [(-FO, 0)] + arch + [(FO, 0)]], [(x, -BD - 0.06, z) for (x, z) in [(-FO - 0.26, 0)] + oarch + [(FO + 0.26, 0)]])
    if band.fnormals()[0][1] > 0: band = band.flip()
    out.append(I(band, 'trim', atlas='A', uv=1.0))
    rin = orient_in(strip([(x, -BD - 0.06, z) for (x, z) in [(-FO, 0)] + arch + [(FO, 0)]], [(x, -BD, z) for (x, z) in [(-FO, 0)] + arch + [(FO, 0)]]), (0, -BD, 0.5))
    rout = orient_out(strip([(x, -BD - 0.06, z) for (x, z) in [(-FO - 0.26, 0)] + oarch + [(FO + 0.26, 0)]], [(x, -BD, z) for (x, z) in [(-FO - 0.26, 0)] + oarch + [(FO + 0.26, 0)]]), (0, -BD, 0.5))
    out += [I(rin, 'trim', atlas='A', uv=1.0), I(rout, 'trim', atlas='A', uv=1.0)]
    # pilasters, mantel, overmantel
    for sx in (-1, 1):
        out.append(I(cbox(0.3, 0.16, 1.5, 0.02, (sx * 1.3, -BD - 0.08, 0.75)), 'trim', atlas='A'))
        out.append(I(cbox(0.36, 0.2, 0.14, 0.02, (sx * 1.3, -BD - 0.1, 0.07)), 'trim', atlas='A'))
        out.append(I(cbox(0.34, 0.24, 0.12, 0.03, (sx * 1.3, -BD - 0.12, 1.5)), 'trim', atlas='A'))
    out.append(I(cbox(3.2, 0.42, 0.1, 0.025, (0, -BD - 0.17, 1.63)), 'oak', grain=0, atlas='A'))
    out.append(I(cbox(3.0, 0.3, 0.06, 0.02, (0, -BD - 0.12, 1.55)), 'trim', atlas='A'))
    out.append(I(cbox(2.2, 0.08, 1.75, 0.03, (0, -BD - 0.04, 2.72)), 'trim', atlas='A'))
    # crest plaque
    sh = [(-0.5, 0.62), (0.5, 0.62), (0.5, 0.0)] + [(0.5 * math.cos(t * math.pi / 2 / 10), -0.62 * math.sin(t * math.pi / 2 / 10)) for t in range(1, 10)] + [(0, -0.66)] + [(-0.5 * math.cos(t * math.pi / 2 / 10), -0.62 * math.sin(t * math.pi / 2 / 10)) for t in range(9, 0, -1)] + [(-0.5, 0.0)]
    sh = [(x, z + 2.72) for (x, z) in sh]
    pl = prism(sh, -BD - 0.13, -BD - 0.08)
    uvplanar(pl, (1, 0, 0), (0, 0, 1), (-0.66, 0, 2.72 - 0.68), 1.32, 1.32)
    out.append(I(pl, 'crest', atlas='A'))
    rimsh = [(x * 1.12, 2.72 + (z - 2.72) * 1.10) for (x, z) in sh]
    out.append(I(prism(rimsh, -BD - 0.105, -BD - 0.08), 'metal', col=GOLD, atlas='A'))
    # hearth slab
    out.append(I(cbox(3.0, 0.95, 0.06, 0.015, (0, -BD - 0.475, 0.03)), 'flag', atlas='A'))
    # andirons + logs + ember bed
    for sx in (-1, 1):
        out.append(I(cbox(0.03, 0.5, 0.03, 0.005, (sx * 0.38, -0.2, 0.12)), 'plain', col=IRON))
        out.append(I(cbox(0.035, 0.035, 0.42, 0.005, (sx * 0.38, -0.44, 0.24)), 'plain', col=IRON))
        out.append(I(sphere(0.04, 8, 6, c=(sx * 0.38, -0.44, 0.47)), 'metal', col=BRASS))
        for yy in (-0.44, 0.02): out.append(I(box(0.03, 0.03, 0.12, (sx * 0.38, yy, 0.09)), 'plain', col=IRON))
    logs = [((-0.42, -0.22, 0.2), (0.44, -0.16, 0.2), 0.075), ((-0.4, 0.0, 0.2), (0.42, -0.04, 0.2), 0.085), ((-0.3, -0.16, 0.33), (0.36, -0.02, 0.36), 0.07), ((-0.05, -0.3, 0.18), (0.3, 0.1, 0.42), 0.055)]
    for (a, b, r) in logs:
        m = sweep([a, b], r, 9)
        m.fc = np.tile(np.array([0.10, 0.07, 0.05]), (len(m.f), 1)); m.fc[-2:] = (0.5, 0.36, 0.2)
        out.append(I(m, 'plain'))
    out.append(I(sphere(1, 12, 5, (0.5, 0.26, 0.07), c=(0, -0.1, 0.1)), 'ember', bake=False))
    # log basket to the right of the hearth
    for k, (dx, dz) in enumerate([(-0.11, 0.1), (0.11, 0.1), (0, 0.27), (-0.2, 0.27), (0.2, 0.27), (0.1, 0.43), (-0.1, 0.43)]):
        m = sweep([(1.95 + dx, -BD - 0.72, dz), (1.95 + dx, -BD - 0.2, dz)], 0.085, 9)
        m.fc = np.tile(np.array([0.2, 0.13, 0.08]), (len(m.f), 1)); m.fc[-2:] = (0.62, 0.45, 0.26)
        out.append(I(m, 'plain'))
    for yy in (-BD - 0.66, -BD - 0.26):
        hoop = [(1.95 + 0.36 * math.cos(a), yy, 0.34 + 0.36 * math.sin(a)) for a in np.linspace(math.pi + 0.5, 2 * math.pi - 0.5 + 0 * 1, 9)]
        hoop = [(1.59, yy, 0.62)] + hoop + [(2.31, yy, 0.62)]
        out.append(I(sweep(hoop, 0.012, 6), 'plain', col=IRON))
    # mantel things: clock, candlesticks, vase, books
    cy = -BD - 0.17; cz = 1.68
    body = [(-0.13, 0), (0.13, 0), (0.13, 0.22)] + [(0.13 * math.cos(a), 0.22 + 0.1 * math.sin(a)) for a in np.linspace(0, math.pi, 9)][1:-1] + [(-0.13, 0.22)]
    out.append(I(prism([(x, z + cz) for (x, z) in body], cy - 0.07, cy + 0.07), 'oak', col=(0.8, 0.7, 0.65)))
    out.append(I(cbox(0.32, 0.18, 0.03, 0.008, (0, cy, cz + 0.015)), 'oak', grain=0))
    cf = face_xz([(-0.09, cz + 0.07), (0.09, cz + 0.07), (0.09, cz + 0.25), (-0.09, cz + 0.25)], cy - 0.072)
    uvplanar(cf, (1, 0, 0), (0, 0, 1), (-0.09, 0, cz + 0.07), 0.18, 0.18)
    out.append(I(cf, 'clock'))
    cc = (0, cy - 0.076, cz + 0.16)
    out.append(I(box(0.012, 0.004, 0.055, (0, cy - 0.076, cz + 0.16 + 0.022)), 'plain', col=(0.03, 0.03, 0.03), node='clock_h', bake=False))
    out.append(I(box(0.008, 0.004, 0.078, (0, cy - 0.079, cz + 0.16 + 0.033)), 'plain', col=(0.03, 0.03, 0.03), node='clock_m', bake=False))
    META['clock'] = three(wpos(0, cc[0], -cc[1], cc[2]))
    fl_pts = []
    for sx in (-1, 1):
        x = sx * 0.62
        out.append(I(lathe([(0.055, cz), (0.055, cz + 0.012), (0.018, cz + 0.03), (0.012, cz + 0.1), (0.022, cz + 0.13), (0.012, cz + 0.16), (0.012, cz + 0.2), (0.035, cz + 0.215), (0.035, cz + 0.225)], 10).tf(None, (x, cy, 0)), 'metal', col=BRASS))
        out.append(I(cyl(0.011, 0.16, 8, z=cz + 0.225).tf(None, (x, cy, 0)), 'plain', col=WAX))
        fl_pts.append((x, -cy, cz + 0.41))
    out.append(I(lathe([(0.04, cz), (0.075, cz + 0.07), (0.08, cz + 0.14), (0.045, cz + 0.22), (0.035, cz + 0.27), (0.05, cz + 0.3)], 12).tf(None, (1.2, cy, 0)), 'plain', col=(0.10, 0.22, 0.30)))
    out += at(bookstack(4), -1.15, cy, cz, 12)
    return out, fl_pts

# ================================================================ books
def book_uv(kind, cell=None):
    if kind == 'spine':
        i, j = cell; u0, u1 = i / 16 + 0.002, (i + 1) / 16 - 0.002; v1 = 1 - j * 192 / 1024 - 0.002; v0 = 1 - (j + 1) * 192 / 1024 + 0.002
        return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    if kind == 'pages': return [(0.05, 0.03), (0.45, 0.03), (0.45, 0.22), (0.05, 0.22)]
    return [(0.55, 0.03), (0.95, 0.03), (0.95, 0.22), (0.55, 0.22)]
COVERS = [(0.30, 0.09, 0.07), (0.09, 0.2, 0.13), (0.09, 0.12, 0.26), (0.34, 0.2, 0.08), (0.18, 0.1, 0.2), (0.4, 0.3, 0.16), (0.12, 0.12, 0.12), (0.3, 0.13, 0.06)]
def book(t, h, d, lean=0.0):
    """book standing at x in [0,t], spine at y=-d (front), back at y=0, z in [0,h]. Returns Mesh with uv+fc (5 faces: spine, top, left, right, front-of-pages n/a)"""
    V = [(0, -d, 0), (t, -d, 0), (t, -d, h), (0, -d, h), (0, 0, 0), (t, 0, 0), (t, 0, h), (0, 0, h)]
    F = [[0, 1, 2, 3], [3, 2, 6, 7], [4, 0, 3, 7], [1, 5, 6, 2]]
    cell = (rnd.randrange(16), rnd.randrange(4)); cov = COVERS[rnd.randrange(len(COVERS))]
    uv = np.array(book_uv('spine', cell) + book_uv('pages') + book_uv('cover') + book_uv('cover'))
    fc = np.array([(1, 1, 1), (1, 1, 1), cov, cov], float)
    m = Mesh(V, F, False, uv, fc)
    if lean: m = m.tf(Ry(D(lean)))
    return m
def book_closed(w, d, t):
    """book lying flat: w along x (spine on -y side), d deep, t thick, with all 6 faces"""
    V = [(-w / 2, -d / 2, 0), (w / 2, -d / 2, 0), (w / 2, d / 2, 0), (-w / 2, d / 2, 0), (-w / 2, -d / 2, t), (w / 2, -d / 2, t), (w / 2, d / 2, t), (-w / 2, d / 2, t)]
    F = [[0, 1, 5, 4], [4, 5, 6, 7], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    cell = (rnd.randrange(16), rnd.randrange(4)); cov = COVERS[rnd.randrange(len(COVERS))]
    sp = book_uv('spine', cell); sp = [sp[1], sp[2], sp[3], sp[0]]
    uv = np.array(sp + book_uv('cover') + book_uv('pages') + book_uv('pages') + book_uv('pages'))
    fc = np.array([(1, 1, 1), cov, (1, 1, 1), (1, 1, 1), (1, 1, 1)], float)
    return Mesh(V, F, False, uv, fc)
def bookstack(n, w=0.2, d=0.15):
    out = []; z = 0
    for k in range(n):
        t = rnd.uniform(0.025, 0.05); ww = w * rnd.uniform(0.85, 1.05)
        out.append(I(book_closed(ww, d * rnd.uniform(0.9, 1.05), t).tf(Rz(D(rnd.uniform(-14, 14))), (0, 0, z)), 'books')); z += t
    return out
def shelf_books(x0, x1, z, clear, depth, fill=0.9):
    """a row of books on a shelf between x0..x1 at height z"""
    ms = []; x = x0 + rnd.uniform(0, 0.03)
    while x < x1 - 0.07:
        if rnd.random() > fill:                                # a gap, sometimes with a flat stack
            gap = rnd.uniform(0.12, 0.3)
            if rnd.random() < 0.6 and x + gap < x1 - 0.03 and gap > 0.2:
                zz = z
                for k in range(rnd.randrange(2, 5)):
                    t = rnd.uniform(0.025, 0.05)
                    ms.append(book_closed(depth * 0.8, gap * 0.82, t).tf(Rz(D(90 + rnd.uniform(-4, 4))), (x + gap / 2, -depth * 0.55, zz))); zz += t
            x += gap; continue
        t = rnd.uniform(0.022, 0.058); h = min(clear - 0.02, rnd.uniform(0.19, 0.30)); d = rnd.uniform(0.15, 0.22)
        if x + t > x1 - 0.01: break
        lean = 0
        ms.append(book(t, h, d).tf(None, (x, -(depth - 0.03 - d) - rnd.uniform(0, 0.025), z)))
        x += t + 0.001
    return [I(join(ms), 'books')] if ms else []

def bookcase(w, h, d, nshelf, bays, fill=0.9, atlas='A'):
    """back at y=0, front at y=-d, centred in x"""
    out = []; th = 0.035
    car = [cbox(th, d, h, 0.006, (-w / 2 + th / 2, -d / 2, h / 2)), cbox(th, d, h, 0.006, (w / 2 - th / 2, -d / 2, h / 2)),
           cbox(w + 0.1, d + 0.06, 0.07, 0.012, (0, -d / 2 - 0.01, h + 0.03)), cbox(w + 0.04, d + 0.03, 0.12, 0.01, (0, -d / 2 - 0.005, 0.06))]
    for m in car[:2]: uvbox(m, 1.0, 2)
    for m in car[2:]: uvbox(m, 1.0, 0)
    out += [I(m, 'oak', atlas=atlas) for m in car]
    bk = face_xz([(-w / 2, 0.1), (w / 2, 0.1), (w / 2, h), (-w / 2, h)], -0.012)
    out.append(I(bk, 'oak', col=(0.55, 0.5, 0.48), grain=2, atlas=atlas))
    bw = (w - 2 * th) / bays
    for b in range(1, bays):
        m = cbox(th, d - 0.02, h - 0.12, 0.005, (-w / 2 + th + b * bw, -d / 2 + 0.01, h / 2 + 0.05)); uvbox(m, 1.0, 2); out.append(I(m, 'oak', atlas=atlas))
    zs = [0.12 + (h - 0.12 - 0.02) * k / nshelf for k in range(nshelf)]
    for k, z in enumerate(zs):
        m = cbox(w - 2 * th, d - 0.015, 0.03, 0.005, (0, -d / 2 + 0.0075, z)); uvbox(m, 1.0, 0); out.append(I(m, 'oak', atlas=atlas))
        clear = (zs[k + 1] if k + 1 < nshelf else h - 0.02) - z - 0.03
        for b in range(bays):
            x0 = -w / 2 + th + b * bw + 0.012; x1 = x0 + bw - 0.024
            out += shelf_books(x0, x1, z + 0.016, clear, d, fill)
    return out

# ================================================================ furniture
def leg(h, r=0.035, n=8):
    return lathe([(r * 0.55, 0), (r * 0.7, h * 0.12), (r, h * 0.3), (r * 0.7, h * 0.5), (r, h * 0.78), (r * 1.1, h)], n)

def sofa(w=2.25):
    out = []; L = 'leather'; c = (0.62, 0.62, 0.62)
    out.append(I(cbox(w, 0.92, 0.26, 0.04, (0, 0, 0.27)), L, col=c, atlas='A'))
    n = 3; cw = (w - 0.36) / n
    for k in range(n):
        x = -w / 2 + 0.18 + cw * (k + 0.5)
        out.append(I(pillow(cw - 0.01, 0.74, 0.2, 4.5, 18, 8, (x, -0.06, 0.49)), L, col=c, atlas='A'))
        out.append(I(pillow(cw - 0.01, 0.2, 0.5, 4.0, 18, 8).tf(Rx(D(-12)), (x, 0.3, 0.78)), L, col=c, atlas='A'))
    out.append(I(cbox(w, 0.2, 0.72, 0.05).tf(Rx(D(-10)), (0, 0.4, 0.66)), L, col=c, atlas='A'))
    bp = [(0.285, 0.66), (0.325, 0.9), (0.352, 1.035), (0.4, 1.052), (0.52, 1.05), (0.578, 1.03), (0.585, 0.85), (0.552, 0.5)]
    bk = strip([(-0.75, y, z) for (y, z) in bp], [(-0.05, y, z) for (y, z) in bp], smooth=True); uvbox(bk, 0.45)
    out.append(I(dbl(bk), 'tartan'))
    for sx in (-1, 1):
        out.append(I(cbox(0.2, 0.9, 0.42, 0.05, (sx * (w / 2 - 0.1), 0, 0.5)), L, col=c, atlas='A'))
        arm = cyl(0.13, 0.9, 14).tf(Rx(D(90)), (sx * (w / 2 - 0.1), 0.45, 0.72))
        out.append(I(arm, L, col=c, atlas='A'))
        for (lx, ly) in ((sx * (w / 2 - 0.12), -0.36), (sx * (w / 2 - 0.12), 0.36)): out.append(I(leg(0.14, 0.04).tf(None, (lx, ly, 0)), 'oak', col=DARKOAK))
    # throw pillows + blanket over the right arm
    out.append(I(pillow(0.44, 0.14, 0.44, 5.0, 16, 8).tf(Rz(D(-25)) @ Rx(D(-18)), (-w / 2 + 0.42, 0.12, 0.78)), 'velvet'))
    out.append(I(pillow(0.42, 0.13, 0.42, 5.0, 16, 8).tf(Rz(D(20)) @ Rx(D(-20)), (w / 2 - 0.46, 0.14, 0.77)), 'tartan'))
    return out

def blanket_over(cx, cz, r, y0, y1, drop_in=0.35, drop_out=0.5):
    """strip draped over a cylinder (axis along y) centred (cx,cz)"""
    pts = [(cx - r - 0.012, cz - drop_in)] + [(cx + (r + 0.014) * math.cos(a), cz + (r + 0.014) * math.sin(a)) for a in np.linspace(math.pi, 0, 9)] + [(cx + r + 0.012, cz - drop_out)]
    m = strip([(x, y0, z) for (x, z) in pts], [(x, y1, z) for (x, z) in pts], smooth=True)
    return dbl(m)

def armchair():
    out = []; V = 'velvet'; c = (0.5, 0.42, 0.42)
    out.append(I(cbox(0.8, 0.8, 0.24, 0.04, (0, 0, 0.26)), V, col=c, atlas='A'))
    out.append(I(pillow(0.6, 0.64, 0.19, 4.5, 18, 8, (0, -0.06, 0.47)), V, col=c, atlas='A'))
    out.append(I(cbox(0.8, 0.17, 0.98, 0.07).tf(Rx(D(-9)), (0, 0.34, 0.82)), V, col=c, atlas='A'))
    out.append(I(pillow(0.58, 0.16, 0.6, 4.0, 18, 8).tf(Rx(D(-11)), (0, 0.25, 0.83)), V, col=c, atlas='A'))
    for sx in (-1, 1):
        out.append(I(cbox(0.16, 0.74, 0.36, 0.045, (sx * 0.32, 0.0, 0.5)), V, col=c, atlas='A'))
        out.append(I(cyl(0.105, 0.74, 12).tf(Rx(D(90)), (sx * 0.33, 0.37, 0.69)), V, col=c, atlas='A'))
        out.append(I(cbox(0.1, 0.34, 0.6, 0.045).tf(Rz(D(sx * -14)) @ Rx(D(-9)), (sx * 0.36, 0.24, 1.02)), V, col=c, atlas='A'))   # wing
        for ly in (-0.32, 0.32): out.append(I(leg(0.15, 0.04).tf(None, (sx * 0.33, ly, 0)), 'oak', col=DARKOAK))
    return out

def table(w, d, h, top=0.045, legr=0.04, shelf=None, round_legs=True):
    out = []
    m = cbox(w, d, top, 0.012, (0, 0, h - top / 2)); uvbox(m, 1.0, 0); out.append(I(m, 'oak', atlas='A'))
    m = cbox(w - 0.12, d - 0.12, 0.08, 0.008, (0, 0, h - top - 0.04)); uvbox(m, 1.0, 0); out.append(I(m, 'oak', col=(0.85, 0.8, 0.78), atlas='A'))
    for sx in (-1, 1):
        for sy in (-1, 1):
            if round_legs: out.append(I(leg(h - top, legr).tf(None, (sx * (w / 2 - 0.08), sy * (d / 2 - 0.08), 0)), 'oak', atlas='A'))
            else:
                m = cbox(legr * 1.8, legr * 1.8, h - top, 0.008, (sx * (w / 2 - 0.07), sy * (d / 2 - 0.07), (h - top) / 2)); uvbox(m, 1.0, 2); out.append(I(m, 'oak', atlas='A'))
    if shelf:
        m = cbox(w - 0.16, d - 0.16, 0.03, 0.008, (0, 0, shelf)); uvbox(m, 1.0, 0); out.append(I(m, 'oak', atlas='A'))
    return out

def round_table(r=0.28, h=0.6):
    out = [I(lathe([[(r * 0.75, 0), (r * 0.78, 0.03), (0.05, 0.07), (0.035, 0.2), (0.055, h * 0.55), (0.035, h - 0.08), (0.1, h - 0.035)], [(r, h - 0.035), (r, h)]], 16), 'oak', atlas='A')]
    out.append(I(cyl(r, 0.035, 20, z=h - 0.035), 'oak', atlas='A'))
    return out

def chair(scarf=False):
    out = []
    m = cbox(0.44, 0.44, 0.04, 0.01, (0, 0, 0.45)); uvbox(m, 1.0, 0); out.append(I(m, 'oak'))
    out.append(I(pillow(0.4, 0.4, 0.07, 4.0, 14, 6, (0, 0, 0.495)), 'velvet'))
    for sx in (-1, 1):
        out.append(I(leg(0.43, 0.026).tf(None, (sx * 0.18, -0.18, 0)), 'oak'))
        m = cbox(0.045, 0.045, 1.0, 0.008).tf(Rx(D(-6)), (sx * 0.19, 0.2, 0.5)); uvbox(m, 1.0, 2); out.append(I(m, 'oak'))
    for z in (0.72, 0.9):
        m = cbox(0.36, 0.03, 0.1, 0.008).tf(Rx(D(-6)), (0, 0.2 + (z - 0.5) * 0.105, z)); uvbox(m, 1.0, 0); out.append(I(m, 'oak'))
    if scarf:
        path = [(0.185, 0.5)] + [(0.2, z) for z in np.linspace(0.6, 0.96, 4)] + [(0.262 + 0.035 * math.cos(a), 0.985 + 0.035 * math.sin(a)) for a in np.linspace(math.pi, 0, 5)] + [(0.31, z) for z in np.linspace(0.93, 0.42, 6)]
        sc_ = strip([(0.02, y, z) for (y, z) in path], [(0.15, y, z) for (y, z) in path], smooth=False)
        sc_.fc = np.array([(0.1, 0.3, 0.17) if (i // 2) % 2 == 0 else (0.62, 0.3, 0.08) for i in range(len(sc_.f))], float)
        out.append(I(dbl(sc_), 'plain'))
    return out

def candlestick(h=0.2, lit=True):
    out = [I(lathe([(0.05, 0), (0.05, 0.01), (0.015, 0.03), (0.011, h * 0.5), (0.02, h * 0.6), (0.011, h * 0.75), (0.032, h), (0.032, h + 0.008)], 10), 'metal', col=BRASS)]
    out.append(I(cyl(0.011, 0.14, 8, z=h + 0.008), 'plain', col=WAX))
    return out, (0, 0, h + 0.008 + 0.14 + 0.03)

# ================================================================ glassware / candy / potions
def jar(r, h, n=14, lid=True, lidcol=BRASS):
    out = [I(lathe([(r * 0.9, 0.0), (r, 0.015), (r, h * 0.82), (r * 0.72, h * 0.93), (r * 0.72, h)], n), 'glass', col=(0.75, 0.9, 0.85), bake=False)]
    out.append(I(cyl(r * 0.9, 0.006, n), 'plain', col=(0.3, 0.33, 0.32)))
    if lid:
        out.append(I(lathe([[(r * 0.78, h), (r * 0.78, h + 0.012)], [(r * 0.78, h + 0.012), (0.012, h + 0.02), (0.016, h + 0.045), (0.0, h + 0.05)]], n), 'metal', col=lidcol))
    return out
def candies(r, h, cols, k=30, size=0.014, shape='ball'):
    ms = []
    for i in range(k):
        a = rnd.uniform(0, 2 * math.pi); rr = (r - size * 1.2) * math.sqrt(rnd.random()); z = size + (h - 2 * size) * (i / k) ** 1.0 * rnd.uniform(0.85, 1)
        c = cols[rnd.randrange(len(cols))]
        if shape == 'ball': m = sphere(size, 6, 4, c=(rr * math.cos(a), rr * math.sin(a), z)).color(c)
        elif shape == 'humbug':
            m = sphere(size, 8, 4, sc=(1.5, 0.9, 0.9)); m.fc = np.array([c if (fi % 8) % 2 == 0 else (0.9, 0.88, 0.8) for fi in range(len(m.f))], float)
            m = m.tf(Rz(rnd.uniform(0, 6.3)) @ Rx(rnd.uniform(0, 6.3)), (rr * math.cos(a), rr * math.sin(a), z))
        else:
            m = cbox(size * 2.2, size * 1.3, size * 1.1, size * 0.25).tf(Rz(rnd.uniform(0, 6.3)) @ Rx(rnd.uniform(-0.6, 0.6)), (rr * math.cos(a), rr * math.sin(a), z)).color(c)
        ms.append(m)
    j = join(ms); j.smooth = True
    return [I(j, 'plain')]
def lollipop(col1, col2, h=0.16, r=0.032):
    ms = [cyl(0.0035, h, 5).color((0.85, 0.82, 0.75))]
    n = 16; V = [(0, -0.006, h + r * 0.8), (0, 0.006, h + r * 0.8)]; F = []; fc = []
    for j in range(n): a = 2 * math.pi * j / n; V += [(r * math.cos(a), -0.006, h + r * 0.8 + r * math.sin(a)), (r * math.cos(a), 0.006, h + r * 0.8 + r * math.sin(a))]
    for j in range(n):
        a, b = 2 + 2 * j, 2 + 2 * ((j + 1) % n); c = col1 if j % 2 == 0 else col2
        F += [[0, b, a], [1, a + 1, b + 1], [a, b, b + 1, a + 1]]; fc += [c, c, c]
    d = Mesh(V, F, False, None, np.array(fc, float)); orient_out(d, (0, 0, h + r * 0.8)); ms.append(d)
    return join(ms)
def candy_cane(col=(0.75, 0.06, 0.06)):
    path = [(0, 0, 0), (0, 0, 0.05), (0, 0, 0.1)] + [(0.022 - 0.022 * math.cos(a), 0, 0.1 + 0.022 * math.sin(a)) for a in np.linspace(0.3, math.pi * 1.05, 7)]
    m = sweep(path, 0.006, 6); m.fc = np.array([col if (i // 6) % 2 == 0 else (0.92, 0.9, 0.86) for i in range(len(m.f))], float); return m
def candy_set():
    """on a tray, origin at tray centre on the table top"""
    out = []
    tray = lathe([[(0.0, 0.0), (0.2, 0.0), (0.215, 0.022)], [(0.215, 0.022), (0.2, 0.008), (0.0, 0.008)]], 24)
    out.append(I(tray.tf(None, (0, 0, 0)).tf(sc=(1.35, 1.0, 1.0)), 'metal', col=(0.5, 0.5, 0.52)))
    R1 = (0.72, 0.08, 0.1); Y = (0.85, 0.65, 0.1); G = (0.2, 0.55, 0.2); O = (0.85, 0.35, 0.05); Pk = (0.85, 0.4, 0.5); Pu = (0.35, 0.15, 0.5); Wt = (0.9, 0.88, 0.8); Br = (0.25, 0.12, 0.05)
    out += at(jar(0.055, 0.17) + candies(0.05, 0.12, [R1, Wt, G], 34, 0.013, 'humbug'), -0.15, 0.03, 0.008)
    out += at(jar(0.048, 0.21) + candies(0.043, 0.15, [Y, O, Pk], 40, 0.011, 'ball'), 0.0, 0.05, 0.008)
    out += at(jar(0.06, 0.14) + candies(0.054, 0.09, [Br, (0.5, 0.3, 0.12), (0.7, 0.55, 0.3)], 26, 0.012, 'toffee'), 0.16, 0.02, 0.008)
    # lollipop stand
    st = cbox(0.16, 0.05, 0.035, 0.008, (0.02, -0.11, 0.008 + 0.0175)); uvbox(st, 1.0, 0); out.append(I(st, 'oak'))
    lol = []
    for k, (c1, c2) in enumerate([(R1, Wt), (G, Y), (Pu, Pk), (O, Wt), (Pk, Wt)]):
        lol.append(lollipop(c1, c2, rnd.uniform(0.11, 0.15)).tf(Rz(D(rnd.uniform(-25, 25))) @ Rx(D(rnd.uniform(-8, 8))), (0.02 - 0.06 + k * 0.03, -0.11, 0.04)))
    out.append(I(join(lol), 'plain'))
    # striped paper bag with sweets
    bag = lathe([(0.03, 0), (0.042, 0.02), (0.048, 0.09), (0.052, 0.1)], 8, smooth=False); bag.fc = np.array([(0.85, 0.3, 0.35) if (i % 8) % 2 == 0 else Wt for i in range(len(bag.f))], float)
    out.append(I(dbl(bag).tf(Rz(0.3), (-0.2, -0.09, 0.008)), 'plain'))
    out += at(candies(0.045, 0.09, [Pk, Wt, Pu, Y], 16, 0.012, 'ball'), -0.2, -0.09, 0.02)
    canes = [candy_cane().tf(Rx(D(90)) @ Rz(D(rnd.uniform(-20, 20))), (0.15 + k * 0.022, -0.06 - k * 0.012, 0.015)) for k in range(3)]
    out.append(I(join(canes), 'plain'))
    loose = [sphere(0.012, 6, 4, sc=(1.4, 1, 0.8), c=(rnd.uniform(-0.08, 0.1), rnd.uniform(-0.17, -0.14) + 0.01, 0.018)).color(c) for c in (R1, Y, G, Pu)]
    out.append(I(join(loose), 'plain'))
    return out

def flask(kind, liquid, level=0.6, s=1.0):
    if kind == 'round': prof = [(0.012, 0), (0.05, 0.02), (0.058, 0.06), (0.045, 0.1), (0.014, 0.125), (0.014, 0.19), (0.019, 0.195)]
    elif kind == 'cone': prof = [(0.055, 0), (0.058, 0.01), (0.016, 0.13), (0.016, 0.17), (0.02, 0.175)]
    elif kind == 'tall': prof = [(0.028, 0), (0.03, 0.01), (0.03, 0.16), (0.012, 0.19), (0.012, 0.23), (0.016, 0.235)]
    elif kind == 'vial': prof = [(0.012, 0), (0.013, 0.005), (0.013, 0.08), (0.008, 0.09), (0.008, 0.1)]
    else: prof = [(0.035, 0), (0.04, 0.01), (0.042, 0.08), (0.02, 0.1), (0.02, 0.12), (0.026, 0.125)]   # squat bottle
    prof = [(r * s, z * s) for (r, z) in prof]
    out = [I(lathe(prof, 12), 'glass', col=(0.8, 0.92, 0.9), bake=False)]
    top = prof[-1][1]; zl = top * level
    lp = [(0.0, 0.004 * s)]
    for (r, z) in prof:
        if z <= zl: lp.append((max(r - 0.004 * s, 0.001), max(z, 0.004 * s)))
    # interpolate radius at zl
    for k in range(len(prof) - 1):
        if prof[k][1] <= zl <= prof[k + 1][1]:
            t = (zl - prof[k][1]) / (prof[k + 1][1] - prof[k][1] + 1e-9); rr = prof[k][0] + t * (prof[k + 1][0] - prof[k][0]); lp.append((max(rr - 0.004 * s, 0.001), zl)); break
    lp.append((0.0, zl))
    out.append(I(lathe(lp, 12), 'liquid', col=liquid, bake=False))
    out.append(I(cyl(0.011 * s if kind != 'vial' else 0.007 * s, 0.02 * s, 8, z=top - 0.006 * s), 'plain', col=(0.45, 0.3, 0.16)))   # cork
    return out

def potion_bench():
    out = table(1.6, 0.65, 0.86, top=0.05, legr=0.05, shelf=0.22, round_legs=False)
    z = 0.86
    # cauldron on a tripod with a burner
    cx, cy = -0.38, -0.05
    caul = lathe([[(0.03, z + 0.13), (0.11, z + 0.14), (0.165, z + 0.2), (0.175, z + 0.28), (0.15, z + 0.36), (0.165, z + 0.375)], [(0.165, z + 0.375), (0.14, z + 0.36), (0.16, z + 0.28), (0.15, z + 0.2), (0.1, z + 0.155), (0.0, z + 0.15)]], 18)
    out.append(I(caul.tf(None, (cx, cy, 0)), 'plain', col=(0.035, 0.035, 0.04)))
    for k in range(3):
        a = k * 2 * math.pi / 3 + 0.5
        out.append(I(sweep([(cx + 0.17 * math.cos(a), cy + 0.17 * math.sin(a), z), (cx + 0.12 * math.cos(a), cy + 0.12 * math.sin(a), z + 0.19)], 0.008, 5), 'plain', col=IRON))
    out.append(I(lathe([(0.04, z), (0.045, z + 0.03), (0.02, z + 0.04), (0.012, z + 0.06)], 10).tf(None, (cx, cy, 0)), 'metal', col=BRASS))
    surf = cyl(0.15, 0.004, 18, z=z + 0.325).tf(None, (cx, cy, 0)); uvplanar(surf, (1, 0, 0), (0, 1, 0), (cx - 0.15, cy - 0.15, 0), 0.3, 0.3)
    out.append(I(surf, 'potion', bake=False))
    META['potion'] = {'p': three(wpos(5, cx, -cy, z + 0.33)), 'r': 0.15, 'burner': three(wpos(5, cx, -cy, z + 0.09))}
    ladle = sweep([(cx + 0.08, cy + 0.02, z + 0.3), (cx + 0.17, cy + 0.1, z + 0.44), (cx + 0.2, cy + 0.13, z + 0.56)], 0.006, 5)
    out.append(I(ladle, 'metal', col=BRASS))
    # glassware
    out += at(flask('round', (0.7, 0.1, 0.5), 0.5, 1.3), 0.05, 0.1, z + 0.045)
    out.append(I(lathe([(0.05, z), (0.05, z + 0.008), (0.012, z + 0.02), (0.012, z + 0.045), (0.04, z + 0.05)], 10).tf(None, (0.05, 0.1, 0)), 'metal', col=BRASS))
    out += at(flask('cone', (0.1, 0.5, 0.9), 0.45, 1.2), 0.3, -0.08, z)
    out += at(flask('tall', (0.9, 0.55, 0.05), 0.7), 0.5, 0.14, z)
    out += at(flask('squat', (0.2, 0.8, 0.3), 0.6), 0.66, -0.02, z)
    rack = cbox(0.3, 0.07, 0.06, 0.006, (0.3, 0.2, z + 0.03)); uvbox(rack, 1.0, 0); out.append(I(rack, 'oak'))
    for k, c in enumerate([(0.9, 0.2, 0.2), (0.3, 0.2, 0.9), (0.9, 0.85, 0.2), (0.2, 0.9, 0.8), (0.9, 0.4, 0.8)]):
        out += at(flask('vial', c, 0.7, 1.2), 0.3 - 0.11 + k * 0.055, 0.2, z + 0.05)
    # mortar & pestle, scales, open book
    out.append(I(lathe([[(0.03, z), (0.055, z + 0.02), (0.07, z + 0.07)], [(0.07, z + 0.07), (0.055, z + 0.065), (0.04, z + 0.03), (0.0, z + 0.025)]], 12).tf(None, (-0.05, -0.2, 0)), 'trim'))
    out.append(I(sweep([(-0.05, -0.2, z + 0.04), (0.0, -0.16, z + 0.12)], [0.014, 0.008], 6), 'trim'))
    sx_, sy_ = 0.62, -0.2
    out.append(I(lathe([(0.05, z), (0.05, z + 0.012), (0.01, z + 0.03), (0.008, z + 0.24), (0.014, z + 0.25)], 8).tf(None, (sx_, sy_, 0)), 'metal', col=BRASS))
    out.append(I(sweep([(sx_ - 0.13, sy_, z + 0.225), (sx_ + 0.13, sy_, z + 0.235)], 0.005, 5), 'metal', col=BRASS))
    for sg, dz in ((-1, 0.0), (1, 0.01)):
        px = sx_ + sg * 0.13; pz = z + 0.225 + (0.01 if sg > 0 else 0)
        out.append(I(lathe([[(0.0, pz - 0.15), (0.05, pz - 0.14), (0.055, pz - 0.13)], [(0.055, pz - 0.13), (0.045, pz - 0.135), (0.0, pz - 0.143)]], 10).tf(None, (px, sy_, 0)), 'metal', col=BRASS))
        for a in (0, 2.1, 4.2): out.append(I(sweep([(px, sy_, pz), (px + 0.05 * math.cos(a), sy_ + 0.05 * math.sin(a), pz - 0.132)], 0.0018, 3, caps=False), 'metal', col=BRASS))
    ob = []
    for sg in (-1, 1):
        pg = cbox(0.16, 0.22, 0.025, 0.004).tf(Ry(D(sg * 8)), (sg * 0.082, 0, 0.022)); pg.fc = np.tile(np.array([0.78, 0.7, 0.52]), (len(pg.f), 1)); ob.append(pg)
    cov = cbox(0.35, 0.24, 0.008, 0.002, (0, 0, 0.004)).color((0.2, 0.06, 0.05)); ob.append(cov)
    out.append(I(join(ob).tf(Rz(D(-14)), (-0.2, -0.22, z)).tf(None, (0.15, 0.0, 0)), 'plain'))
    # things on the lower shelf
    out += at(bookstack(3, 0.24, 0.18), -0.45, 0, 0.235, 20)
    out.append(I(lathe([(0.09, 0.235), (0.13, 0.3), (0.13, 0.42), (0.1, 0.46), (0.11, 0.48)], 12).tf(None, (0.3, 0.02, 0)), 'plain', col=(0.33, 0.2, 0.12)))
    cs, fp = candlestick(0.1); out += at(cs, -0.7, 0.2, z)
    return out, (-0.7 + fp[0], 0.2 + fp[1], z + fp[2])

def potion_shelf():
    out = []
    m = cbox(1.5, 0.2, 0.035, 0.008, (0, -0.1, 0)); uvbox(m, 1.0, 0); out.append(I(m, 'oak'))
    for sx in (-0.6, 0.6):
        b = prism([(0, 0), (0, -0.18), (0.03, -0.18)], 0, 0.03); b = b.tf(Rz(D(90)), (sx, 0, 0)); b = Mesh(b.v[:, [0, 2, 1]] * (1, 1, 1), [f[::-1] for f in b.f])
        b.v = np.stack([b.v[:, 0], -np.abs(b.v[:, 1]) * 0 + b.v[:, 1], b.v[:, 2]], 1)
        br = cbox(0.03, 0.16, 0.03, 0.004, (sx, -0.08, -0.03)); out.append(I(br, 'oak', grain=1))
        out.append(I(cbox(0.03, 0.03, 0.16, 0.004, (sx, -0.015, -0.09)), 'oak', grain=2))
    kinds = ['squat', 'tall', 'round', 'cone', 'squat', 'tall', 'vial', 'round', 'squat']
    cols = [(0.6, 0.1, 0.1), (0.15, 0.6, 0.25), (0.5, 0.25, 0.75), (0.85, 0.6, 0.1), (0.1, 0.4, 0.8), (0.85, 0.3, 0.55), (0.2, 0.85, 0.75), (0.8, 0.8, 0.2), (0.4, 0.2, 0.1)]
    x = -0.66
    for k, (kd, c) in enumerate(zip(kinds, cols)):
        out += at(flask(kd, c, rnd.uniform(0.4, 0.8), rnd.uniform(0.9, 1.1)), x, -0.1 + rnd.uniform(-0.02, 0.02), 0.0175); x += 0.165
    return out

# ================================================================ misc props
def painting(w, h, mat, fw=0.075):
    out = []
    cv = face_xz([(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)], -0.02)
    uvplanar(cv, (1, 0, 0), (0, 0, 1), (-w / 2, 0, -h / 2), w, h)
    out.append(I(cv, mat, atlas='A'))
    for (sx, sy, cx, cz) in [(w + 2 * fw, fw, 0, h / 2 + fw / 2), (w + 2 * fw, fw, 0, -h / 2 - fw / 2), (fw, h, -w / 2 - fw / 2, 0), (fw, h, w / 2 + fw / 2, 0)]:
        out.append(I(cbox(sx, 0.05, sy, 0.016, (cx, -0.03, cz)), 'metal', col=GOLD))
        out.append(I(cbox(sx - (0.05 if sx > sy else 0.045), 0.02, sy - (0.045 if sx > sy else 0.0), 0.006, (cx, -0.06, cz)), 'metal', col=(0.55, 0.36, 0.1)))
    return out

def sconce():
    out = [I(cbox(0.09, 0.02, 0.22, 0.006, (0, -0.01, 0)), 'plain', col=IRON)]
    out.append(I(sweep([(0, -0.02, -0.06), (0, -0.1, -0.09), (0, -0.17, -0.06), (0, -0.19, 0.0)], 0.011, 6), 'plain', col=IRON))
    out.append(I(lathe([(0.012, 0.0), (0.05, 0.012), (0.055, 0.03)], 10).tf(None, (0, -0.19, 0)), 'plain', col=IRON))
    out.append(I(cyl(0.017, 0.15, 8, z=0.01).tf(None, (0, -0.19, 0)), 'plain', col=WAX))
    return out, (0, 0.19, 0.2)

def chandelier(z=3.75, R=0.95):
    out = []; fl = []
    ring = lathe([[(R - 0.02, z), (R + 0.02, z), (R + 0.02, z + 0.07), (R - 0.02, z + 0.07), (R - 0.02, z)]], 32, smooth=False)
    out.append(I(ring, 'plain', col=IRON))
    hub = lathe([(0.0, z + 1.05), (0.06, z + 1.08), (0.08, z + 1.15), (0.03, z + 1.22), (0.02, z + 1.3)], 8); out.append(I(hub, 'plain', col=IRON))
    out.append(I(cyl(0.012, APEX - 1.25 - (z + 1.3), 5, z=z + 1.3), 'plain', col=IRON))
    for k in range(8):
        a = k * math.pi / 4 + math.pi / 8; x, y = R * math.cos(a), R * math.sin(a)
        if k % 2 == 0: out.append(I(sweep([(x, y, z + 0.07), (0.06 * math.cos(a), 0.06 * math.sin(a), z + 1.1)], 0.008, 4, caps=False), 'plain', col=IRON))
        xo, yo = (R + 0.1) * math.cos(a), (R + 0.1) * math.sin(a)
        out.append(I(sweep([(x, y, z + 0.035), (xo, yo, z + 0.0), (xo, yo, z + 0.06)], 0.009, 5), 'plain', col=IRON))
        out.append(I(lathe([(0.01, z + 0.06), (0.045, z + 0.07), (0.05, z + 0.085)], 8).tf(None, (xo, yo, 0)), 'plain', col=IRON))
        out.append(I(cyl(0.016, 0.14, 7, z=z + 0.07).tf(None, (xo, yo, 0)), 'plain', col=WAX))
        fl.append((xo, yo, z + 0.25))
    for k in range(4):
        a = k * math.pi / 2
        out.append(I(sweep([((R - 0.0) * math.cos(a), R * math.sin(a), z + 0.035), (0, 0, z + 0.035)], 0.009, 4, caps=False), 'plain', col=IRON))
    return out, fl

def gramophone():
    out = []
    m = cbox(0.34, 0.34, 0.15, 0.012, (0, 0, 0.075)); uvbox(m, 1.0, 0); out.append(I(m, 'oak', col=(0.9, 0.75, 0.7)))
    out.append(I(cyl(0.135, 0.012, 20, z=0.15), 'plain', col=(0.25, 0.2, 0.15)))
    rec = cyl(0.125, 0.006, 24, z=0.164); rec.fc = np.tile(np.array([0.02, 0.02, 0.022]), (len(rec.f), 1))
    lab = cyl(0.04, 0.002, 12, z=0.17).color((0.6, 0.3, 0.1)); spind = cyl(0.004, 0.012, 5, z=0.17).color(BRASS)
    tick = box(0.02, 0.006, 0.0025, (0.025, 0, 0.1712)).color((0.9, 0.85, 0.7))
    out.append(I(join([rec, lab, spind, tick]), 'plain', node='record', bake=False))
    # tone arm + horn
    out.append(I(sweep([(0.15, 0.13, 0.15), (0.15, 0.13, 0.22), (0.06, 0.03, 0.2), (0.05, 0.0, 0.178)], 0.008, 6), 'metal', col=BRASS))
    path = [(0.15, 0.13, 0.22), (0.15, 0.14, 0.32), (0.14, 0.13, 0.42), (0.1, 0.06, 0.52), (0.04, -0.06, 0.6), (-0.03, -0.2, 0.66), (-0.09, -0.34, 0.7)]
    rad = [0.014, 0.016, 0.022, 0.04, 0.085, 0.16, 0.23]
    horn = sweep(path, rad, 16, caps=False); out.append(I(dbl(horn), 'metal', col=BRASS))
    out.append(I(sweep([(0.17, -0.05, 0.08), (0.22, -0.05, 0.08), (0.22, -0.05, 0.13), (0.25, -0.05, 0.13)], 0.006, 5), 'metal', col=BRASS))
    return out, (-0.09, -0.34, 0.7)

def globe():
    out = [I(lathe([(0.2, 0), (0.2, 0.03), (0.04, 0.07), (0.03, 0.55), (0.05, 0.6)], 12), 'oak')]
    s = sphere(0.24, 20, 12, c=(0, 0, 0.9));
    r = np.random.RandomState(3); fc = []
    for i, f in enumerate(s.f):
        c = s.v[f].mean(0) - (0, 0, 0.9); n1 = math.sin(c[0] * 9 + 1) * math.sin(c[1] * 8 + 2) + math.sin(c[2] * 11) * 0.7 + math.sin(c[0] * 21 + c[1] * 17) * 0.3
        fc.append((0.42, 0.36, 0.2) if n1 > 0.25 else (0.10, 0.2, 0.3))
    s.fc = np.array(fc, float); s = s.tf(Rx(D(23)) , None); s.v += (0, 0.35, 0.07)
    out.append(I(s, 'plain'))
    ring = [(0.265 * math.cos(a), 0, 0.9 + 0.265 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 25)[:-1]]
    out.append(I(sweep(ring, 0.009, 5, closed=True), 'metal', col=BRASS))
    out.append(I(cyl(0.012, 0.06, 6, z=0.6), 'metal', col=BRASS))
    return out

def telescope():
    out = []
    apexp = np.array([0, 0, 1.25])
    for k in range(3):
        a = k * 2 * math.pi / 3 + 0.4; out.append(I(sweep([(0.42 * math.cos(a), 0.42 * math.sin(a), 0), tuple(apexp)], [0.018, 0.014], 6), 'oak'))
    out.append(I(sphere(0.045, 8, 6, c=tuple(apexp + (0, 0, 0.02))), 'metal', col=BRASS))
    d = np.array([0, 1.0, 0.34]); d /= np.linalg.norm(d); p0 = apexp + (0, 0, 0.09) - d * 0.45
    pts = [p0 + d * t for t in (0, 0.05, 0.05, 0.42, 0.42, 0.8, 0.8, 0.95)]; rad = [0.022, 0.022, 0.03, 0.03, 0.038, 0.038, 0.048, 0.05]
    out.append(I(sweep(pts, rad, 12), 'metal', col=BRASS))
    return out

def broom():
    out = []
    path = [(0, 0, 0.42), (0.01, 0.0, 0.8), (-0.012, 0.0, 1.2), (0.006, 0, 1.6), (0, 0, 1.78)]
    h = sweep(path, [0.02, 0.019, 0.018, 0.017, 0.016], 8); uvbox(h, 0.6, 2); out.append(I(h, 'oak', col=(1.1, 0.95, 0.8)))
    tw = []
    for k in range(90):
        a = rnd.uniform(0, 2 * math.pi); r0 = rnd.uniform(0.0, 0.035); r1 = rnd.uniform(0.03, 0.1); bend = rnd.uniform(0.6, 1.0)
        p = [(r0 * math.cos(a), r0 * math.sin(a), 0.5), ((r0 + (r1 - r0) * 0.7) * math.cos(a), (r0 + (r1 - r0) * 0.7) * math.sin(a), 0.3), (r1 * math.cos(a + 0.2) * bend, r1 * math.sin(a + 0.2) * bend, rnd.uniform(0.0, 0.06))]
        t = sweep(p, [0.008, 0.007, 0.003], 4, caps=False); t.fc = np.tile(np.array([0.36, 0.25, 0.12]) * rnd.uniform(0.7, 1.15), (len(t.f), 1)); tw.append(t)
    out.append(I(join(tw), 'plain'))
    out.append(I(lathe([(0.045, 0.4), (0.05, 0.42), (0.05, 0.47), (0.04, 0.5)], 10), 'plain', col=(0.5, 0.42, 0.28)))
    return out

def chest():
    out = []
    m = cbox(0.95, 0.5, 0.36, 0.012, (0, 0, 0.18)); uvbox(m, 1.0, 0); out.append(I(m, 'oak', atlas='A'))
    lid = [(-0.25, 0.36)] + [(0.25 * math.cos(a), 0.36 + 0.16 * math.sin(a)) for a in np.linspace(math.pi, 0, 9)][1:-1] + [(0.25, 0.36)]
    l = prism(lid, -0.475, 0.475).tf(Rz(D(90))); uvbox(l, 1.0, 0); out.append(I(l, 'oak', atlas='A'))
    for x in (-0.33, 0.33):
        b = prism([(-0.26, 0.0), (0.26, 0.0)] + [(0.26 * math.cos(a), 0.36 + 0.17 * math.sin(a)) for a in np.linspace(0, math.pi, 9)], -0.03, 0.03).tf(Rz(D(90)), (x, 0, 0))
        out.append(I(b, 'plain', col=IRON))
    out.append(I(cbox(0.08, 0.02, 0.1, 0.004, (0, -0.262, 0.34)), 'metal', col=BRASS))
    return out

def ladder(h=3.3, lean=13):
    out = []
    for sx in (-1, 1):
        m = cbox(0.045, 0.07, h + 0.1, 0.008, (sx * 0.22, 0, (h + 0.1) / 2)); uvbox(m, 1.0, 2); out.append(I(m, 'oak', col=(1.15, 1.0, 0.9)))
    for k in range(10):
        r = cyl(0.016, 0.44, 6).tf(Ry(D(90)), (-0.22, 0, 0.28 + k * 0.3)); uvbox(r, 0.5, 0); out.append(I(r, 'oak', col=(1.15, 1.0, 0.9)))
    return X(out, Rx(D(-lean)))

CATS = 1.18
def cat():
    out = []; F = 'fur'
    body = sphere(1, 18, 10, (0.225, 0.165, 0.105)); body.v[:, 2] = np.maximum(body.v[:, 2], -0.085) + 0.085
    out.append(I(body, F, node='cat_body'))
    hip = sphere(1, 12, 8, (0.125, 0.115, 0.09), c=(-0.085, -0.02, 0.085)); out.append(I(hip, F, node='cat_body'))
    hc = np.array([0.185, -0.17, 0.082]); fdir = np.array([0.6, -0.8, 0.0]); perp = np.array([0.8, 0.6, 0.0])
    head = sphere(1, 14, 10, (0.082, 0.076, 0.068), c=tuple(hc)); out.append(I(head, F, node='cat_head'))
    muz = sphere(1, 10, 6, (0.038, 0.048, 0.03), c=tuple(hc + fdir * 0.058 + (0, 0, -0.022))); out.append(I(muz, 'plain', col=(0.78, 0.66, 0.5), node='cat_head'))
    out.append(I(sphere(0.009, 6, 4, c=tuple(hc + fdir * 0.094 + (0, 0, -0.012))), 'plain', col=(0.55, 0.28, 0.25), node='cat_head'))
    for sg in (-1, 1):
        e = sphere(1, 6, 4, (0.004, 0.015, 0.0035)).tf(Rz(math.atan2(fdir[1], fdir[0]))); e.v += hc + fdir * 0.073 + perp * sg * 0.031 + (0, 0, 0.012)
        out.append(I(e, 'plain', col=(0.07, 0.04, 0.02), node='cat_head'))
    for k, sg in enumerate((-1, 1)):
        base = hc + perp * sg * 0.048 + (0, 0, 0.048) - fdir * 0.012
        ear = lathe([(0.033, 0), (0.017, 0.032), (0.0, 0.062)], 6, smooth=False).tf(sc=(1, 0.5, 1)).tf(Rz(math.atan2(fdir[1], fdir[0]) + math.pi / 2) @ Rx(D(-8)), tuple(base))
        out.append(I(ear, F, col=(0.9, 0.8, 0.8), node='cat_ear%d' % k))
        META.setdefault('cat', {})['ear%d' % k] = tuple(base * CATS)
    tail = sweep([(-0.2, 0.02, 0.04), (-0.25, -0.08, 0.036), (-0.2, -0.19, 0.032), (-0.07, -0.25, 0.03), (0.07, -0.275, 0.03), (0.2, -0.288, 0.028), (0.3, -0.255, 0.026)], [0.034, 0.033, 0.031, 0.028, 0.025, 0.02, 0.012], 8)
    out.append(I(tail, F, node='cat_tail'))
    for sg in (-1, 1):
        pp = hc + fdir * 0.062 + perp * sg * 0.034; out.append(I(sphere(1, 8, 5, (0.034, 0.022, 0.018), c=(pp[0], pp[1], 0.018)).tf(Rz(0)), 'plain', col=(0.8, 0.68, 0.52), node='cat_body'))
    for it in out: it['m'] = it['m'].tf(sc=(CATS, CATS, CATS))
    return out

def lantern():
    out = []; c = (0.5, 0.33, 0.1)
    ms = [lathe([(0.0, 0.13), (0.03, 0.105), (0.06, 0.09), (0.062, 0.08)], 6, smooth=False).color(c), lathe([(0.055, -0.08), (0.06, -0.07), (0.06, -0.06)], 6, smooth=False).color(c), cyl(0.055, 0.006, 6, z=-0.082).color(c)]
    for k in range(6):
        a = k * math.pi / 3; ms.append(box(0.006, 0.006, 0.145, (0.057 * math.cos(a), 0.057 * math.sin(a), 0.01)).tf(None, None).color(c))
    ring = sweep([(0.022 * math.cos(a), 0, 0.15 + 0.022 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]], 0.004, 4, closed=True).color(c); ms.append(ring)
    out.append(I(join(ms), 'frame', bake=False))
    core = lathe([(0.0, -0.06), (0.05, -0.06), (0.052, 0.08), (0.0, 0.08)], 6, smooth=False); out.append(I(core, 'glow', bake=False))
    return out

PROF = {
    'p': [(0.016, 0), (0.016, 0.004), (0.011, 0.008), (0.006, 0.022), (0.008, 0.028), (0.004, 0.03), (0.0085, 0.037), (0.006, 0.044), (0.0, 0.046)],
    'r': [(0.017, 0), (0.017, 0.005), (0.012, 0.009), (0.0105, 0.035), (0.015, 0.039), (0.015, 0.05), (0.011, 0.05), (0.011, 0.045), (0.0, 0.045)],
    'b': [(0.017, 0), (0.017, 0.005), (0.011, 0.01), (0.006, 0.035), (0.011, 0.039), (0.006, 0.042), (0.0095, 0.052), (0.005, 0.063), (0.003, 0.066), (0.0, 0.068)],
    'q': [(0.018, 0), (0.018, 0.005), (0.012, 0.01), (0.0065, 0.045), (0.012, 0.05), (0.007, 0.053), (0.011, 0.068), (0.012, 0.072), (0.006, 0.073), (0.004, 0.078), (0.0, 0.08)],
    'k': [(0.018, 0), (0.018, 0.005), (0.012, 0.01), (0.007, 0.05), (0.012, 0.055), (0.007, 0.058), (0.0115, 0.074), (0.009, 0.078), (0.0, 0.079)],
    'n': [(0.017, 0), (0.017, 0.005), (0.012, 0.01), (0.009, 0.018), (0.011, 0.022), (0.0, 0.022)],
}
def piece(t, col, face=1):
    ms = [lathe(PROF[t], 10).color(col)]
    if t == 'k': ms += [box(0.004, 0.004, 0.016, (0, 0, 0.086)).color(col), box(0.012, 0.004, 0.004, (0, 0, 0.088)).color(col)]
    if t == 'n':
        hd = prism([(-0.011, 0.02), (0.011, 0.02), (0.012, 0.036), (0.004, 0.044), (0.016, 0.05), (0.014, 0.058), (0.002, 0.066), (-0.004, 0.072), (-0.012, 0.056), (-0.009, 0.036)], -0.005, 0.005).tf(Rz(D(90 * face)))
        ms.append(hd.color(col))
    return join(ms)

def chess_table():
    out = table(0.62, 0.62, 0.72, top=0.04, legr=0.032)
    s = 0.05; z = 0.72
    fr = cbox(8 * s + 0.05, 8 * s + 0.05, 0.016, 0.004, (0, 0, z + 0.008)); uvbox(fr, 1.0, 0); out.append(I(fr, 'oak', col=(0.7, 0.6, 0.55)))
    sq = []
    for f in range(8):
        for r in range(8):
            q = Mesh([((f - 4) * s, (r - 4) * s, z + 0.0165), ((f - 3) * s, (r - 4) * s, z + 0.0165), ((f - 3) * s, (r - 3) * s, z + 0.0165), ((f - 4) * s, (r - 3) * s, z + 0.0165)], [[0, 1, 2, 3]])
            sq.append(q.color((0.07, 0.05, 0.04) if (f + r) % 2 == 0 else (0.72, 0.62, 0.42)))
    out.append(I(join(sq), 'plain'))
    back = 'rnbqkbnr'; pieces = []; idx = 0
    for colr, (r_back, r_pawn, colv) in (('w', (0, 1, IVORY)), ('b', (7, 6, EBONY))):
        for f in range(8):
            for (t, r) in ((back[f], r_back), ('p', r_pawn)):
                m = piece(t, colv, 1 if colr == 'w' else -1); m.smooth = True
                out.append(I(m.tf(None, ((f - 3.5) * s, (r - 3.5) * s, z + 0.0165)), 'plain', node='chess', sub=idx))
                pieces.append({'i': idx, 't': t, 'c': colr, 'f': f, 'r': r}); idx += 1
    return out, pieces, s, z + 0.0165

def quill():
    """nib tip at origin, standing along +z"""
    sh = sweep([(0, 0, 0), (0, 0, 0.012), (0, 0, 0.26)], [0.0006, 0.0028, 0.0012], 5).color((0.85, 0.8, 0.7))
    L = [(0.0, 0.06)] + [(0.034 * math.sin(math.pi * t) ** 0.6 * (1 - 0.3 * t), 0.06 + 0.22 * t) for t in np.linspace(0.08, 1, 9)]
    Rr = [(-x * 0.7, z) for (x, z) in L[::-1]][:-1]
    v = face_xz(L + Rr, 0.0); v.fc = np.tile(np.array([0.82, 0.8, 0.76]), (len(v.f), 1))
    return join([sh, dbl(v)])

def desk_set():
    out = table(1.5, 0.72, 0.78, top=0.045, legr=0.04)
    m = cbox(0.5, 0.5, 0.1, 0.006, (0.4, -0.08, 0.68)); uvbox(m, 1.0, 0); out.append(I(m, 'oak', col=(0.85, 0.8, 0.78)))
    out.append(I(sphere(0.014, 6, 4, c=(0.4, -0.335, 0.68)), 'metal', col=BRASS))
    z = 0.78
    # parchment
    pw, ph = 0.3, 0.42; ang = D(-8); cx, cy = -0.12, -0.12
    R = Rz(ang)
    pm = Mesh([(-pw / 2, -ph / 2, 0), (pw / 2, -ph / 2, 0), (pw / 2, ph / 2, 0), (-pw / 2, ph / 2, 0)], [[0, 1, 2, 3]], uv=np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float)).tf(R, (cx, cy, z + 0.002))
    out.append(I(pm, 'parchment'))
    out.append(I(lathe([(0.03, z), (0.036, z + 0.005), (0.034, z + 0.04), (0.018, z + 0.05), (0.018, z + 0.06), (0.022, z + 0.062)], 10).tf(None, (0.22, 0.02, 0)), 'glass', col=(0.2, 0.25, 0.4), bake=False))
    out.append(I(cyl(0.028, 0.03, 10, z=z + 0.004).tf(None, (0.22, 0.02, 0)), 'plain', col=(0.01, 0.01, 0.03)))
    q = quill().tf(Rx(D(-38)) @ Ry(D(18)))
    nib = np.array([cx, cy, z + 0.004]) + R @ np.array([-0.08, 0.12, 0])
    out.append(I(q.tf(None, nib), 'plain', node='quill', bake=False))
    out[-1]['pivot'] = nib
    sc = [cyl(0.018, 0.3, 8).tf(Ry(D(90)) @ Rz(0), (0, 0, 0)).tf(Rz(D(a)), (x, y, z + 0.018 + dz)).color((0.72, 0.62, 0.42)) for (x, y, a, dz) in [(-0.62, 0.2, 10, 0), (-0.6, 0.15, -6, 0), (-0.62, 0.18, 4, 0.032)]]
    j = join(sc); j.smooth = True; out.append(I(j, 'plain'))
    out += at(bookstack(4, 0.24, 0.17), 0.52, 0.16, z, -12)
    cs, fp = candlestick(0.16); out += at(cs, -0.42, 0.22, z)
    out += at(jar(0.045, 0.19) + candies(0.04, 0.13, [(0.75, 0.1, 0.12), (0.9, 0.88, 0.8), (0.2, 0.5, 0.25)], 30, 0.011, 'ball'), 0.5, -0.2, z)
    meta = {'o': (cx, cy, z + 0.0035), 'R': R, 'w': pw, 'h': ph}
    return out, (-0.42 + fp[0], 0.22 + fp[1], z + fp[2]), meta, nib

# ================================================================ build everything
def build():
    emit(shell())
    # --- wall 0: fireplace
    fp, mantel_fl = fireplace(); emit(onwall(fp, 0))
    for p in mantel_fl: flame(wpos(0, p[0], p[1], p[2]), 1.0)
    META['fire'] = three(wpos(0, 0, 0.12, 0.42))
    META['blocks'].append([-1.75, 1.75, -5, -3.45]); META['blocks'].append([1.55, 2.5, -4.6, -3.6])
    # --- walls 1, 7: windows
    for i in (1, 7):
        ww, lf = window_wall(i); emit(onwall(ww, i))
        META.setdefault('windows', []).append({'c': three(wpos(i, 0, -0.62, 2.1)), 'n': three(wallR(i) @ np.array([0, 1, 0])), 't': three(wallR(i) @ np.array([1, 0, 0])), 'sill': 0.62, 'w': 1.5, 'top': 3.6, 'spr': 2.45})
    # --- wall 2: tall bookcase + ladder
    emit(onwall(plain_wall(2) + wainscot(2, [(-1.8, 1.8)]), 2))
    bc = onwall(bookcase(3.5, 3.35, 0.36, 9, 3, 0.9), 2, 0, 0.02); emit(bc); block(bc, 0.15)
    ld = onwall(ladder(3.2, 13), 2, 0.95, 1.12); emit(ld); block(ld, 0.1)
    # --- wall 3: desk + two paintings + sconces
    emit(onwall(plain_wall(3) + wainscot(3), 3))
    dk, dfl, parch, nib = desk_set(); dko = onwall(dk, 3, 0, 0.5 + 0.02)
    for it in dko:
        if it['node'] == 'quill': it['pivot'] = wpos(3, nib[0], 0.52 - nib[1], nib[2])
    emit(dko); block(dko, 0.1)
    flame(wpos(3, dfl[0], 0.52 - dfl[1], dfl[2]), 1.0)
    Rw = wallR(3)
    o = wpos(3, parch['o'][0], 0.52 - parch['o'][1], parch['o'][2]); Rp = Rw @ parch['R']
    META['parch'] = {'o': three(o), 'u': three(Rp @ np.array([1, 0, 0])), 'v': three(Rp @ np.array([0, 1, 0])), 'w': parch['w'], 'h': parch['h']}
    META['quill'] = three(wpos(3, nib[0], 0.52 - nib[1], nib[2]))
    for it in dko:
        if it['node'] == 'quill': it['pivot'] = wpos(3, nib[0], 0.52 - nib[1], nib[2])
    ch = at(chair(True), 0, 0, 0, 0); cho = onwall(at(ch, 0.1, -1.05, 0, 172), 3); emit(cho); block(cho, 0.08)
    emit(onwall(painting(0.78, 0.98, 'paint_owl'), 3, -0.62, 0.0, 2.25)); emit(onwall(painting(0.78, 0.98, 'paint_mill'), 3, 0.62, 0.0, 2.25))
    META['paintings'] = {'owl': [0.78, 0.98], 'mill': [0.78, 0.98], 'ship': [1.7, 1.12], 'fire': [1.2, 0.8]}
    for u in (-1.6, 1.6):
        s, f = sconce(); emit(onwall(s, 3, u, 0, 2.05)); flame(wpos(3, u, f[1], 2.05 + f[2]), 1.0)
    # --- wall 4: door, banners, sconces, chest, broom
    emit(onwall(door_wall(), 4))
    for u in (-1.02, 1.02):
        s, f = sconce(); emit(onwall(s, 4, u, 0, 2.1)); flame(wpos(4, u, f[1], 2.1 + f[2]), 1.0)
    cs = onwall(chest(), 4, -1.5, 0.36); emit(cs); block(cs, 0.1)
    hat = [I(lathe([[(0.21, 0.0), (0.2, 0.012), (0.095, 0.02)], [(0.095, 0.02), (0.078, 0.12), (0.045, 0.27), (0.02, 0.36), (0.0, 0.4)]], 14), 'plain', col=(0.1, 0.06, 0.17)),
           I(lathe([(0.097, 0.02), (0.09, 0.06)], 14), 'plain', col=(0.6, 0.3, 0.08))]
    emit(onwall(X(hat, Rx(D(-9)) @ Ry(D(6))), 4, -1.3, 0.36, 0.515))
    br = broom(); br = X(br, Rx(D(13)) @ Ry(D(-4)))
    emit(onwall(br, 4, 1.85, 0.52, -0.0))
    # --- wall 5: potion bench + shelf + painting
    emit(onwall(plain_wall(5) + wainscot(5), 5))
    pb, pfl = potion_bench(); pbo = onwall(pb, 5, 0, 0.36); emit(pbo); block(pbo, 0.1)
    flame(wpos(5, pfl[0], 0.36 - pfl[1], pfl[2]), 1.0)
    emit(onwall(potion_shelf(), 5, 0, 0.0, 1.62))
    emit(onwall(painting(1.2, 0.8, 'paint_fire'), 5, 0, 0.0, 2.75))
    for u in (-1.6, 1.6):
        s, f = sconce(); emit(onwall(s, 5, u, 0, 2.05)); flame(wpos(5, u, f[1], 2.05 + f[2]), 1.0)
    # --- wall 6: low bookcase, gramophone, big painting
    emit(onwall(plain_wall(6) + wainscot(6, [(-1.65, 1.65)]), 6))
    lb = onwall(bookcase(3.2, 1.2, 0.4, 3, 3, 0.88), 6, 0, 0.02); emit(lb); block(lb, 0.15)
    gp, hornp = gramophone(); emit(onwall(X(gp, Rz(D(-20))), 6, -1.05, 0.22, 1.265))
    hp = Rz(D(-20)) @ np.array(hornp); META['speaker'] = three(wpos(6, -1.05 + hp[0], 0.22 - hp[1], 1.265 + hp[2]))
    rc = wpos(6, -1.05, 0.22, 1.265 + 0.167)
    for it in PARTS:
        if it['node'] == 'record': it['pivot'] = rc
    emit(onwall(painting(1.7, 1.12, 'paint_ship', 0.09), 6, 0, 0.0, 2.6))
    for u in (-1.5, 1.5):
        s, f = sconce(); emit(onwall(s, 6, u, 0, 2.0)); flame(wpos(6, u, f[1], 2.0 + f[2]), 1.0)
    emit(onwall(at(bookstack(5, 0.26, 0.19), 0, 0, 0, 30), 6, 0.4, 0.22, 1.265))
    cs2, fp2 = candlestick(0.22); emit(onwall(cs2, 6, 1.2, 0.2, 1.265)); flame(wpos(6, 1.2 + fp2[0], 0.2, 1.265 + fp2[2]), 1.0)
    emit(onwall(at([I(lathe([(0.05, 0), (0.09, 0.06), (0.1, 0.16), (0.06, 0.24), (0.07, 0.27)], 12), 'plain', col=(0.5, 0.2, 0.1))], 0, 0, 0), 6, 0.85, 0.2, 1.265))
    # --- centre: rug, sofa, armchairs, tables
    rg = Mesh([(2.7 * math.cos(a), 2.7 * math.sin(a), 0.012) for a in np.linspace(0, 2 * math.pi, 49)[:-1]], [list(range(48))])
    uvplanar(rg, (1, 0, 0), (0, 1, 0), (-2.7, -2.7, 0), 5.4, 5.4); emit(at([I(rg, 'rug', atlas='A')], 0, 1.35))
    so = at(sofa(), 0, 0.85, 0, 180); emit(so); block(so, 0.08)
    bl = blanket_over(-(2.25 / 2 - 0.1), 0.72, 0.13, -0.3, 0.25, 0.3, 0.42); uvbox(bl, 0.45)
    emit(at([I(bl, 'tartan')], 0, 0.85, 0, 180))
    ct = at(table(1.3, 0.62, 0.44, top=0.045, legr=0.035, shelf=0.14, round_legs=False), 0, 2.05); emit(ct); block(ct, 0.08)
    emit(at(candy_set(), -0.08, 2.05, 0.44))
    emit(at(bookstack(3, 0.24, 0.17), 0.46, 2.1, 0.155, 10))
    for sx in (-1, 1):
        ac = at(armchair(), sx * 1.9, 2.7, 0, sx * -140); emit(ac); block(ac, 0.05)
    st = at(round_table(), 2.55, 2.0); emit(st); block(st, 0.05)
    cup = [I(lathe([[(0.02, 0.0), (0.055, 0.006), (0.06, 0.012)], [(0.06, 0.012), (0.05, 0.01), (0.0, 0.008)]], 12), 'plain', col=(0.85, 0.83, 0.78)),
           I(lathe([[(0.018, 0.01), (0.036, 0.03), (0.04, 0.065)], [(0.04, 0.065), (0.034, 0.06), (0.03, 0.03), (0.0, 0.016)]], 12), 'plain', col=(0.85, 0.83, 0.78)),
           I(cyl(0.033, 0.002, 10, z=0.052), 'plain', col=(0.25, 0.1, 0.03))]
    emit(at(cup, 2.5, 1.93, 0.6)); emit(at(bookstack(2, 0.2, 0.15), 2.62, 2.1, 0.6, 35))
    pf = at([I(pillow(0.6, 0.6, 0.34, 3.4, 18, 10, (0, 0, 0.17)), 'tartan', atlas='A'), I(cyl(0.2, 0.012, 14, z=0.335), 'leather', col=(0.6, 0.6, 0.6))], -1.25, 3.5); emit(pf); block(pf, 0.03)
    ob_ = []
    for sg in (-1, 1):
        pg = cbox(0.15, 0.21, 0.022, 0.004).tf(Ry(D(sg * 7)), (sg * 0.077, 0, 0.02)); pg.fc = np.tile(np.array([0.78, 0.7, 0.52]), (len(pg.f), 1)); ob_.append(pg)
    ob_.append(cbox(0.33, 0.23, 0.008, 0.002, (0, 0, 0.004)).color((0.08, 0.14, 0.22)))
    emit(onwall([I(join(ob_).tf(Rz(D(20))), 'plain')], 7, 0.15, -0.26, 0.795))
    hr = sphere(1, 20, 6, (0.75, 0.5, 0.03)); hr.v[:, 2] = np.maximum(hr.v[:, 2], 0) + 0.014
    r2 = np.random.RandomState(9); ang = np.arctan2(hr.v[:, 1], hr.v[:, 0]); wob = 1 + 0.12 * np.sin(ang * 5 + 1) + 0.08 * np.sin(ang * 9); hr.v[:, 0] *= wob; hr.v[:, 1] *= wob
    emit(at([I(hr, 'wool', atlas='A')], 0.55, 3.25, 0, 8))
    c = at(cat(), 0.72, 3.22, 0.04, 200)
    emit(c, atlas='C')
    cr = Rz(D(200)); cp = np.array([0.72, 3.22, 0.04])
    piv = {'cat_body': cp, 'cat_head': cp + cr @ (np.array([0.185, -0.17, 0.03]) * CATS), 'cat_tail': cp + cr @ (np.array([-0.2, 0.02, 0.04]) * CATS)}
    for k in (0, 1): piv['cat_ear%d' % k] = cp + cr @ np.array(META['cat']['ear%d' % k])
    for it in PARTS:
        if it['node'] in piv: it['pivot'] = piv[it['node']]
    META['catpos'] = three(cp); META['blocks'].append([0.3, 1.15, -3.6, -2.9])
    # --- chess nook
    ctb, pieces, sq, bz = chess_table(); cpos = np.array([2.95, -0.45, 0])
    cto = at(ctb, *cpos); emit(cto); block(cto, 0.05)
    META['chess'] = {'o': three(cpos + (0, 0, bz)), 's': sq, 'pieces': pieces}
    for (dy, rz) in ((0.72, 0), (-0.72, 180)):
        c2 = at(chair(), cpos[0], cpos[1] + dy, 0, rz + rnd.uniform(-8, 8)); emit(c2); block(c2, 0.05)
    # --- globe, telescope, chandelier, lanterns
    g = at(globe(), -3.35, 0.35, 0, 25); emit(g); block(g, 0.1)
    tl = onwall(X(telescope(), Rz(D(-12))), 7, 1.25, 0.75); emit(tl); block(tl, 0.0)
    chd, cfl = chandelier(); emit(chd)
    for p in cfl: flame(p, 1.1)
    for i in (1, 7):
        flame(wpos(i, 0.0, -0.42, 0.62 + 0.33), 0.9)
    for i in (1, 3, 5, 7):
        ph = D(90 - 45 * i); rr = 2.25; c0 = np.array([rr * math.cos(ph), rr * math.sin(ph), 0]); Rw_ = wallR(i)
        pw_, zt, zb = 0.62, 5.5, 3.75
        poly = [(-pw_ / 2, zt), (pw_ / 2, zt), (pw_ / 2, zb + 0.22), (0, zb), (-pw_ / 2, zb + 0.22)]
        b = face_xz(poly, 0.0); uvplanar(b, (1, 0, 0), (0, 0, 1), (-pw_ / 2, 0, zb), pw_, zt - zb)
        emit(X([I(dbl(b), 'banner', atlas='A'), I(cyl(0.012, pw_ + 0.1, 6).tf(Ry(D(90)), (-pw_ / 2 - 0.05, 0, zt + 0.01)), 'plain', col=IRON),
                I(sweep([(-pw_ / 2, 0, zt + 0.01), (-pw_ / 2 + 0.02, 0, zt + 0.42)], 0.004, 3, caps=False), 'plain', col=IRON), I(sweep([(pw_ / 2, 0, zt + 0.01), (pw_ / 2 - 0.02, 0, zt + 0.42)], 0.004, 3, caps=False), 'plain', col=IRON)], Rw_, c0))
    homes = []
    for k in range(6):
        a = k * math.pi / 3 + 0.3; r = 2.3 + 0.5 * (k % 2); p = np.array([r * math.cos(a), r * math.sin(a) + 0.3, 4.55 + 0.45 * ((k * 7) % 3) / 2])
        emit(at(lantern(), *p), node='lantern%d' % k, pivot=p); homes.append(three(p))
    META['lanterns'] = homes
    # banners high on the bookshelf walls? (kept to the door wall)

def door_wall():
    out = []; DW = 1.3; SPR = 2.15; RISE = 0.6; REC = 0.28
    arch = arch_pts(DW, SPR, RISE, 8)
    opening = [(-DW / 2, 0)] + arch + [(DW / 2, 0)]
    w = face_xz([(-HW, 0), (-DW / 2, 0)] + arch + [(DW / 2, 0), (HW, 0), (HW, WH), (-HW, WH)], 0)
    out.append(I(w, 'stone', atlas='A', off=(0.44, 0.2)))
    rv = orient_in(strip([(x, 0, z) for (x, z) in opening], [(x, REC, z) for (x, z) in opening]), (0, REC / 2, 1.2))
    out.append(I(rv, 'trim', atlas='A', uv=1.0))
    d = face_xz(opening, REC); uvbox(d, 1.0, 2); out.append(I(d, 'oak', col=(0.8, 0.72, 0.68), atlas='A'))
    for x in np.linspace(-DW / 2, DW / 2, 7)[1:-1]: out.append(I(box(0.012, 0.012, 2.6, (x, REC - 0.004, 1.3)), 'plain', col=(0.02, 0.015, 0.01)))
    for z in (0.45, 1.25, 2.05):
        st = prism([(-DW / 2 + 0.02, z - 0.04), (DW / 2 - 0.25, z - 0.04), (DW / 2 - 0.12, z), (DW / 2 - 0.25, z + 0.04), (-DW / 2 + 0.02, z + 0.04)], REC - 0.02, REC - 0.006)
        out.append(I(st, 'plain', col=IRON))
        for x in np.linspace(-DW / 2 + 0.1, DW / 2 - 0.3, 5): out.append(I(sphere(0.014, 6, 4, c=(x, REC - 0.022, z)), 'plain', col=IRON))
    ring = sweep([(0.42 + 0.06 * math.cos(a), REC - 0.035, 1.12 + 0.06 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 13)[:-1]], 0.009, 5, closed=True)
    out.append(I(ring, 'plain', col=IRON)); out.append(I(cbox(0.07, 0.02, 0.07, 0.006, (0.42, REC - 0.015, 1.19)), 'plain', col=IRON))
    # trim band
    outer = [(x + np.sign(x) * 0.15 if z < SPR else x * (1 + 0.15 / (DW / 2)), z if z < SPR else SPR + (z - SPR) * (1 + 0.15 / RISE)) for (x, z) in opening]
    band = strip([(x, -0.035, z) for (x, z) in opening], [(x, -0.035, z) for (x, z) in outer])
    if band.fnormals()[0][1] > 0: band = band.flip()
    rim = orient_out(strip([(x, -0.035, z) for (x, z) in outer], [(x, 0, z) for (x, z) in outer]), (0, 0, 1.2))
    rin = orient_in(strip([(x, -0.035, z) for (x, z) in opening], [(x, 0, z) for (x, z) in opening]), (0, 0, 1.2))
    for m in (band, rim, rin): out.append(I(m, 'trim', atlas='A', uv=1.0))
    out += wainscot(4, [(-DW / 2 - 0.15, DW / 2 + 0.15)])
    # banners
    for u in (-1.6, 1.6):
        bw, bt, bb = 0.66, 4.0, 1.75
        poly = [(-bw / 2, bt), (bw / 2, bt), (bw / 2, bb + 0.2), (0, bb), (-bw / 2, bb + 0.2)]
        b = face_xz(poly, -0.06); uvplanar(b, (1, 0, 0), (0, 0, 1), (-bw / 2, 0, bb), bw, bt - bb)
        out.append(I(b.tf(None, (u, 0, 0)), 'banner', atlas='A'))
        out.append(I(cyl(0.014, bw + 0.14, 6).tf(Ry(D(90)), (u - bw / 2 - 0.07, -0.06, bt + 0.01)), 'plain', col=IRON))
        for e in (-1, 1): out.append(I(sphere(0.026, 6, 4, c=(u + e * (bw / 2 + 0.07), -0.06, bt + 0.01)), 'metal', col=BRASS))
    return out

build()
# stats
nf = sum(sum(max(1, len(f) - 2) for f in it['m'].f) for it in PARTS)
print('parts', len(PARTS), 'tris', nf)
from collections import Counter
cnt = Counter();
for it in PARTS: cnt[(it['atlas'] if it['bake'] else '-', it['mat'])] += sum(max(1, len(f) - 2) for f in it['m'].f)
for k, v in sorted(cnt.items()): print(k, v)
for it in PARTS:
    assert it['m'].uv is not None and len(it['m'].uv) == it['m'].nloops(), it['mat']
    assert it['m'].fc is not None and len(it['m'].fc) == len(it['m'].f), it['mat']
pickle.dump({'parts': PARTS, 'meta': META}, open('out/parts.pkl', 'wb'))
json.dump(META, open('out/meta_room.json', 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
