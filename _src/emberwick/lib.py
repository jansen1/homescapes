"""Tiny numpy modelling kit. Blender axes: X east, Y north, Z up. Faces are lists of vertex indices, CCW seen from outside."""
import numpy as np, math
import bpy
from mathutils.geometry import tessellate_polygon
from mathutils import Vector

def Rz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
def Rx(a): c, s = math.cos(a), math.sin(a); return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])
def Ry(a): c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])
D = math.radians

class Mesh:
    def __init__(s, v, f, smooth=False, uv=None, fc=None):
        s.v = np.asarray(v, np.float64).reshape(-1, 3); s.f = [list(x) for x in f]; s.smooth = smooth
        s.uv = uv      # per-loop (L,2) or None
        s.fc = fc      # per-face colour (F,3) or None
    def copy(s): return Mesh(s.v.copy(), [list(x) for x in s.f], s.smooth, None if s.uv is None else s.uv.copy(), None if s.fc is None else s.fc.copy())
    def tf(s, R=None, t=None, sc=None):
        m = s.copy()
        if sc is not None: m.v = m.v * np.asarray(sc, float)
        if R is not None: m.v = m.v @ np.asarray(R).T
        if t is not None: m.v = m.v + np.asarray(t, float)
        if sc is not None and np.prod(np.asarray(sc, float) * np.ones(3)) < 0: m.f = [f[::-1] for f in m.f]; m.uv = None if m.uv is None else _flip_loops(m)
        return m
    def at(s, x=0, y=0, z=0, rz=0): return s.tf(Rz(D(rz)) if rz else None, (x, y, z))
    def flip(s):
        m = s.copy();
        if m.uv is not None: m.uv = _flip_loops(m)
        m.f = [f[::-1] for f in m.f]; return m
    def color(s, c): m = s.copy(); m.fc = np.tile(np.asarray(c, float), (len(m.f), 1)); return m
    def nloops(s): return sum(len(f) for f in s.f)
    def fnormals(s):
        out = np.zeros((len(s.f), 3))
        for i, f in enumerate(s.f):
            p = s.v[f]; n = np.zeros(3)
            for k in range(len(f)): a, b = p[k], p[(k + 1) % len(f)]; n += np.cross(a, b)
            l = np.linalg.norm(n); out[i] = n / l if l > 1e-12 else (0, 0, 1)
        return out

def _flip_loops(m):
    out = []; k = 0
    for f in m.f:
        out.append(m.uv[k:k + len(f)][::-1]); k += len(f)
    return np.concatenate(out) if out else m.uv

def join(ms):
    ms = [m for m in ms if m is not None and len(m.f)]
    vs, fs, off = [], [], 0
    anyuv = any(m.uv is not None for m in ms); anyfc = any(m.fc is not None for m in ms)
    uvs, fcs = [], []
    for m in ms:
        vs.append(m.v); fs += [[i + off for i in f] for f in m.f]; off += len(m.v)
        if anyuv: uvs.append(m.uv if m.uv is not None else np.zeros((m.nloops(), 2)))
        if anyfc: fcs.append(m.fc if m.fc is not None else np.full((len(m.f), 3), np.nan))
    return Mesh(np.concatenate(vs), fs, ms[0].smooth, np.concatenate(uvs) if anyuv else None, np.concatenate(fcs) if anyfc else None)

def orient_out(m, c=None):
    c = m.v.mean(0) if c is None else np.asarray(c, float)
    n = m.fnormals()
    for i, f in enumerate(m.f):
        if np.dot(n[i], m.v[f].mean(0) - c) < 0: m.f[i] = f[::-1]
    return m

# ------------------------------------------------------------------ primitives
def box(sx, sy, sz, c=(0, 0, 0)):
    h = np.array([sx, sy, sz]) / 2
    v = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)], float) * h + np.asarray(c, float)
    f = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    return Mesh(v, f)

def box0(sx, sy, sz, x=0, y=0, z=0):
    """box sitting on z, centred in x/y"""
    return box(sx, sy, sz, (x, y, z + sz / 2))

def cbox(sx, sy, sz, r=0.01, c=(0, 0, 0)):
    """chamfered box"""
    h = np.array([sx, sy, sz]) / 2; r = min(r, h.min() * 0.49)
    V = []; idx = {}
    for sxn in (-1, 1):
        for syn in (-1, 1):
            for szn in (-1, 1):
                s = np.array([sxn, syn, szn], float)
                for k in range(3):
                    p = s * h
                    for j in range(3):
                        if j != k: p[j] -= s[j] * r
                    idx[(sxn, syn, szn, k)] = len(V); V.append(p)
    F = []
    for k in range(3):
        a, b = [j for j in range(3) if j != k]
        for sk in (-1, 1):
            q = []
            for (sa, sb) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                s = [0, 0, 0]; s[k] = sk; s[a] = sa; s[b] = sb; q.append(idx[(s[0], s[1], s[2], k)])
            F.append(q)
    for e in range(3):
        a, b = [j for j in range(3) if j != e]
        for sa in (-1, 1):
            for sb in (-1, 1):
                s0 = [0, 0, 0]; s0[a] = sa; s0[b] = sb; s1 = list(s0); s0[e] = -1; s1[e] = 1
                F.append([idx[(*s0, a)], idx[(*s1, a)], idx[(*s1, b)], idx[(*s0, b)]])
    for sxn in (-1, 1):
        for syn in (-1, 1):
            for szn in (-1, 1):
                F.append([idx[(sxn, syn, szn, 0)], idx[(sxn, syn, szn, 1)], idx[(sxn, syn, szn, 2)]])
    m = Mesh(np.array(V), F); orient_out(m, (0, 0, 0)); m.v += np.asarray(c, float); return m

def cbox0(sx, sy, sz, r=0.01, x=0, y=0, z=0): return cbox(sx, sy, sz, r, (x, y, z + sz / 2))

def lathe(profiles, n=16, smooth=True):
    """profiles: list of polylines [(r,z),...]; each polyline is smooth within itself. Outside is to the right of travel (z rising => outward)."""
    if not hasattr(profiles[0][0], '__len__'): profiles = [profiles]
    V, F = [], []
    for prof in profiles:
        base = len(V); k = len(prof)
        for (r, z) in prof:
            for j in range(n):
                a = 2 * math.pi * j / n; V.append((r * math.cos(a), r * math.sin(a), z))
        for i in range(k - 1):
            for j in range(n):
                j2 = (j + 1) % n
                a, b, c, d = base + i * n + j, base + i * n + j2, base + (i + 1) * n + j2, base + (i + 1) * n + j
                r0, r1 = prof[i][0], prof[i + 1][0]
                if r0 < 1e-9 and r1 < 1e-9: continue
                if r0 < 1e-9: F.append([a, c, d])
                elif r1 < 1e-9: F.append([a, b, d])
                else: F.append([a, b, c, d])
    return Mesh(np.array(V), F, smooth)

def cyl(r, h, n=16, r2=None, z=0.0, caps=True):
    r2 = r if r2 is None else r2
    m = lathe([[(r, z), (r2, z + h)]], n)
    if caps:
        V = list(m.v); F = m.f
        b = len(V); V += [(r * math.cos(2 * math.pi * j / n), r * math.sin(2 * math.pi * j / n), z) for j in range(n)]
        F.append([b + j for j in range(n)][::-1])
        b = len(V); V += [(r2 * math.cos(2 * math.pi * j / n), r2 * math.sin(2 * math.pi * j / n), z + h) for j in range(n)]
        F.append([b + j for j in range(n)])
        m = Mesh(np.array(V), F, True)
    return m

def sphere(r=1.0, n=12, m=8, sc=(1, 1, 1), p=2.0, c=(0, 0, 0)):
    """uv sphere / superellipsoid (p > 2 gives a pillow)"""
    V = []; F = []
    e = 2.0 / p
    def sp(x): return math.copysign(abs(x) ** e, x)
    for i in range(m + 1):
        ph = -math.pi / 2 + math.pi * i / m
        for j in range(n):
            th = 2 * math.pi * j / n
            V.append((sp(math.cos(ph)) * sp(math.cos(th)), sp(math.cos(ph)) * sp(math.sin(th)), sp(math.sin(ph))))
    for i in range(m):
        for j in range(n):
            j2 = (j + 1) % n
            a, b, c2, d = i * n + j, i * n + j2, (i + 1) * n + j2, (i + 1) * n + j
            if i == 0: F.append([a, c2, d])
            elif i == m - 1: F.append([a, b, d])
            else: F.append([a, b, c2, d])
    return Mesh(np.array(V) * r * np.asarray(sc, float) + np.asarray(c, float), F, True)

def pillow(sx, sy, sz, p=3.2, n=16, m=10, c=(0, 0, 0)):
    return sphere(1.0, n, m, (sx / 2, sy / 2, sz / 2), p, c)

def sweep(path, rad, n=8, caps=True, smooth=True, closed=False):
    """tube along a polyline; rad scalar or per-point"""
    P = np.asarray(path, float); K = len(P)
    R = np.full(K, rad, float) if np.isscalar(rad) else np.asarray(rad, float)
    T = np.zeros_like(P)
    for i in range(K):
        a = P[(i - 1) % K] if (closed or i > 0) else P[i]; b = P[(i + 1) % K] if (closed or i < K - 1) else P[i]
        t = b - a; T[i] = t / (np.linalg.norm(t) + 1e-12)
    up = np.array([0, 0, 1.0]) if abs(T[0][2]) < 0.9 else np.array([1.0, 0, 0])
    N = np.cross(T[0], up); N /= np.linalg.norm(N); V = []; F = []
    for i in range(K):
        if i > 0:
            N = N - T[i] * np.dot(N, T[i]); N /= (np.linalg.norm(N) + 1e-12)
        B = np.cross(T[i], N)
        for j in range(n):
            a = 2 * math.pi * j / n; V.append(P[i] + R[i] * (math.cos(a) * N + math.sin(a) * B))
    segs = K if closed else K - 1
    for i in range(segs):
        i2 = (i + 1) % K
        for j in range(n):
            j2 = (j + 1) % n
            F.append([i * n + j, i * n + j2, i2 * n + j2, i2 * n + j])
    if caps and not closed:
        b = len(V); V += [V[j] for j in range(n)]; F.append([b + j for j in range(n)][::-1])
        b = len(V); V += [V[(K - 1) * n + j] for j in range(n)]; F.append([b + j for j in range(n)])
    return Mesh(np.array(V), F, smooth)

def tess(polys):
    """polys: list of 2D loops (outer first, then holes). Returns verts2d, tris"""
    vl = [[Vector((p[0], p[1], 0)) for p in loop] for loop in polys]
    tris = tessellate_polygon(vl)
    flat = [p for loop in polys for p in loop]
    return np.array(flat, float), [list(t) for t in tris]

def prism(poly, y0, y1, holes=()):
    """extrude a polygon given in (x,z) along y from y0 (front, -y normal) to y1. Front face normal -y."""
    v2, tris = tess([list(poly)] + [list(h) for h in holes])
    n = len(v2)
    V = [(p[0], y0, p[1]) for p in v2] + [(p[0], y1, p[1]) for p in v2]
    F = []
    for t in tris:
        a, b, c = t
        p = v2[[a, b, c]]; area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1])
        if area < 0: a, b, c = a, c, b       # make CCW in (x,z) => normal -y for front
        F.append([a, b, c]); F.append([n + a, n + c, n + b])
    m = Mesh(np.array(V), F)
    # sides
    base = 0
    for li, loop in enumerate([list(poly)] + [list(h) for h in holes]):
        L = len(loop); P = np.array(loop, float)
        area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
        ccw = area > 0
        if li > 0: ccw = not ccw
        for i in range(L):
            a, b = base + i, base + (i + 1) % L
            q = [a, a + n, b + n, b] if ccw else [a, b, b + n, a + n]
            m.f.append(q)
        base += L
    return m

def face_xz(poly, y, holes=(), flip=False):
    """single flat face (triangulated) in the plane y, normal -y (towards viewer standing at -y)"""
    v2, tris = tess([list(poly)] + [list(h) for h in holes])
    V = [(p[0], y, p[1]) for p in v2]; F = []
    for t in tris:
        a, b, c = t; p = v2[[a, b, c]]
        area = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1])
        if area < 0: b, c = c, b
        F.append([a, b, c] if not flip else [a, c, b])
    return Mesh(np.array(V), F)

def strip(p0s, p1s, flip=False, smooth=False, closed=False):
    """quad strip between two polylines of equal length"""
    K = len(p0s); V = list(p0s) + list(p1s); F = []
    for i in range(K if closed else K - 1):
        j = (i + 1) % K
        q = [i, j, K + j, K + i]; F.append(q[::-1] if flip else q)
    return Mesh(np.array(V, float), F, smooth)

def arch_pts(w, y_spring, rise, n=10, pointed=True):
    """points of an arch from (-w/2, y_spring) over to (w/2, y_spring) (left to right). pointed = gothic two-centre."""
    pts = []
    if pointed:
        # two arcs centred at (+-c, y_spring) with radius R meeting at apex height `rise`
        hw = w / 2; R = (hw * hw + rise * rise) / (2 * hw); cx = R - hw
        a_end = math.atan2(rise, cx)
        for i in range(n + 1):
            a = math.pi - (i / n) * a_end
            pts.append((cx + R * math.cos(a), y_spring + R * math.sin(a)))
        for i in range(n - 1, -1, -1):
            a = (i / n) * a_end
            pts.append((-cx + R * math.cos(a), y_spring + R * math.sin(a)))
    else:
        for i in range(2 * n + 1):
            a = math.pi - math.pi * i / (2 * n); pts.append((w / 2 * math.cos(a), y_spring + rise * math.sin(a)))
    return pts

# ------------------------------------------------------------------ uv helpers
def uvbox(m, scale=1.0, grain=None, off=(0, 0)):
    """box-projected UVs in the mesh's current coordinates. `scale` = metres per texture repeat (scalar or (su,sv)). grain: axis index that should run along U."""
    su, sv = (scale, scale) if np.isscalar(scale) else scale
    n = m.fnormals(); out = []
    for i, f in enumerate(m.f):
        k = int(np.argmax(np.abs(n[i]))); a, b = [(1, 2), (0, 2), (0, 1)][k]
        if grain is not None and b == grain: a, b = b, a
        p = m.v[f]
        out.append(np.stack([p[:, a] / su + off[0], p[:, b] / sv + off[1]], 1))
    m.uv = np.concatenate(out) if out else np.zeros((0, 2)); return m

def uvplanar(m, ax_u, ax_v, o, su, sv):
    """planar UVs: u = dot(p - o, ax_u) / su"""
    out = []
    for f in m.f:
        p = m.v[f] - np.asarray(o, float)
        out.append(np.stack([p @ np.asarray(ax_u, float) / su, p @ np.asarray(ax_v, float) / sv], 1))
    m.uv = np.concatenate(out); return m
