"""Winter highland landscape seen from the tower windows. Renders panorama halves for day and night.
usage: python3 land.py <day|night> <width> <height> <spp> [test]
"""
import bpy, sys, math, time, numpy as np
from mathutils import Vector
sys.path.insert(0, '.')
from lib import *
from scipy import ndimage as ndi

MODE = sys.argv[1]; W = int(sys.argv[2]); H = int(sys.argv[3]); SPP = int(sys.argv[4]); TEST = len(sys.argv) > 5
EYE = (0, 0, 52.0)
SUN = dict(az=128.0, el=22.0); MOON = dict(az=52.0, el=36.0)
def dirv(az, el): a, e = math.radians(az), math.radians(el); return (math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))
LAT0, LAT1, LONH = -55.0, 45.0, 135.0

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.render.threads_mode = 'FIXED'; sc.render.threads = 2
rs = np.random.RandomState(3)

def noise2(n, cells, seed):
    r = np.random.RandomState(seed); g = r.rand(cells + 1, cells + 1).astype(np.float32)
    return ndi.zoom(g, n / (cells + 1), order=3)[:n, :n]
def fbm(n, base, octs, seed, ridged=False):
    out = np.zeros((n, n), np.float32); a = 1; tot = 0
    for o in range(octs):
        v = noise2(n, base * 2 ** o, seed + o * 13)
        if ridged: v = 1 - np.abs(v * 2 - 1)
        out += a * v; tot += a; a *= 0.5
    return out / tot

# ---------------------------------------------------------------- terrain
N = 720; L = 9000.0
xs = np.linspace(-L / 2, L / 2, N); X, Y = np.meshgrid(xs, xs)
R = np.hypot(X, Y)
sm = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
hills = 70 * fbm(N, 5, 5, 1) + 12 * fbm(N, 40, 3, 2)
mount = sm(1300, 3800, R) * (260 + 950 * fbm(N, 6, 6, 5, ridged=True) ** 1.6)
lake = np.hypot((X - 1050) / 1.35, (Y - 250) / 0.95)
lakem = 1 - sm(520, 900, lake)
lake2 = 1 - sm(180, 420, np.hypot((X + 600) / 1.2, (Y - 1500)))
far = (hills - 18) * (1 - lakem) * (1 - 0.8 * lake2) + mount - 7 * lakem - 5 * lake2
nz_ = fbm(N, 30, 3, 9)
near = 24.0 * (1 - sm(120, 300, R + 70 * (nz_ - 0.5))) + 6 * (nz_ - 0.3) * (1 - lakem) - 7 * lakem
Hh = near + (far - near) * sm(260, 1000, R)
Hh = np.where(R < 105, np.maximum(Hh, 23.0), Hh)
gy, gx = np.gradient(Hh, xs[1] - xs[0]); slope = np.hypot(gx, gy)

def add_mesh(name, v, f, cols=None, smooth=False, mat=None):
    me = bpy.data.meshes.new(name); me.from_pydata(v.tolist() if hasattr(v, 'tolist') else v, [], f); me.update()
    if cols is not None:
        ca = me.color_attributes.new('albedo', 'FLOAT_COLOR', 'POINT'); ca.data.foreach_set('color', np.concatenate([cols, np.ones((len(cols), 1))], 1).astype(np.float32).ravel())
    if smooth: me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob)
    if mat: me.materials.append(mat)
    return ob

DAY = MODE == 'day'
FOGC = (0.62, 0.72, 0.9) if DAY else (0.012, 0.02, 0.045)
FOGK = 1 / 5200.0 if DAY else 1 / 6500.0
def fog_material(name, emission=None, glossy=None):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    if emission is not None:
        s = nt.nodes.new('ShaderNodeEmission'); s.inputs['Color'].default_value = (*emission[0], 1); s.inputs['Strength'].default_value = emission[1]
    elif glossy is not None:
        s = nt.nodes.new('ShaderNodeBsdfPrincipled'); s.inputs['Base Color'].default_value = (*glossy[0], 1); s.inputs['Roughness'].default_value = glossy[1]
        nz = nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 0.35; nz.inputs['Detail'].default_value = 4
        bp = nt.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value = 0.06; bp.inputs['Distance'].default_value = 1.0
        nt.links.new(nz.outputs[0], bp.inputs['Height']); nt.links.new(bp.outputs[0], s.inputs['Normal'])
    else:
        s = nt.nodes.new('ShaderNodeBsdfDiffuse'); a = nt.nodes.new('ShaderNodeAttribute'); a.attribute_name = 'albedo'; a.attribute_type = 'GEOMETRY'
        nt.links.new(a.outputs['Color'], s.inputs['Color'])
    cam = nt.nodes.new('ShaderNodeCameraData'); mul = nt.nodes.new('ShaderNodeMath'); mul.operation = 'MULTIPLY'; mul.inputs[1].default_value = -FOGK
    ex = nt.nodes.new('ShaderNodeMath'); ex.operation = 'EXPONENT'; lp = nt.nodes.new('ShaderNodeLightPath'); mx = nt.nodes.new('ShaderNodeMath'); mx.operation = 'MAXIMUM'
    inv = nt.nodes.new('ShaderNodeMath'); inv.operation = 'SUBTRACT'; inv.inputs[0].default_value = 1.0
    nt.links.new(cam.outputs['View Distance'], mul.inputs[0]); nt.links.new(mul.outputs[0], ex.inputs[0])
    nt.links.new(lp.outputs['Is Camera Ray'], inv.inputs[1]); nt.links.new(ex.outputs[0], mx.inputs[0]); nt.links.new(inv.outputs[0], mx.inputs[1])
    fg = nt.nodes.new('ShaderNodeEmission'); fg.inputs['Color'].default_value = (*FOGC, 1); fg.inputs['Strength'].default_value = 1.0 if DAY else 1.0
    mix = nt.nodes.new('ShaderNodeMixShader'); nt.links.new(mx.outputs[0], mix.inputs[0]); nt.links.new(fg.outputs[0], mix.inputs[1]); nt.links.new(s.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0]); return m
MAT = fog_material('diff')

# terrain mesh
V = np.stack([X.ravel(), Y.ravel(), Hh.ravel()], 1)
ii = np.arange(N * N).reshape(N, N); F = np.stack([ii[:-1, :-1].ravel(), ii[:-1, 1:].ravel(), ii[1:, 1:].ravel(), ii[1:, :-1].ravel()], 1).tolist()
snow = np.array([0.80, 0.84, 0.92]); rock = np.array([0.20, 0.19, 0.20])
k = sm(0.55, 1.0, slope + 0.25 * (fbm(N, 60, 3, 17) - 0.5)).ravel()[:, None]
tcol = snow * (1 - k) + rock * k
tcol *= (0.9 + 0.2 * fbm(N, 90, 2, 21).ravel()[:, None])
add_mesh('terrain', V, F, tcol, smooth=True, mat=MAT)

# lake
wm = fog_material('water', glossy=((0.012, 0.03, 0.045), 0.06))
add_mesh('lake', np.array([(-L, -L, 0.0), (L, -L, 0.0), (L, L, 0.0), (-L, L, 0.0)]), [[0, 1, 2, 3]], None, mat=wm)
# drifting ice / snowy shore shelves: scattered flat plates
plates = []
for i in range(260):
    a = rs.uniform(0, 2 * math.pi); d = rs.uniform(380, 900); px = 1050 + math.cos(a) * d * 1.35; py = 250 + math.sin(a) * d * 0.95
    if np.hypot(px, py) < 200: continue
    r = rs.uniform(8, 45); n = 7
    plates.append(Mesh([(px + r * rs.uniform(0.7, 1.1) * math.cos(t), py + r * rs.uniform(0.7, 1.1) * math.sin(t), 0.06) for t in np.linspace(0, 2 * math.pi, n + 1)[:-1]], [list(range(n))]))
pl = join(plates); add_mesh('ice', pl.v, pl.f, np.tile(np.array([0.78, 0.85, 0.95]), (len(pl.v), 1)), mat=MAT)

# ---------------------------------------------------------------- trees
def hsample(px, py):
    fx = (px + L / 2) / L * (N - 1); fy = (py + L / 2) / L * (N - 1)
    return ndi.map_coordinates(Hh, [fy, fx], order=1), ndi.map_coordinates(slope, [fy, fx], order=1)
NT = 330000 if not TEST else 60000
px = rs.uniform(-3400, 3400, NT); py = rs.uniform(-3400, 3400, NT)
hh, ss = hsample(px, py)
dens = ndi.map_coordinates(fbm(256, 7, 4, 31), [(py + 3400) / 6800 * 255, (px + 3400) / 6800 * 255], order=1)
rr_ = np.hypot(px, py)
ok = (hh > 1.5) & (hh < 430) & (ss < 0.75) & (rr_ > 175) & (dens > np.where(rr_ < 1100, 0.30, 0.44))
px, py, hh = px[ok], py[ok], hh[ok]; nt_ = len(px); print('trees', nt_)
th = rs.uniform(10, 21, nt_) * np.where(np.hypot(px, py) < 700, 1.25, 1.0); tr = th * rs.uniform(0.2, 0.3, nt_)
S = 5; ang = np.linspace(0, 2 * math.pi, S + 1)[:-1]
tf = []
ring = np.stack([np.cos(ang), np.sin(ang)], 1)
dark = np.array([0.018, 0.045, 0.03]); frost = np.array([0.55, 0.62, 0.70])
base = 0
vs = []; cs = []
nearm = np.hypot(px, py) < 1300
for li, (z0, z1, rk) in enumerate(((0.08, 0.62, 1.0), (0.36, 0.84, 0.72), (0.62, 1.0, 0.45))):
    sel = np.ones(nt_, bool) if li == 0 else nearm
    if li == 0: z1v = np.where(nearm, 0.62, 1.0)
    else: z1v = np.full(nt_, z1)
    n_ = int(sel.sum()); px_, py_, hh_, th_, tr_ = px[sel], py[sel], hh[sel], th[sel], tr[sel]; z1s = z1v[sel]
    rr = (tr_ * rk)[:, None, None] * ring[None]
    b = np.concatenate([px_[:, None, None] + rr[..., :1], py_[:, None, None] + rr[..., 1:], (hh_ + th_ * z0)[:, None, None] * np.ones((1, S, 1))], 2)
    tip = np.stack([px_, py_, hh_ + th_ * z1s], 1)[:, None, :]
    vs.append(np.concatenate([b, tip], 1).reshape(-1, 3).astype(np.float32))
    shade = rs.uniform(0.7, 1.25, n_)[:, None, None]
    cb = np.tile(dark, (n_, S, 1)) * shade; ct = np.tile(dark * 0.5 + frost * 0.5, (n_, 1, 1))
    cs.append(np.concatenate([cb, ct], 1).reshape(-1, 3).astype(np.float32))
    idx = np.arange(n_)[:, None] * (S + 1) + base
    for s_ in range(S): tf.append(np.stack([idx[:, 0] + s_, idx[:, 0] + (s_ + 1) % S, idx[:, 0] + S], 1))
    base += n_ * (S + 1)
TV = np.concatenate(vs); TC = np.concatenate(cs); TF = np.concatenate(tf)
me = bpy.data.meshes.new('trees'); me.vertices.add(len(TV)); me.vertices.foreach_set('co', TV.astype(np.float32).ravel())
me.loops.add(len(TF) * 3); me.polygons.add(len(TF)); me.loops.foreach_set('vertex_index', TF.astype(np.int32).ravel())
me.polygons.foreach_set('loop_start', np.arange(0, len(TF) * 3, 3, dtype=np.int32)); me.polygons.foreach_set('loop_total', np.full(len(TF), 3, np.int32)); me.update()
ca = me.color_attributes.new('albedo', 'FLOAT_COLOR', 'POINT'); ca.data.foreach_set('color', np.concatenate([TC, np.ones((len(TC), 1))], 1).astype(np.float32).ravel())
ob = bpy.data.objects.new('trees', me); sc.collection.objects.link(ob); me.materials.append(MAT)
print('tree tris', len(TF)); del TV, TC, TF, vs, cs, tf, V, F, tcol

# ---------------------------------------------------------------- castle (original design): halls, towers, walls on the crag
STONE = np.array([0.30, 0.28, 0.25]); SLATE = np.array([0.10, 0.12, 0.16]); SNOWC = np.array([0.82, 0.85, 0.93])
cm = []; win = []
def colored(m, c):
    n = m.fnormals(); fc = []
    for i in range(len(m.f)):
        up = max(0.0, n[i][2]); fc.append(np.asarray(c) * (1 - min(1, up * 1.6)) + SNOWC * min(1, up * 1.6))
    m.fc = np.array(fc); return m
def round_tower(x, y, z0, r, h, roof_h, windows=5, roofc=SLATE):
    cm.append(colored(cyl(r, h, 14).tf(None, (x, y, z0)), STONE))
    cm.append(colored(cyl(r * 1.12, 1.6, 14).tf(None, (x, y, z0 + h - 1.6)), STONE * 0.9))
    cone = lathe([(r * 1.2, 0), (r * 0.5, roof_h * 0.55), (0.0, roof_h)], 14, smooth=False).tf(None, (x, y, z0 + h))
    n = cone.fnormals(); cone.fc = np.array([roofc * 0.55 + SNOWC * 0.45 if (i % 3) else roofc for i in range(len(cone.f))]); cm.append(cone)
    for k in range(windows):
        a = rs.uniform(0, 2 * math.pi); zz = z0 + h * rs.uniform(0.35, 0.9)
        if rs.rand() < 0.75: win.append(box(0.9, 0.25, 1.9, (0, 0, 0)).tf(Rz(a + math.pi / 2), (x + (r + 0.05) * math.cos(a), y + (r + 0.05) * math.sin(a), zz)))
def hall(x, y, z0, w, l, h, rz, roof=0.75):
    R = Rz(D(rz))
    cm.append(colored(box(w, l, h, (0, 0, h / 2)).tf(R, (x, y, z0)), STONE))
    rf = prism([(-w / 2 - 0.6, h), (w / 2 + 0.6, h), (0, h + w * roof)], -l / 2 - 0.5, l / 2 + 0.5).tf(R, (x, y, z0))
    n = rf.fnormals(); rf.fc = np.array([(SLATE * 0.35 + SNOWC * 0.65) if n[i][2] > 0.2 else STONE for i in range(len(rf.f))]); cm.append(rf)
    for s in (-1, 1):
        for t in np.arange(-l / 2 + 3, l / 2 - 2, 4.5):
            if rs.rand() < 0.7: win.append(box(0.25, 1.1, 2.6, (s * (w / 2 + 0.05), t, h * 0.55)).tf(R, (x, y, z0)))
def wall(p0, p1, z0, h, t=2.2):
    p0 = np.array(p0, float); p1 = np.array(p1, float); d = p1 - p0; Lw = np.linalg.norm(d); a = math.atan2(d[1], d[0]); mid = (p0 + p1) / 2
    cm.append(colored(box(Lw, t, h, (0, 0, h / 2)).tf(Rz(a), (mid[0], mid[1], z0)), STONE))
    nmer = int(Lw / 2.4)
    for k in range(nmer):
        cm.append(colored(box(1.2, t, 1.1, ((k + 0.5) / nmer * Lw - Lw / 2, 0, h + 0.55)).tf(Rz(a), (mid[0], mid[1], z0)), STONE))
G = 22.0
hall(10, 95, G, 18, 70, 16, 8)                 # great hall running north
hall(-48, 60, G, 13, 44, 12, -35, 0.9)         # west wing
hall(62, 42, G, 12, 34, 10, 62, 0.8)           # east range
round_tower(22, 142, G, 6.5, 30, 15)           # north tower at the end of the hall
round_tower(-92, 78, G - 4, 5.5, 50, 20)       # tall west tower (rises above the eye line)
round_tower(96, 82, G - 6, 7.5, 26, 13)        # east tower by the lake
round_tower(-70, 118, G - 3, 4.0, 22, 10)
round_tower(64, 128, G - 4, 4.5, 20, 10)
round_tower(-28, 108, G, 3.2, 36, 12)          # slender stair turret
wall((-92, 78), (-70, 118), G - 6, 15); wall((-70, 118), (22, 142), G - 6, 14); wall((22, 142), (64, 128), G - 6, 14); wall((64, 128), (96, 82), G - 7, 14); wall((96, 82), (110, 10), G - 8, 14); wall((-92, 78), (-110, 0), G - 8, 15)
round_tower(110, 10, G - 9, 5, 22, 11); round_tower(-110, 0, G - 9, 5, 22, 11)
# inner ward: a ring wall with turrets and low buildings just below the windows
ring_pts = [(58 * math.cos(math.radians(a)), 58 * math.sin(math.radians(a))) for a in range(-20, 221, 30)]
for k in range(len(ring_pts) - 1):
    wall(ring_pts[k], ring_pts[k + 1], G - 1, 8.5, 1.8)
for k in (1, 3, 5, 7): round_tower(ring_pts[k][0], ring_pts[k][1], G - 1, 3.2, 13, 6.5, 2)
hall(-30, 38, G, 9, 20, 7, -50, 1.0); hall(34, 30, G, 8, 18, 6, 48, 0.9); hall(2, 44, G, 7, 14, 9, 90, 1.1)
round_tower(-8, 47, G, 2.2, 15, 6, 2)
for (tx, ty, th_) in [(-18, 24, 11), (20, 46, 13), (-44, 14, 10), (44, 8, 12), (10, 28, 9)]:
    for (z0, z1, rk) in ((0.1, 0.62, 1.0), (0.38, 0.84, 0.72), (0.62, 1.0, 0.45)):
        c_ = lathe([(th_ * 0.26 * rk, G + th_ * z0), (0.0, G + th_ * z1)], 7, smooth=False).tf(None, (tx, ty, 0)); c_.fc = np.tile(np.array([0.03, 0.07, 0.045]) * 0.6 + SNOWC * 0.4, (len(c_.f), 1)); cm.append(c_)
# snow-capped boulders on the crag
for k in range(70):
    a = rs.uniform(-0.6, 3.8); d = rs.uniform(70, 230); bx, by = d * math.cos(a), d * math.sin(a); hz, _ = hsample(np.array([bx]), np.array([by])); sz = rs.uniform(1.5, 5)
    cm.append(colored(sphere(1, 7, 5, (sz, sz * rs.uniform(0.7, 1.3), sz * 0.7), c=(bx, by, hz[0] + sz * 0.2)), np.array([0.16, 0.15, 0.15])))
# viaduct to the north-west
for k in range(7):
    t = k / 6; bx, by = -92 - 46 * (k + 1), 78 + 30 * (k + 1)
    cm.append(colored(box(5, 5, 60, (bx, by, G - 30)), STONE))
wall((-92, 78), (-92 - 46 * 8, 78 + 30 * 8), G - 2, 4, 5)
cj = join(cm)
vc = np.zeros((len(cj.v), 3)); cnt = np.zeros(len(cj.v))
me2 = bpy.data.meshes.new('castle'); me2.from_pydata(cj.v.tolist(), [], cj.f); me2.update()
ca = me2.color_attributes.new('albedo', 'FLOAT_COLOR', 'CORNER')
lc = np.concatenate([np.tile(cj.fc[i], (len(f), 1)) for i, f in enumerate(cj.f)])
ca.data.foreach_set('color', np.concatenate([lc, np.ones((len(lc), 1))], 1).astype(np.float32).ravel())
ob = bpy.data.objects.new('castle', me2); sc.collection.objects.link(ob); me2.materials.append(MAT)
wj = join(win); add_mesh('windows', wj.v, wj.f, None, mat=fog_material('win', emission=((1.0, 0.62, 0.25), 0.25 if DAY else 9.0)))
# distant village lights by the lake at night
if not DAY:
    vl = []
    for i in range(60):
        a = rs.uniform(-0.5, 0.9); d = rs.uniform(1900, 2300); vx = 1050 + math.cos(a) * d * 0.6; vy = 250 + math.sin(a) * d * 0.5 + 700
        h_, _ = hsample(np.array([vx]), np.array([vy]))
        if h_[0] > 1: vl.append(box(3, 3, 3, (vx, vy, h_[0] + 3)))
    if vl: vj = join(vl); add_mesh('village', vj.v, vj.f, None, mat=fog_material('vil', emission=((1.0, 0.7, 0.35), 40.0)))

# ---------------------------------------------------------------- sky + lights
w = bpy.data.worlds.new('w'); w.use_nodes = True; nt = w.node_tree
for n in list(nt.nodes): nt.nodes.remove(n)
out = nt.nodes.new('ShaderNodeOutputWorld'); bg = nt.nodes.new('ShaderNodeBackground'); tcn = nt.nodes.new('ShaderNodeTexCoord'); sep = nt.nodes.new('ShaderNodeSeparateXYZ')
nt.links.new(tcn.outputs['Generated'], sep.inputs[0])
def math_(op, a=None, b=None):
    n = nt.nodes.new('ShaderNodeMath'); n.operation = op
    for i, v in enumerate((a, b)):
        if v is None: continue
        if isinstance(v, (int, float)): n.inputs[i].default_value = v
        else: nt.links.new(v, n.inputs[i])
    return n.outputs[0]
def mixc(f, c1, c2):
    n = nt.nodes.new('ShaderNodeMix'); n.data_type = 'RGBA'
    if isinstance(f, (int, float)): n.inputs[0].default_value = f
    else: nt.links.new(f, n.inputs[0])
    for i, c in ((6, c1), (7, c2)):
        if isinstance(c, tuple): n.inputs[i].default_value = (*c, 1)
        else: nt.links.new(c, n.inputs[i])
    return n.outputs[2]
zc = math_('MAXIMUM', sep.outputs['Z'], 0.0); grad = math_('POWER', zc, 0.42)
src = dirv(**(SUN if DAY else MOON))
dot = nt.nodes.new('ShaderNodeVectorMath'); dot.operation = 'DOT_PRODUCT'; nt.links.new(tcn.outputs['Generated'], dot.inputs[0]); dot.inputs[1].default_value = src
dp = math_('MAXIMUM', dot.outputs['Value'], 0.0)
if DAY:
    col = mixc(grad, (0.80, 0.78, 0.82), (0.16, 0.34, 0.80))
    glow = math_('POWER', dp, 10.0); col = mixc(math_('MULTIPLY', glow, 0.75), col, (1.6, 1.25, 0.85))
    glow2 = math_('POWER', dp, 300.0); col = mixc(math_('MULTIPLY', glow2, 0.9), col, (6.0, 4.6, 3.0))
    cloudc = (1.15, 1.05, 1.0); stren = 1.0
else:
    col = mixc(grad, (0.022, 0.034, 0.07), (0.004, 0.007, 0.02))
    glow = math_('POWER', dp, 40.0); col = mixc(math_('MULTIPLY', glow, 0.5), col, (0.10, 0.13, 0.2))
    disc = math_('GREATER_THAN', dp, math.cos(math.radians(1.25))); col = mixc(disc, col, (3.2, 3.3, 3.2))
    cloudc = (0.045, 0.055, 0.085); stren = 1.0
# thin cloud layer
den = math_('MAXIMUM', math_('ADD', sep.outputs['Z'], 0.18), 0.03)
cu = nt.nodes.new('ShaderNodeCombineXYZ'); nt.links.new(math_('DIVIDE', sep.outputs['X'], den), cu.inputs[0]); nt.links.new(math_('DIVIDE', math_('MULTIPLY', sep.outputs['Y'], 2.2), den), cu.inputs[1])
nz = nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value = 0.9; nz.inputs['Detail'].default_value = 7; nz.inputs['Roughness'].default_value = 0.62
nt.links.new(cu.outputs[0], nz.inputs['Vector'])
mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs[1].default_value = 0.52; mr.inputs[2].default_value = 0.78; nt.links.new(nz.outputs[0], mr.inputs[0])
cfac = math_('MULTIPLY', mr.outputs[0], math_('MULTIPLY', math_('GREATER_THAN', sep.outputs['Z'], 0.0), 0.8 if DAY else 0.7))
col = mixc(cfac, col, cloudc)
nt.links.new(col, bg.inputs['Color']); bg.inputs['Strength'].default_value = stren; nt.links.new(bg.outputs[0], out.inputs[0]); sc.world = w

l = bpy.data.lights.new('s', 'SUN'); lo = bpy.data.objects.new('s', l); sc.collection.objects.link(lo)
lo.rotation_euler = Vector(src).to_track_quat('Z', 'Y').to_euler()
if DAY: l.color = (1.0, 0.82, 0.62); l.energy = 4.2; l.angle = math.radians(2.0)
else: l.color = (0.55, 0.7, 1.0); l.energy = 0.22; l.angle = math.radians(2.5)

# ---------------------------------------------------------------- camera + render
cd = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cd); sc.collection.objects.link(co); sc.camera = co
co.location = EYE; co.rotation_euler = Vector((0, 1, 0)).to_track_quat('-Z', 'Z').to_euler()
cd.type = 'PANO'; cd.panorama_type = 'EQUIRECTANGULAR'; cd.clip_start = 1.0; cd.clip_end = 30000
cd.latitude_min = math.radians(LAT0); cd.latitude_max = math.radians(LAT1)
sc.render.resolution_x = W; sc.render.resolution_y = H; sc.render.resolution_percentage = 100
sc.cycles.samples = SPP; sc.cycles.use_denoising = True; sc.cycles.max_bounces = 2; sc.cycles.diffuse_bounces = 1; sc.cycles.glossy_bounces = 1
sc.cycles.use_adaptive_sampling = True; sc.cycles.adaptive_threshold = 0.03
sc.render.image_settings.file_format = 'OPEN_EXR'; sc.render.image_settings.color_depth = '16'; sc.view_settings.view_transform = 'Standard'
NQ = 4
sc.render.resolution_x = W // NQ
sc.cycles.denoising_input_passes = 'RGB_ALBEDO'
for half, (lo_, hi_) in (('E', (0.0, LONH)), ('W', (-LONH, 0.0))):
    for q in range(NQ):
        a_ = lo_ + (hi_ - lo_) * q / NQ; b_ = lo_ + (hi_ - lo_) * (q + 1) / NQ
        cd.longitude_min = math.radians(a_); cd.longitude_max = math.radians(b_)
        sc.render.filepath = '/home/claude/work/build/out/pano_%s_%s%d%s.exr' % (MODE, half, q, '_t' if TEST else '')
        import os
        if os.path.exists(sc.render.filepath) and not TEST: print('skip', half, q); continue
        t = time.time(); bpy.ops.render.render(write_still=True); print('pano', MODE, half, q, round(time.time() - t, 1), 's', flush=True)
