"""Blender side: build bake meshes from parts.pkl, unwrap lightmap UVs, set up lights, bake three light states, render probes/previews.
usage: python3 bake.py build | preview <state> <name> [cam args] | bake <resA> <resB> <samples> | probe
"""
import bpy, sys, pickle, json, math, time, numpy as np
from mathutils import Vector, Matrix
sys.path.insert(0, '.')

A = 5.0
AVG = json.load(open('tex/avg.json'))
AVG['curtain'] = AVG['wool']
AVG.update({'plain': [1, 1, 1], 'metal': [1, 1, 1], 'paint_owl': [.2, .2, .22], 'paint_mill': [.3, .32, .3], 'paint_ship': [.2, .24, .28], 'paint_fire': [.12, .15, .18]})
def wallR(i):
    a = math.radians(-45 * i); c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
def wallC(i): ph = math.radians(90 - 45 * i); return np.array([A * math.cos(ph), A * math.sin(ph), 0])
def wpos(i, u=0, d=0, z=0): return wallC(i) + wallR(i) @ np.array([u, -d, z])

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
    sc.render.threads_mode = 'FIXED'; sc.render.threads = 2
    return sc

def make_mesh(name, parts):
    """join parts -> one mesh. returns obj and per-part (loop_start, loop_count, poly_start, poly_count)"""
    vs, fs, off = [], [], 0; cols = []; ranges = []; smooth = []; ls = 0; ps = 0
    for it in parts:
        m = it['m']; vs.append(m.v); fs += [[i + off for i in f] for f in m.f]; off += len(m.v)
        avg = np.array(AVG.get(it['mat'], [0.5, 0.5, 0.5]))
        for fi, f in enumerate(m.f):
            c = np.clip(avg * m.fc[fi], 0.0, 0.92); cols += [c] * len(f); smooth.append(m.smooth)
        nl = m.nloops(); ranges.append((ls, nl, ps, len(m.f))); ls += nl; ps += len(m.f)
    me = bpy.data.meshes.new(name); me.from_pydata(np.concatenate(vs).tolist(), [], fs); me.update()
    ca = me.color_attributes.new('albedo', 'FLOAT_COLOR', 'CORNER')
    cols = np.array(cols); rgba = np.concatenate([cols, np.ones((len(cols), 1))], 1).astype(np.float32)
    ca.data.foreach_set('color', rgba.ravel())
    me.polygons.foreach_set('use_smooth', smooth)
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    return ob, ranges

def unwrap(ob, margin):
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    ob.data.uv_layers.new(name='lm')
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=margin, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode='OBJECT'); ob.select_set(False)
    uv = np.zeros(len(ob.data.loops) * 2, np.float32); ob.data.uv_layers['lm'].data.foreach_get('uv', uv)
    return uv.reshape(-1, 2)

def material():
    m = bpy.data.materials.new('bakemat'); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial'); d = nt.nodes.new('ShaderNodeBsdfDiffuse'); a = nt.nodes.new('ShaderNodeAttribute'); a.attribute_name = 'albedo'; a.attribute_type = 'GEOMETRY'
    nt.links.new(a.outputs['Color'], d.inputs['Color']); nt.links.new(d.outputs['BSDF'], out.inputs['Surface'])
    t = nt.nodes.new('ShaderNodeTexImage'); t.name = 'baketex'; nt.nodes.active = t
    return m

def add_light(coll, name, kind, loc, col, power, radius=0.03, to_source=None, angle=1.0, size=None, rot=None, portal=False):
    l = bpy.data.lights.new(name, kind); l.color = col; l.energy = power
    if kind == 'POINT': l.shadow_soft_size = radius
    if kind == 'SUN': l.angle = math.radians(angle)
    if kind == 'AREA':
        l.shape = 'RECTANGLE'; l.size, l.size_y = size
        if portal: l.cycles.is_portal = True
    o = bpy.data.objects.new(name, l); o.location = loc
    if to_source is not None: o.rotation_euler = Vector(to_source).to_track_quat('Z', 'Y').to_euler()
    if rot is not None: o.rotation_euler = rot
    coll.objects.link(o); return o

def world(sc, sky, ground, strength=1.0):
    w = bpy.data.worlds.new('w'); w.use_nodes = True; nt = w.node_tree
    for n in list(nt.nodes): nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputWorld'); bg = nt.nodes.new('ShaderNodeBackground'); tc = nt.nodes.new('ShaderNodeTexCoord'); sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    ramp = nt.nodes.new('ShaderNodeMapRange'); ramp.inputs[1].default_value = -0.06; ramp.inputs[2].default_value = 0.06
    mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'
    nt.links.new(tc.outputs['Generated'], sep.inputs[0]); nt.links.new(sep.outputs['Z'], ramp.inputs[0]); nt.links.new(ramp.outputs[0], mix.inputs[0])
    mix.inputs[6].default_value = (*ground, 1); mix.inputs[7].default_value = (*sky, 1)
    nt.links.new(mix.outputs[2], bg.inputs['Color']); bg.inputs['Strength'].default_value = strength
    nt.links.new(bg.outputs[0], out.inputs[0]); sc.world = w; return w

SUN_DAY = dict(az=128.0, el=22.0)          # azimuth of the sun measured CCW from +X (east), i.e. towards north-west
MOON = dict(az=52.0, el=36.0)
def dirv(az, el): a, e = math.radians(az), math.radians(el); return (math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))

def build(reuse=False):
    sc = reset()
    data = pickle.load(open('out/parts.pkl', 'rb')); parts = data['parts']; meta = data['meta']
    groups = {'A': [], 'B': [], 'Bd': [], 'C': []}
    for k, it in enumerate(parts):
        it['id'] = k
        if not it['bake']: continue
        g = it['atlas'] if not (it['node'] == 'chess' and it['atlas'] == 'B') else 'Bd'
        groups[g].append(it)
    mat = material(); info = {}
    old = pickle.load(open('out/lmuv_v1.pkl', 'rb')) if reuse else None
    def setuv(ob, gs):
        l = ob.data.uv_layers.new(name='lm'); uv = np.concatenate([info[it['id']][1] for it in gs]).astype(np.float32); l.data.foreach_set('uv', uv.ravel())
    if reuse:
        for g in ('A', 'B', 'Bd'):
            for it in groups[g]:
                assert len(old[it['id']][1]) == it['m'].nloops(), (g, it['mat'])
                info[it['id']] = old[it['id']]
        obA, _ = make_mesh('A', groups['A']); setuv(obA, groups['A'])
    else:
        obA, rA = make_mesh('A', groups['A']); uvA = unwrap(obA, 0.0016)
        for it, r in zip(groups['A'], rA): info[it['id']] = ('A', uvA[r[0]:r[0] + r[1]].copy())
        obBj, rBj = make_mesh('Bj', groups['B'] + groups['Bd']); uvB = unwrap(obBj, 0.0011)
        for it, r in zip(groups['B'] + groups['Bd'], rBj): info[it['id']] = ('B', uvB[r[0]:r[0] + r[1]].copy())
        bpy.data.objects.remove(obBj)
    obB, rB = make_mesh('B', groups['B']); obBd, rBd = make_mesh('Bd', groups['Bd'])
    setuv(obB, groups['B']); setuv(obBd, groups['Bd'])
    obs = [obA, obB, obBd]
    if groups['C']:
        import os
        oc = pickle.load(open('out/lmuv_c.pkl', 'rb')) if (reuse and os.path.exists('out/lmuv_c.pkl')) else None
        if oc and all(it['id'] in oc and oc[it['id']][0] == 'C' and len(oc[it['id']][1]) == it['m'].nloops() for it in groups['C']):
            for it in groups['C']: info[it['id']] = oc[it['id']]
            obC, rC = make_mesh('C', groups['C']); setuv(obC, groups['C'])
        else:
            obC, rC = make_mesh('C', groups['C']); uvC = unwrap(obC, 0.012)
            for it, r in zip(groups['C'], rC): info[it['id']] = ('C', uvC[r[0]:r[0] + r[1]].copy())
        obs.append(obC)
    obBd.visible_shadow = False
    for ob in obs: ob.data.materials.append(mat)
    # light blockers (not baked, not exported): chimney-breast cap + back, door threshold
    bm = bpy.data.materials.new('blk'); bm.use_nodes = True; bm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.04, 0.04, 0.04, 1)
    bv = [(-1.62, 4.48, 4.405), (1.62, 4.48, 4.405), (1.62, 5.02, 4.405), (-1.62, 5.02, 4.405), (-1.62, 5.01, 0), (1.62, 5.01, 0), (1.62, 5.01, 4.405), (-1.62, 5.01, 4.405),
          (-0.9, -5.45, -0.002), (0.9, -5.45, -0.002), (0.9, -4.99, -0.002), (-0.9, -4.99, -0.002)]
    me = bpy.data.meshes.new('blockers'); me.from_pydata(bv, [], [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]); me.update(); me.materials.append(bm)
    bo = bpy.data.objects.new('blockers', me); sc.collection.objects.link(bo)
    pickle.dump(info, open('out/lmuv.pkl', 'wb'))
    # ---- light collections
    cols = {}
    for n in ('F', 'N', 'D', 'C'):
        c = bpy.data.collections.new('L' + n); sc.collection.children.link(c); cols[n] = c
    for k, (u, d, z, p) in enumerate([(-0.28, 0.2, 0.42, 150), (0.25, 0.15, 0.45, 150), (0.0, 0.05, 0.6, 120)]):
        add_light(cols['F'], 'fire%d' % k, 'POINT', wpos(0, u, d, z), (1.0, 0.42, 0.13), p, 0.14)
    add_light(cols['F'], 'fireglow', 'POINT', wpos(0, 0, 0.75, 0.25), (1.0, 0.35, 0.08), 60, 0.2)
    for k, l in enumerate(meta['lights']):
        add_light(cols['C'], 'candle%d' % k, 'POINT', l['p'], (1.0, 0.66, 0.36), 7.0 * l['size'], 0.025)
    pp = meta['potion']['p']; add_light(cols['C'], 'potion', 'POINT', (pp[0], -pp[2], pp[1] + 0.12), (0.25, 1.0, 0.45), 2.5, 0.08)
    add_light(cols['N'], 'moon', 'SUN', (0, 0, 20), (0.55, 0.72, 1.0), 0.5, to_source=dirv(**MOON), angle=1.2)
    add_light(cols['D'], 'sun', 'SUN', (0, 0, 20), (1.0, 0.86, 0.68), 14.0, to_source=dirv(**SUN_DAY), angle=1.6)
    for i in (1, 7):
        o = add_light(cols['D'], 'portal%d' % i, 'AREA', wpos(i, 0, -0.75, 2.1), (1, 1, 1), 1, size=(1.6, 3.1), portal=True)
        n_in = wallR(i) @ np.array([0, -1.0, 0]); o.rotation_euler = Vector(-n_in).to_track_quat('Z', 'Y').to_euler()
        o2 = add_light(cols['N'], 'portalN%d' % i, 'AREA', wpos(i, 0, -0.75, 2.1), (1, 1, 1), 1, size=(1.6, 3.1), portal=True); o2.rotation_euler = o.rotation_euler
    bpy.ops.wm.save_as_mainfile(filepath='/home/claude/work/build/out/room.blend')
    print('built', {o.name: len(o.data.polygons) for o in obs})

STATES = {  # which collections are on, world (sky, ground, strength)
    'F': (['F'], ((0, 0, 0), (0, 0, 0), 0.0)),
    'N': (['N', 'C'], ((0.010, 0.016, 0.035), (0.020, 0.030, 0.055), 1.0)),
    'D': (['D', 'C'], ((0.45, 0.62, 1.0), (0.95, 0.95, 1.0), 9.0)),
    'ALLN': (['F', 'N', 'C'], ((0.010, 0.016, 0.035), (0.020, 0.030, 0.055), 1.0)),
    'ALLD': (['F', 'D', 'C'], ((0.45, 0.62, 1.0), (0.95, 0.95, 1.0), 9.0)),
}
def set_state(sc, s):
    on, (sky, ground, st) = STATES[s]
    for n in ('F', 'N', 'D', 'C'):
        for o in bpy.data.collections['L' + n].objects: o.hide_render = n not in on
    world(sc, sky, ground, st)

def load():
    bpy.ops.wm.open_mainfile(filepath='/home/claude/work/build/out/room.blend'); sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.render.threads_mode = 'FIXED'; sc.render.threads = 2
    sc.cycles.max_bounces = 6; sc.cycles.diffuse_bounces = 5; sc.cycles.glossy_bounces = 1; sc.cycles.transmission_bounces = 1; sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
    sc.cycles.sample_clamp_indirect = 2.5; sc.cycles.use_adaptive_sampling = False; sc.cycles.use_light_tree = True
    return sc

def cam_at(sc, loc, look, fov=75, pano=False):
    cd = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cd); sc.collection.objects.link(co); sc.camera = co
    co.location = loc; d = Vector(look) - Vector(loc); co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    if pano:
        cd.type = 'PANO'; cd.panorama_type = 'EQUIRECTANGULAR'
    else: cd.lens_unit = 'FOV'; cd.angle = math.radians(fov)
    cd.clip_start = 0.02
    return co

def preview(state, name, loc=(0, -2.5, 1.6), look=(0, 3, 1.5), res=(960, 540), spp=48, fov=80, exposure=0.0):
    sc = load(); set_state(sc, state); cam_at(sc, loc, look, fov)
    sc.render.resolution_x, sc.render.resolution_y = res; sc.cycles.samples = spp; sc.cycles.use_denoising = True
    sc.view_settings.view_transform = 'Filmic' if 'Filmic' in [i.identifier for i in type(sc.view_settings).bl_rna.properties['view_transform'].enum_items] else 'AgX'
    sc.view_settings.exposure = exposure
    sc.render.filepath = '/home/claude/work/build/prev/%s.jpg' % name; sc.render.image_settings.file_format = 'JPEG'
    t = time.time(); bpy.ops.render.render(write_still=True); print('render', name, round(time.time() - t, 1), 's')

def bake(resA, resB, spp, only=None, resC=512, states='FND'):
    sc = load(); sc.cycles.samples = spp; sc.cycles.use_denoising = False
    bk = sc.render.bake; bk.use_pass_direct = True; bk.use_pass_indirect = True; bk.use_pass_color = False; bk.margin = 0; bk.use_clear = False; bk.target = 'IMAGE_TEXTURES'
    mat = bpy.data.materials['bakemat']; node = mat.node_tree.nodes['baketex']; mat.node_tree.nodes.active = node
    for atlas, res, obs in (('A', resA, ['A']), ('B', resB, ['B', 'Bd']), ('C', resC, ['C'])):
        if only and atlas not in only: continue
        if obs[0] not in bpy.data.objects: continue
        for st in ('F', 'N', 'D'):
            if st not in states: continue
            set_state(sc, st)
            img = bpy.data.images.new('lm_%s_%s' % (atlas, st), res, res, alpha=True, float_buffer=True); img.colorspace_settings.name = 'Non-Color'
            px = np.full((res * res, 4), -1.0, np.float32); px[:, 3] = 0; img.pixels.foreach_set(px.ravel())
            node.image = img
            t = time.time()
            for on in obs:
                ob = bpy.data.objects[on]
                for o in bpy.data.objects: o.select_set(False)
                ob.select_set(True); bpy.context.view_layer.objects.active = ob
                bpy.ops.object.bake(type='DIFFUSE', margin=0, use_clear=False)
            out = np.zeros(res * res * 4, np.float32); img.pixels.foreach_get(out); out = out.reshape(res, res, 4)
            np.save('out/lm_%s_%s.npy' % (atlas, st), out[:, :, :3].astype(np.float16))
            print('baked', atlas, st, res, round(time.time() - t, 1), 's', 'covered', float((out[:, :, 0] >= 0).mean()), flush=True)
            bpy.data.images.remove(img)

def probe():
    for st, nm in (('ALLN', 'night'), ('ALLD', 'day')):
        sc = load(); set_state(sc, st); cam_at(sc, (0, 0.3, 1.5), (0, 3, 1.5), pano=True)
        sc.render.resolution_x, sc.render.resolution_y = 512, 256; sc.cycles.samples = 96; sc.cycles.use_denoising = True
        sc.render.image_settings.file_format = 'OPEN_EXR'; sc.render.image_settings.color_depth = '16'
        sc.view_settings.view_transform = 'Standard'
        sc.render.filepath = '/home/claude/work/build/out/probe_%s.exr' % nm
        bpy.ops.render.render(write_still=True)

def rebake_subset(spp=128, states='ND', ids=None):
    """Re-bake only the parts touched by the two light leaks (roof zone, door recess) into the existing lightmaps, with blockers in place."""
    sc = reset()
    data = pickle.load(open('out/parts.pkl', 'rb')); parts = data['parts']; meta = data['meta']
    info = pickle.load(open('out/lmuv.pkl', 'rb'))
    def fix(it):
        if ids is not None: return it['id'] in ids
        v = it['m'].v
        if v[:, 2].min() >= 3.7: return True
        if v[:, 1].max() <= -4.96 and np.abs(v[:, 0]).max() <= 0.9: return True
        return False
    groups = {}
    for k, it in enumerate(parts):
        it['id'] = k
        if not it['bake']: continue
        atl = info[k][0]
        g = atl + ('fix' if (atl in 'AB' and fix(it)) else '')
        if it['node'] == 'chess': g = 'Bd'
        groups.setdefault(g, []).append(it)
    print({g: len(v) for g, v in groups.items()})
    mat = material()
    for g, gs in groups.items():
        ob, _ = make_mesh(g, gs); l = ob.data.uv_layers.new(name='lm'); uv = np.concatenate([info[it['id']][1] for it in gs]).astype(np.float32); l.data.foreach_set('uv', uv.ravel())
        ob.data.materials.append(mat)
        if g == 'Bd': ob.visible_shadow = False
    bm = bpy.data.materials.new('blk'); bm.use_nodes = True; bm.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.04, 0.04, 0.04, 1)
    bv = [(-1.62, 4.48, 4.405), (1.62, 4.48, 4.405), (1.62, 5.02, 4.405), (-1.62, 5.02, 4.405), (-1.62, 5.01, 0), (1.62, 5.01, 0), (1.62, 5.01, 4.405), (-1.62, 5.01, 4.405),
          (-0.9, -5.45, -0.002), (0.9, -5.45, -0.002), (0.9, -4.99, -0.002), (-0.9, -4.99, -0.002)]
    me = bpy.data.meshes.new('blockers'); me.from_pydata(bv, [], [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]); me.update(); me.materials.append(bm)
    sc.collection.objects.link(bpy.data.objects.new('blockers', me))
    cols = {}
    for n in ('F', 'N', 'D', 'C'):
        c = bpy.data.collections.new('L' + n); sc.collection.children.link(c); cols[n] = c
    for k, (u, d, z, p) in enumerate([(-0.28, 0.2, 0.42, 150), (0.25, 0.15, 0.45, 150), (0.0, 0.05, 0.6, 120)]):
        add_light(cols['F'], 'fire%d' % k, 'POINT', wpos(0, u, d, z), (1.0, 0.42, 0.13), p, 0.14)
    add_light(cols['F'], 'fireglow', 'POINT', wpos(0, 0, 0.75, 0.25), (1.0, 0.35, 0.08), 60, 0.2)
    for k, l in enumerate(meta['lights']): add_light(cols['C'], 'candle%d' % k, 'POINT', l['p'], (1.0, 0.66, 0.36), 7.0 * l['size'], 0.025)
    pp = meta['potion']['p']; add_light(cols['C'], 'potion', 'POINT', (pp[0], -pp[2], pp[1] + 0.12), (0.25, 1.0, 0.45), 2.5, 0.08)
    add_light(cols['N'], 'moon', 'SUN', (0, 0, 20), (0.55, 0.72, 1.0), 0.5, to_source=dirv(**MOON), angle=1.2)
    add_light(cols['D'], 'sun', 'SUN', (0, 0, 20), (1.0, 0.86, 0.68), 14.0, to_source=dirv(**SUN_DAY), angle=1.6)
    for i in (1, 7):
        o = add_light(cols['D'], 'portal%d' % i, 'AREA', wpos(i, 0, -0.75, 2.1), (1, 1, 1), 1, size=(1.6, 3.1), portal=True)
        n_in = wallR(i) @ np.array([0, -1.0, 0]); o.rotation_euler = Vector(-n_in).to_track_quat('Z', 'Y').to_euler()
        o2 = add_light(cols['N'], 'portalN%d' % i, 'AREA', wpos(i, 0, -0.75, 2.1), (1, 1, 1), 1, size=(1.6, 3.1), portal=True); o2.rotation_euler = o.rotation_euler
    sc.cycles.max_bounces = 6; sc.cycles.diffuse_bounces = 5; sc.cycles.glossy_bounces = 1; sc.cycles.transmission_bounces = 1; sc.cycles.caustics_reflective = False; sc.cycles.caustics_refractive = False
    sc.cycles.sample_clamp_indirect = 2.5; sc.cycles.use_adaptive_sampling = False; sc.cycles.use_light_tree = True
    sc.cycles.samples = spp; sc.cycles.use_denoising = False
    bk = sc.render.bake; bk.use_pass_direct = True; bk.use_pass_indirect = True; bk.use_pass_color = False; bk.margin = 0; bk.use_clear = False; bk.target = 'IMAGE_TEXTURES'
    node = mat.node_tree.nodes['baketex']; mat.node_tree.nodes.active = node
    import shutil
    for atl in 'AB':
        if atl + 'fix' not in groups: continue
        for st in states:
            set_state(sc, st)
            src = 'out/lm_%s_%s.npy' % (atl, st); shutil.copy(src, src.replace('.npy', '_prev.npy'))
            old = np.load(src).astype(np.float32); res = old.shape[0]
            img = bpy.data.images.new('lm', res, res, alpha=True, float_buffer=True); img.colorspace_settings.name = 'Non-Color'
            px = np.concatenate([old, np.zeros((res, res, 1), np.float32)], 2); img.pixels.foreach_set(px.ravel()); node.image = img
            for o in bpy.data.objects: o.select_set(False)
            ob = bpy.data.objects[atl + 'fix']; ob.select_set(True); bpy.context.view_layer.objects.active = ob
            t = time.time(); bpy.ops.object.bake(type='DIFFUSE', margin=0, use_clear=False)
            out = np.zeros(res * res * 4, np.float32); img.pixels.foreach_get(out); out = out.reshape(res, res, 4)[:, :, :3]
            np.save(src, out.astype(np.float16)); print('rebaked', atl, st, round(time.time() - t, 1), 's changed', float((np.abs(out - old).max(-1) > 1e-4).mean()), flush=True)
            bpy.data.images.remove(img)

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'build': build(len(sys.argv) > 2 and sys.argv[2] == 'reuse')
    elif cmd == 'preview':
        kw = {}
        if len(sys.argv) > 4: kw = json.loads(sys.argv[4])
        preview(sys.argv[2], sys.argv[3], **kw)
    elif cmd == 'bake': bake(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else None, 512, sys.argv[6] if len(sys.argv) > 6 else 'FND')
    elif cmd == 'probe': probe()
    elif cmd == 'rebake': rebake_subset()
    elif cmd == 'rebake_ids': rebake_subset(192, 'FND', set(json.load(open('out/fix_ids.json'))))
