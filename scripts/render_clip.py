"""Render the forward runs saved by clip_check.py: one panel per PD frequency, simulated skeleton (colored)
over the ForceBody reference (grey), with the measured ground reaction forces as arrows.

usage: MUJOCO_GL=egl python scripts/render_clip.py <model.xml> <trial.npz> <clip_check_out.npz> <out.mp4>
           [--wn 0 5 10 50] [--t0 0] [--t1 8] [--speed 1.0] [--fps 30]
The model lives in the ForceBody lab frame (y up); the scene is drawn z-up: (x, y, z) -> (x, -z, y).
"""
import argparse
import json
import os

import imageio.v2 as imageio
import mujoco
import numpy as np
from numpy.polynomial import polynomial as P
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("xml")
ap.add_argument("npz")
ap.add_argument("sim")
ap.add_argument("out")
ap.add_argument("--wn", type=float, nargs="*", default=None)
ap.add_argument("--t0", type=float, default=0.0)
ap.add_argument("--t1", type=float, default=None)
ap.add_argument("--speed", type=float, default=1.0, help="playback speed; < 1 is slow motion (frames are interpolated)")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--width", type=int, default=420)
ap.add_argument("--height", type=int, default=640)
ap.add_argument("--azimuth", type=float, default=140.0)
args = ap.parse_args()

meta = json.load(open(os.path.splitext(args.xml)[0] + ".json"))
names = meta["dof_names"]
n = len(names)
m = mujoco.MjModel.from_xml_path(args.xml)
d = mujoco.MjData(m)
adr = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in names])
coup = [(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, c["joint"])], names.index(c["driver"]), np.array(c["polycoef"])) for c in meta["couplings"]]
bid = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)

z = np.load(args.npz, allow_pickle=True)
q_ref = z["q_gt"].astype(np.float64)
F, C = z["grf"].astype(np.float64), z["cop"].astype(np.float64)
dt = float(z["dt"])
T = q_ref.shape[0]
sim = np.load(args.sim, allow_pickle=True)
if "frame0" in sim.files:  # clip_check dropped edge frames
    f0, f1 = int(sim["frame0"]), int(sim["frame1"])
    q_ref, F, C = q_ref[f0:f1], F[f0:f1], C[f0:f1]
    T = q_ref.shape[0]
if "q_ref" in sim.files:  # reference and cop as used by clip_check (e.g. moved to the belt frame)
    q_ref, C = sim["q_ref"].astype(np.float64), sim["cop_ref"].astype(np.float64)
wns = args.wn if args.wn is not None else sorted(float(k[4:]) for k in sim.files if k.startswith("q_wn"))
runs = []
for wn in wns:
    qs = sim[f"q_wn{wn:g}"].astype(np.float64)
    bad = np.where(~np.isfinite(qs).all(1) | (np.abs(qs).sum(1) == 0))[0]
    runs.append((wn, qs, int(bad[0]) if len(bad) else T))  # frames from `alive` on were never simulated

try:
    FONT = ImageFont.load_default(size=17)
except TypeError:  # older Pillow
    FONT = ImageFont.load_default()

TO_ZUP = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
# segments drawn as capsules: (body, local point) -> (body, local point)
SEG = []
for b in range(1, m.nbody):
    p = m.body_parentid[b]
    if p > 0:
        SEG.append((p, np.zeros(3), b, np.zeros(3)))
    if not np.any(m.body_parentid == b):  # leaf: extend through its centre of mass
        SEG.append((b, np.zeros(3), b, 2.0 * m.body_ipos[b]))
torso = bid("torso")
HEAD = (torso, 1.9 * m.body_ipos[torso])
SEG.append((torso, np.zeros(3), *HEAD))


def fk(q):
    Q = np.zeros(m.nq)
    Q[adr] = q
    for a, k, c in coup:
        Q[a] = P.polyval(q[k], c)
    d.qpos[:] = Q
    mujoco.mj_kinematics(m, d)
    X, Rm = d.xpos.copy(), d.xmat.reshape(-1, 3, 3).copy()
    pt = lambda b, loc: TO_ZUP @ (X[b] + Rm[b] @ loc)
    return [(pt(b0, l0), pt(b1, l1)) for b0, l0, b1, l1 in SEG], pt(*HEAD)


scene_xml = """<mujoco><visual><global offwidth="%d" offheight="%d"/><headlight ambient="0.45 0.45 0.45" diffuse="0.6 0.6 0.6"/></visual>
<asset><texture type="skybox" builtin="gradient" rgb1="0.96 0.97 0.98" rgb2="0.80 0.84 0.88" width="64" height="64"/><texture name="g" type="2d" builtin="checker" rgb1="0.86 0.87 0.88" rgb2="0.80 0.81 0.82" width="256" height="256"/>
<material name="g" texture="g" texuniform="true" texrepeat="1 1" reflectance="0"/></asset>
<worldbody><light name="sun" pos="0 0 4" dir="0 0 -1" diffuse="0.4 0.4 0.4" specular="0 0 0"/><geom type="plane" size="0 0 0.1" material="g"/></worldbody></mujoco>""" % (args.width, args.height)
sm = mujoco.MjModel.from_xml_string(scene_xml)
sd = mujoco.MjData(sm)
mujoco.mj_forward(sm, sd)
ren = mujoco.Renderer(sm, args.height, args.width)
cam = mujoco.MjvCamera()
cam.azimuth, cam.elevation, cam.distance = args.azimuth, -12.0, 3.4


def add(scn, gtype, a, b, width, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    mujoco.mjv_connector(g, gtype, width, a, b)
    scn.ngeom += 1


def sphere(scn, p, r, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, r), p, np.eye(3).flatten(), np.array(rgba, dtype=np.float32))
    scn.ngeom += 1


def panel(q_sim, q_r, f, c, label, dead):
    segs_r, head_r = fk(q_r)
    cam.lookat[:] = [segs_r[0][0][0], segs_r[0][0][1], 0.95]
    sm.light_pos[0] = [cam.lookat[0], cam.lookat[1], 4.0]  # keep the light (and shadows) over the walker
    mujoco.mj_forward(sm, sd)
    ren.update_scene(sd, cam)
    scn = ren.scene
    for a, b in segs_r:
        add(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, a, b, 0.012, (0.45, 0.45, 0.45, 0.55))
    sphere(scn, head_r, 0.07, (0.45, 0.45, 0.45, 0.55))
    if q_sim is not None:
        col = (0.85, 0.25, 0.2, 1.0) if dead else (0.16, 0.45, 0.8, 1.0)
        segs, head = fk(q_sim)
        for a, b in segs:
            add(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, a, b, 0.02, col)
        sphere(scn, head, 0.085, col)
    for fi, ci in zip(f, c):
        if np.linalg.norm(fi) > 1.0:
            add(scn, mujoco.mjtGeom.mjGEOM_ARROW, TO_ZUP @ ci, TO_ZUP @ (ci + fi / 1000.0), 0.012, (0.1, 0.65, 0.3, 1.0))
    img = Image.fromarray(ren.render())
    ImageDraw.Draw(img).text((10, 8), label, fill=(20, 20, 20), font=FONT)
    return np.asarray(img)


t1 = min(args.t1 if args.t1 is not None else (T - 1) * dt, (T - 1) * dt)
times = np.arange(args.t0, t1, args.speed / args.fps)
w = imageio.get_writer(args.out, fps=args.fps, quality=7, macro_block_size=2)
for tt in times:
    x = tt / dt
    i = min(int(x), T - 2)
    a = x - i
    lerp = lambda arr: (1 - a) * arr[i] + a * arr[i + 1]
    Fi, Ci = (F[i], C[i]) if a < 0.5 else (F[i + 1], C[i + 1])  # cop is 0 on no-force frames: never interpolate it
    frames = []
    for wn, qs, alive in runs:
        dead = i + 1 >= alive
        qsim = qs[alive - 1] if dead else lerp(qs)
        tag = f"PD wn = {wn:g} Hz   t = {tt:5.2f} s" + (f"\nDIVERGED at {alive*dt:.2f} s" if dead else "")
        frames.append(panel(qsim, lerp(q_ref), Fi, Ci, tag, dead))
    w.append_data(np.concatenate(frames, axis=1))
w.close()
print(f"wrote {args.out}: {len(times)} frames, {len(runs)} panels (grey = ForceBody reference, blue = simulation, red = frozen after divergence, green = measured GRF)")
