"""Forward-dynamics check of a ground model on the exported clip, before any training.

--kind contact (default): FBContactEnv, solver-based point contact per foot; each case is a pair  tc rho
                          (tc: contact time constant [s], rho: share of the measured vertical force the contact carries on the reference)
--kind soft:              FBGroundEnv, explicit load-scaled spring / damper; each case is a triple  kz cz ch
The first row is always the current environment (wrench by time, no feedback).

A) exactness: one step from every reference frame with and without the ground model must give the same state.
B) closed loop on the reference: paired torques + joint PD (zero action on the paired base); survival, tracking, drift of the
   centre of mass. The pelvis is never controlled, so its drift shows what the ground does.
C) recovery: start with the whole body shifted vertically by --dz and watch the height error of the centre of mass.

usage: python scripts/ground_check.py <model.xml> <clip.npz> [--kind contact --cases 0.02 0.9  0.05 0.9] [--wn 10] [--dz -0.02 0.02] [--t0 100]
"""
import argparse

import mujoco
import numpy as np

from rajagopal_forcebody.contact_env import FBContactEnv
from rajagopal_forcebody.env import UP, FBTrackEnv
from rajagopal_forcebody.ground_env import FBGroundEnv

ap = argparse.ArgumentParser()
ap.add_argument("xml")
ap.add_argument("clip")
ap.add_argument("--kind", default="contact", choices=["contact", "soft"])
ap.add_argument("--cases", type=float, nargs="*", default=None, help="contact: pairs tc rho; soft: triples kz cz ch")
ap.add_argument("--gpoint", default="cop", choices=["cop", "ankle"], help="soft only: foot point whose height drives the feedback")
ap.add_argument("--mu", type=float, default=0.0, help="contact only: friction coefficient; 0 = normal force only")
ap.add_argument("--point", default="ankle", choices=["ankle", "cop"], help="contact only: where the contact point sits on the foot: the ankle joint centre, or the sole point at the measured centre of pressure")
ap.add_argument("--wn", type=float, default=10.0, help="joint PD frequency [Hz]")
ap.add_argument("--free_pelvis", action="store_true", help="do not hold the pelvis. Default: a test-only PD (--wn_pelvis) holds the pelvis orientation and its horizontal position on the reference, so that the run does not end by tipping over; the pelvis height is always left free, so the vertical motion is decided by the ground model alone")
ap.add_argument("--wn_pelvis", type=float, default=5.0)
ap.add_argument("--dz", type=float, nargs="*", default=[-0.02, 0.02], help="vertical start offsets of the whole body [m] for test C")
ap.add_argument("--t0", type=int, default=100, help="start frame of test C")
args = ap.parse_args()
kw = dict(target_base="paired", wn=args.wn, rsi=False, horizon=10**9, term_pos=0.5)
if args.kind == "contact":
    vals = args.cases or [0.02, 0.9, 0.03, 0.9, 0.05, 0.9, 0.02, 0.5, 0.02, 1.0]
    CASES = [tuple(vals[i:i + 2]) for i in range(0, len(vals), 2)]
    label = lambda cs: f"tc {cs[0]:5.3f} rho {cs[1]:4.2f}"
    build = lambda cs: FBContactEnv(args.xml, args.clip, tc=cs[0], rho=cs[1], mu=args.mu, point=args.point, **kw)
else:
    vals = args.cases or [10, 0, 0, 10, 0.03, 0.03, 10, 0.1, 0.1, 20, 0.05, 0.05, 20, 0.1, 0.1, 30, 0.1, 0.1]
    CASES = [tuple(vals[i:i + 3]) for i in range(0, len(vals), 3)]
    label = lambda cs: f"kz {cs[0]:4.1f} cz {cs[1]:4.2f} ch {cs[2]:4.2f}"
    build = lambda cs: FBGroundEnv(args.xml, args.clip, ground=cs, gpoint=args.gpoint, **kw)
W = len(label(CASES[0]))
env0 = FBTrackEnv(args.xml, args.clip, **kw)
ENVS = [("current (no feedback)".ljust(W)[:max(W, 21)], env0)] + [(label(cs), build(cs)) for cs in CASES]
W = max(len(nm) for nm, _ in ENVS)
HOLD = [] if args.free_pelvis else [i for i in range(6) if i != 3 + UP]


def add_hold(env):
    """test harness only: PD on the pelvis orientation and horizontal position, added to the forces of the environment"""
    inner, wp = env._contact, 2 * np.pi * args.wn_pelvis

    def contact(t):
        out = inner(t)
        acc = np.zeros(env.m.nv)
        for i in HOLD:
            a = env.adr[i]
            acc[a] = wp**2 * (env.q_ref[t, i] - env.d.qpos[a]) + 2 * wp * (env.qd_ref[t, i] - env.d.qvel[a])
        f = np.zeros(env.m.nv)
        mujoco.mj_mulM(env.m, env.d, f, acc)      # forces on all coordinates that give the whole body this pelvis acceleration
        return out + f

    env._contact = contact


if HOLD:
    for _, env in ENVS:
        add_hold(env)
T, dt = env0.T, env0.dt
ZERO = np.zeros(env0.action_space.shape)
d2 = mujoco.MjData(env0.m)
com_ref = np.zeros((T, 3))
for t in range(T):
    d2.qpos[:], d2.qvel[:] = env0.qpos_ref[t], env0.qvel_ref[t]
    mujoco.mj_kinematics(env0.m, d2); mujoco.mj_comPos(env0.m, d2)
    com_ref[t] = d2.subtree_com[0]
HOR = [i for i in range(3) if i != UP]
bw = env0.m.body_mass.sum() * 9.81
pel = "free" if args.free_pelvis else f"orientation and horizontal position held by a test PD at {args.wn_pelvis:g} Hz, height free"
extra = f" (point {args.point}, mu {args.mu:g})" if args.kind == "contact" else ""
print(f"clip: {T} frames, {dt*1e3:.0f} ms, body weight {bw:.0f} N; ground model: {args.kind}{extra}; joint PD {args.wn:g} Hz on the paired base, zero action; pelvis: {pel}")

if args.kind == "contact":
    print("\n[calibration] what the solver contact carries on the reference (loaded frames)")
    print(f"  {'':{W}} | {'share of measured Fz: median':>28} {'10th pct':>9} {'90th pct':>9} | {'penetration [mm]: median':>24} {'max':>6} | {'left by time, min Fz [N]':>24} | {'friction/normal on ref: 90th pct':>32}")
    for nm, env in ENVS[1:]:
        on = env.c_on
        share = (env.c_f[..., UP] / np.maximum(env.FW[:, :, UP].T, 1e-9))[on]
        ratio = (np.linalg.norm(env.c_f[..., HOR], axis=-1) / np.maximum(env.c_f[..., UP], 1e-9))[on & (env.c_f[..., UP] > 1.0)]
        print(f"  {nm:{W}} | {np.median(share):28.2f} {np.percentile(share, 10):9.2f} {np.percentile(share, 90):9.2f} | {np.median(env.c_pen[on])*1e3:24.2f} {env.c_pen[on].max()*1e3:6.2f} | {env.FWc[:, :, UP].min():24.1f} | {np.percentile(ratio, 90) if len(ratio) else np.nan:32.2f}")

print("\n[A] exactness on the reference: largest difference after one step, ground model minus current environment, over all frames")
for nm, env in ENVS[1:]:
    wq, wv = 0.0, 0.0
    for t in range(0, T - 1):
        env0.reset(options={"t0": t}); env.reset(options={"t0": t})
        env0.step(ZERO); env.step(ZERO)
        wq, wv = max(wq, float(np.abs(env.d.qpos - env0.d.qpos).max())), max(wv, float(np.abs(env.d.qvel - env0.d.qvel).max()))
    print(f"  {nm:{W}}: position {wq:.1e}, velocity {wv:.1e}")


def run(env, t0, shift=0.0):
    env.reset(options={"t0": t0})
    if shift:
        env.d.qpos[env.adr[3 + UP]] += shift
        mujoco.mj_forward(env.m, env.d)
    n_, err, ez, eh = 0, [], [], []
    while True:
        _, _, term, trunc, info = env.step(ZERO)
        n_ += 1
        if term:
            break
        e = info["com"] - com_ref[env.t]
        err.append(info["err_rot_deg"]); ez.append(e[UP]); eh.append(np.linalg.norm(e[HOR]))
        if trunc:
            break
    return n_, np.array(err), np.array(ez), np.array(eh), info.get("fail", "-")


f_ = lambda x, w, p: f"{x:{w}.{p}f}" if np.isfinite(x) else f"{'-':>{w}}"
print("\n[B] closed loop from frame 0 on the reference")
print(f"  {'':{W}} | {'survived':>9} | {'joint max [deg]: mean':>21} {'max':>6} | {'COM height error [mm]: end':>26} {'max |.|':>8} | {'COM horizontal [mm]: end':>24}")
for nm, env in ENVS:
    n_, err, ez, eh, fail = run(env, 0)
    g = lambda a, fn: fn(a) if len(a) else np.nan
    print(f"  {nm:{W}} | {n_*dt:8.2f}s | {f_(g(err, np.mean), 21, 3)} {f_(g(err, np.max), 6, 2)} | {f_(g(ez, lambda a: a[-1]) * 1e3, 26, 1)} {f_(g(ez, lambda a: np.abs(a).max()) * 1e3, 8, 1)} | {f_(g(eh, lambda a: a[-1]) * 1e3, 24, 1)}" + (f"   (failed: {fail})" if n_ < T - 1 else ""))

MARK = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
for dz in args.dz:
    print(f"\n[C] start at frame {args.t0} with the whole body shifted by {dz*1e3:+.0f} mm: height error of the centre of mass [mm] after")
    print(f"  {'':{W}} | " + " ".join(f"{str(x) + ' s':>7}" for x in MARK) + f" | {'survived':>9} {'joint max [deg]':>15}")
    for nm, env in ENVS:
        n_, err, ez, eh, fail = run(env, args.t0, shift=dz)
        cells = " ".join(f"{ez[int(round(x / dt)) - 1]*1e3:7.1f}" if int(round(x / dt)) - 1 < len(ez) else f"{'-':>7}" for x in MARK)
        print(f"  {nm:{W}} | {cells} | {n_*dt:8.2f}s {f_(err.max() if len(err) else np.nan, 15, 2)}" + (f"   (failed: {fail})" if n_ < T - 1 - args.t0 else ""))
