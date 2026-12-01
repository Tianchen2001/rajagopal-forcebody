"""Clip-level checks of the MJCF twin against ForceBody labels.

1) inverse: mj_inverse on (q_gt, qd_gt, qdd_gt) with the measured wrench vs tau_selfconsistent (37 columns).
2) forward: feed-forward label torques (incl. the 6 root residual columns) + measured wrench (time-indexed),
   plus a computed-torque PD on the 37 coordinates: u = M(q) (kp e + kd de), kp = (2 pi wn)^2; wn = 0 is pure open loop.

usage: python scripts/clip_check.py <model.xml> <trial.npz> [--wn 0 2 5 10 20 50] [--out out.npz]
"""
import argparse
import json
import os

import mujoco
import numpy as np
from numpy.polynomial import polynomial as P

ap = argparse.ArgumentParser()
ap.add_argument("xml")
ap.add_argument("npz")
ap.add_argument("--wn", type=float, nargs="*", default=[0.0, 2.0, 5.0, 10.0, 20.0, 50.0])
ap.add_argument("--zeta", type=float, default=1.0)
ap.add_argument("--substeps", type=int, default=10)
ap.add_argument("--wn_locked", type=float, default=50.0, help="PD frequency for coordinates that are constant in the clip (locked in the osim); 0 = treat like the others")
ap.add_argument("--integrator", default="RK4", choices=["Euler", "RK4", "implicitfast"])
ap.add_argument("--skip", type=int, default=-1, help="frames dropped at each end of the clip; -1 (default) drops the leading and trailing frames that ForceBody flags as not tau_frame_ok (edge frames are not usable: qd_gt is exactly 0 on frame 0)")
ap.add_argument("--regen", action="store_true", help="control experiment: replace qd/qdd by derivatives of a cubic spline through q_gt and regenerate the feed-forward torques with this model's own inverse dynamics at every sim step (zero model mismatch, zero q/qdd inconsistency)")
ap.add_argument("--belt", default="none", choices=["none", "auto"], help="auto: estimate the treadmill belt velocity from the stance feet and move the clip to the belt frame (overground walking)")
ap.add_argument("--belt_v", type=float, nargs=3, default=None, help="belt velocity in the lab frame [m/s], overrides --belt auto")
ap.add_argument("--out", default=None)
args = ap.parse_args()

meta = json.load(open(os.path.splitext(args.xml)[0] + ".json"))
names = meta["dof_names"]
n = len(names)
m = mujoco.MjModel.from_xml_path(args.xml)
d = mujoco.MjData(m)
jid = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)
adr = np.array([m.jnt_dofadr[jid(nm)] for nm in names])
coup = [(m.jnt_dofadr[jid(c["joint"])], names.index(c["driver"]), np.array(c["polycoef"])) for c in meta["couplings"]]
act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, nm if i >= 6 else "residual_" + nm) for i, nm in enumerate(names)])

z = np.load(args.npz, allow_pickle=True)
q, qd, qdd = (z[k].astype(np.float64) for k in ("q_gt", "qd_gt", "qdd_gt"))
F, C, M = (z[k].astype(np.float64) for k in ("grf", "cop", "contact_torque"))
tau = z["tau_selfconsistent"].astype(np.float64)
ok = z["tau_frame_ok"].astype(bool)
dt = float(z["dt"])
T = q.shape[0]
bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, str(b)) for b in z["contact_bodies"]]
if args.skip < 0:
    f0, f1 = int(np.argmax(ok)), T - int(np.argmax(ok[::-1]))
else:
    f0, f1 = args.skip, T - args.skip
keep = slice(f0, f1)
q, qd, qdd, F, C, M, tau, ok = (x[keep] for x in (q, qd, qdd, F, C, M, tau, ok))
print(f"using frames {f0}..{f1 - 1} of {T} ({f0} dropped at the start, {T - f1} at the end): {(f1 - f0) * dt:.2f} s")
T = q.shape[0]

# ---- optional: treadmill -> overground (Galilean change of frame; forces, torques and accelerations are unchanged) ----
v_belt = None
if args.belt_v is not None or args.belt == "auto":
    slides = adr[3:6]
    A = np.stack([m.jnt_axis[np.where(m.jnt_dofadr == a)[0][0]] for a in slides], axis=1)  # root slide axes are world-fixed
    if args.belt_v is not None:
        v_belt = np.array(args.belt_v)
    else:
        # Velocity of the foot material point that sits at the centre of pressure, on loaded frames.
        # (The calcn origin itself is biased: the heel lifts and swings forward during roll-over.)
        bw = m.body_mass.sum() * 9.81
        vel = []
        for c, b in enumerate(bodies):
            X, Rm = np.zeros((T, 3)), np.zeros((T, 3, 3))
            for t in range(T):
                d.qpos[:] = 0
                d.qpos[adr] = q[t]
                mujoco.mj_kinematics(m, d)
                X[t], Rm[t] = d.xpos[b], d.xmat[b].reshape(3, 3)
            for t in range(1, T - 1):
                if np.linalg.norm(F[t, c]) > 0.5 * bw:
                    loc = Rm[t].T @ (C[t, c] - X[t])
                    vel.append(((X[t + 1] + Rm[t + 1] @ loc) - (X[t - 1] + Rm[t - 1] @ loc)) / (2 * dt))
        vel = np.array(vel)
        v_raw = np.median(vel, axis=0)
        v_belt = v_raw * np.array([1.0, 0.0, 1.0])  # the lab y axis is vertical: keep the belt velocity in the ground plane
        print(f"belt velocity from {len(vel)} loaded-foot samples (foot point at the CoP): raw {np.round(v_raw, 4)} m/s, sample std {np.round(vel.std(0), 3)}")
        print(f"   used (vertical component dropped): {np.round(v_belt, 4)} m/s, speed {np.linalg.norm(v_belt):.4f}")
        for k in ("speed_nominal_mps", "speed_mps", "addb_belt_speed_mps", "belt_vx_mps"):
            if k in z.files:
                print(f"   npz {k}: {float(z[k]):.4f}")
    tt = np.arange(T)[:, None] * dt
    shift = -v_belt[None, :] * tt  # the belt frame moves with the belt, so the body moves by -v_belt * t in it
    dq = np.linalg.solve(A, np.eye(3))
    q, qd = q.copy(), qd.copy()
    q[:, 3:6] += shift @ dq.T
    qd[:, 3:6] += (-v_belt) @ dq.T
    loaded = np.any(F != 0, axis=2) | np.any(M != 0, axis=2)
    C = np.where(loaded[..., None], C + shift[:, None, :], C)
    print(f"clip moved to the belt frame: pelvis travels {np.linalg.norm(shift[-1]):.2f} m in {T*dt:.2f} s")

# Wrench about the world origin. cop is stored as 0 on frames without force, so cop must never be interpolated:
# force and origin moment are linear in the wrench and interpolate correctly across contact on/off.
MO = M + np.cross(C, F)


def expand(q, qd, qdd=None):
    Q, V, A, G = np.zeros(m.nv), np.zeros(m.nv), np.zeros(m.nv), np.zeros((m.nv, n))
    Q[adr], V[adr] = q, qd
    G[adr, np.arange(n)] = 1.0
    if qdd is not None:
        A[adr] = qdd
    for a, k, c in coup:
        d1, d2 = P.polyval(q[k], P.polyder(c)), P.polyval(q[k], P.polyder(c, 2))
        Q[a], V[a], G[a, k] = P.polyval(q[k], c), d1 * qd[k], d1
        if qdd is not None:
            A[a] = d1 * qdd[k] + d2 * qd[k] ** 2
    return Q, V, A, G


def wrench_qfrc(f, mo):
    """generalized force of the measured wrench (force + moment about the world origin) at the current d.qpos"""
    out = np.zeros(m.nv)
    for b, fi, mi in zip(bodies, f, mo):
        if np.any(fi) or np.any(mi):
            mujoco.mj_applyFT(m, d, fi, mi, np.zeros(3), b, out)
    return out


GROUPS = {"rootM": [0, 1, 2], "rootF": [3, 4, 5], "leg": [i for i, nm in enumerate(names) if nm.split("_")[0] in ("hip", "knee", "ankle")], "rest": [i for i, nm in enumerate(names) if i >= 6 and nm.split("_")[0] not in ("hip", "knee", "ankle")]}

# ---- 1) inverse ---------------------------------------------------------------------------
m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_EQUALITY | mujoco.mjtDisableBit.mjDSBL_CONTACT
tau_mj = np.zeros((T, n))
for t in range(T):
    Q, V, A, G = expand(q[t], qd[t], qdd[t])
    d.qpos[:], d.qvel[:], d.qacc[:] = Q, V, A
    mujoco.mj_inverse(m, d)
    tau_mj[t] = G.T @ (d.qfrc_inverse - wrench_qfrc(F[t], MO[t]))
err = tau_mj - tau
print("[inverse] mj_inverse vs tau_selfconsistent (tau_frame_ok frames)")
for g, idx in GROUPS.items():
    e = err[ok][:, idx]
    print(f"  {g:6s} rmse {np.sqrt((e**2).mean()):8.4f}  max {np.abs(e).max():8.4f}  label rms {np.sqrt((tau[ok][:, idx]**2).mean()):8.3f}")

# ---- optional control: fully self-consistent feed-forward ------------------------------------
tau_sub = None
if args.regen:
    from scipy.interpolate import CubicSpline

    tgrid = np.arange(T) * dt
    spl = CubicSpline(tgrid, q, axis=0)
    qdd_data = qdd
    qd, qdd = spl(tgrid, 1), spl(tgrid, 2)
    tau_sub = np.zeros((T - 1, args.substeps, n))
    q_sub, qd_sub = np.zeros((T - 1, args.substeps, n)), np.zeros((T - 1, args.substeps, n))
    for t in range(T - 1):
        for k in range(args.substeps):
            a = k / args.substeps
            ts = tgrid[t] + a * dt
            q_sub[t, k], qd_sub[t, k] = spl(ts), spl(ts, 1)
            Q, V, A, G = expand(q_sub[t, k], qd_sub[t, k], spl(ts, 2))
            d.qpos[:], d.qvel[:], d.qacc[:] = Q, V, A
            mujoco.mj_inverse(m, d)
            tau_sub[t, k] = G.T @ (d.qfrc_inverse - wrench_qfrc((1 - a) * F[t] + a * F[t + 1], (1 - a) * MO[t] + a * MO[t + 1]))
    dtau = tau_sub[:, 0] - tau[:-1]
    print("\n[regen] feed-forward regenerated from spline(q_gt) with this model: regenerated minus label torque (all frames)")
    for g, idx in GROUPS.items():
        print(f"  {g:6s} rms diff {np.sqrt((dtau[:, idx]**2).mean()):8.3f}  label rms {np.sqrt((tau[:-1][:, idx]**2).mean()):8.3f}")
    print(f"  qdd: corr(spline, qdd_gt) = {np.corrcoef(qdd[:, 6:].ravel(), qdd_data[:, 6:].ravel())[0, 1]:.4f}")
    tau = np.concatenate([tau_sub[:, 0], tau_sub[-1:, -1]])

# ---- 2) forward ---------------------------------------------------------------------------
m.opt.disableflags = int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
h = dt / args.substeps
m.opt.timestep = h
m.opt.integrator = {"Euler": mujoco.mjtIntegrator.mjINT_EULER, "RK4": mujoco.mjtIntegrator.mjINT_RK4, "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST}[args.integrator]
Q0, V0, _, G0 = expand(q[0], qd[0])
d.qpos[:], d.qvel[:] = Q0, V0
mujoco.mj_forward(m, d)


def reduced_mass():
    """mass matrix on the 37 ForceBody coordinates at the current state (dependent knee joints eliminated)"""
    _, _, _, G = expand(d.qpos[adr], d.qvel[adr])
    MG = np.zeros((m.nv, n))
    for i in range(n):
        col = np.zeros(m.nv)
        mujoco.mj_mulM(m, d, col, np.ascontiguousarray(G[:, i]))
        MG[:, i] = col
    return G.T @ MG


ROT = [i for i in range(n) if i not in (3, 4, 5)]
LOCKED = [i for i in range(n) if np.ptp(q[:, i]) < 1e-6]
print(f"\nlocked coordinates (constant in the clip, held with wn {args.wn_locked} Hz): {', '.join(names[i] for i in LOCKED) or 'none'}")
print(f"[forward] feed-forward {'regenerated torques' if args.regen else 'labels'} + measured wrench, PD wn [Hz] (zeta {args.zeta}), {args.integrator}, dt {h*1e3:.2f} ms, {T*dt:.2f} s")
print(f"  {'wn':>4} {'survived':>9} | {'joint rms':>10} {'joint max':>10} {'root pos rms':>13} | PD torque rms / label rms: " + " ".join(f"{g:>13}" for g in GROUPS))
res = {}
for wn in args.wn:
    w = np.full(n, 2 * np.pi * wn)
    if args.wn_locked > 0:
        w[LOCKED] = 2 * np.pi * args.wn_locked
    kp, kd = w**2, 2 * args.zeta * w
    use_pd = np.any(w > 0)
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = Q0, V0
    qs, pd = np.zeros((T, n)), np.zeros((T, n))
    alive, worst = T, "-"
    for t in range(T - 1):
        mujoco.mj_forward(m, d)
        Mred = reduced_mass() if use_pd else None
        for k in range(args.substeps):
            a = k / args.substeps
            lerp = lambda x: (1 - a) * x[t] + a * x[t + 1]
            # cubic Hermite reference between frames (linear interpolation of q leaves an O(dt^2) position error that kp amplifies)
            q_ref = (2 * a**3 - 3 * a**2 + 1) * q[t] + (a**3 - 2 * a**2 + a) * dt * qd[t] + (-2 * a**3 + 3 * a**2) * q[t + 1] + (a**3 - a**2) * dt * qd[t + 1]
            qd_ref = ((6 * a**2 - 6 * a) * q[t] + (3 * a**2 - 4 * a + 1) * dt * qd[t] + (-6 * a**2 + 6 * a) * q[t + 1] + (3 * a**2 - 2 * a) * dt * qd[t + 1]) / dt
            if tau_sub is not None:
                q_ref, qd_ref = q_sub[t, k], qd_sub[t, k]
            u_pd = Mred @ (kp * (q_ref - d.qpos[adr]) + kd * (qd_ref - d.qvel[adr])) if use_pd else np.zeros(n)
            d.ctrl[act] = (tau_sub[t, k] if tau_sub is not None else lerp(tau)) + u_pd
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)  # mj_applyFT needs up-to-date Jacobians
            d.qfrc_applied[:] = wrench_qfrc(lerp(F), lerp(MO))
            mujoco.mj_step(m, d)
        qs[t + 1], pd[t + 1] = d.qpos[adr], u_pd
        if not np.all(np.isfinite(d.qpos)) or np.abs(d.qpos[adr][ROT] - q[t + 1][ROT]).max() > 1.0 or np.abs(d.qpos[adr][3:6] - q[t + 1][3:6]).max() > 0.5:
            alive, worst = t + 1, names[int(np.nanargmax(np.abs(np.nan_to_num(d.qpos[adr] - q[t + 1], nan=1e9))))]
            break
    qs[0] = q[0]
    sl = slice(0, alive)
    je = np.degrees(qs[sl][:, ROT] - q[sl][:, ROT])
    pe = (qs[sl][:, 3:6] - q[sl][:, 3:6]) * 1e3
    ratios = " ".join(f"{np.sqrt((pd[sl][:, idx]**2).mean()):6.2f}/{np.sqrt((tau[sl][:, idx]**2).mean()):6.2f}" for idx in GROUPS.values())
    print(f"  {wn:4.1f} {alive*dt:8.2f}s | {np.sqrt((je**2).mean()):8.3f}deg {np.abs(je).max():8.3f}deg {np.sqrt((pe**2).mean()):11.2f}mm | {ratios}" + (f"  (diverged first: {worst})" if alive < T else ""))
    res[f"q_wn{wn:g}"], res[f"pd_wn{wn:g}"] = qs, pd
if args.out:
    np.savez(args.out, frame0=f0, frame1=f1, tau_mj=tau_mj, dof_names=np.array(names), q_ref=q, cop_ref=C, v_belt=np.zeros(3) if v_belt is None else v_belt, **res)
    print("saved", args.out)
