"""Clip-level checks of the MJCF twin against ForceBody labels.

1) inverse: mj_inverse on (q_gt, qd_gt, qdd_gt) with the measured wrench vs tau_selfconsistent (37 columns).
2) forward: feed-forward label torques (incl. the 6 root residual columns) + measured wrench (time-indexed),
   plus a computed-torque PD on the 37 coordinates: u = M(q) (kp e + kd de), kp = (2 pi wn)^2; wn = 0 is pure open loop.

usage: python scripts/clip_check.py <model.xml> <trial.npz> [--regen | --paired | --onestep] [--substeps 1] [--wn 0 2 5 10] [--out out.npz]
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
ap.add_argument("--wn", type=float, nargs="*", default=[0.0, 2.0, 5.0, 10.0])
ap.add_argument("--zeta", type=float, default=1.0)
ap.add_argument("--substeps", type=int, default=1, help="sim steps per data frame; 1 (default) = the physics step equals the ForceBody frame interval, so nothing is interpolated")
ap.add_argument("--wn_locked", type=float, default=50.0, help="PD frequency for coordinates that are constant in the clip (locked in the osim); 0 = treat like the others")
ap.add_argument("--integrator", default="Euler", choices=["Euler", "RK4", "implicitfast"])
ap.add_argument("--skip", type=int, default=-1, help="frames dropped at each end of the clip; -1 (default) drops the leading and trailing frames that ForceBody flags as not tau_frame_ok (edge frames are not usable: qd_gt is exactly 0 on frame 0)")
ap.add_argument("--regen", action="store_true", help="control experiment: replace qd/qdd by derivatives of a cubic spline through q_gt and regenerate the feed-forward torques with this model's own inverse dynamics at every sim step (zero model mismatch, zero q/qdd inconsistency)")
ap.add_argument("--onestep", action="store_true", help="one-step analysis at the data rate (h = dt, no accumulation, no interpolation): from the reference state of every frame, apply that frame's force for one step of --integrator and compare with the next frame; then exit")
ap.add_argument("--paired", action="store_true", help="feed-forward paired with --integrator at the sim step: on every step the force (held constant over the step, as the integrator does) is solved so that the integrator lands exactly on the next reference position; wn = 0 is then run with no PD at all, and an extra run drives all 47 coordinates (exact closure)")
ap.add_argument("--preload", action="store_true", help="knee constraint preload (knee equality stays on): the knee follower joints receive the force inverse dynamics assigns to them, and the knee hinge torque is reduced by the same amount mapped through the coupling slope at the CURRENT knee angle, so the net torque on every ForceBody coordinate is unchanged in any state")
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
tau_label = tau.copy()   # ForceBody labels, kept because --regen / --paired replace tau with their own feed-forward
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
FOL = np.array([a for a, _, _ in coup], dtype=int)   # dof addresses of the knee follower joints
fol_lab = np.zeros((T, len(FOL)))                   # force inverse dynamics assigns to them (labels variant)
fol_sub = None
for t in range(T):
    Q, V, A, G = expand(q[t], qd[t], qdd[t])
    d.qpos[:], d.qvel[:], d.qacc[:] = Q, V, A
    mujoco.mj_inverse(m, d)
    full_t = d.qfrc_inverse - wrench_qfrc(F[t], MO[t])
    tau_mj[t] = G.T @ full_t
    fol_lab[t] = full_t[FOL]
err = tau_mj - tau
print("[inverse] mj_inverse vs tau_selfconsistent (tau_frame_ok frames)")
for g, idx in GROUPS.items():
    e = err[ok][:, idx]
    print(f"  {g:6s} rmse {np.sqrt((e**2).mean()):8.4f}  max {np.abs(e).max():8.4f}  label rms {np.sqrt((tau[ok][:, idx]**2).mean()):8.3f}")

# ---- pairing: force sequence that makes the chosen integrator reproduce a position sequence exactly ----------
NOEQ = int(mujoco.mjtDisableBit.mjDSBL_EQUALITY | mujoco.mjtDisableBit.mjDSBL_CONTACT)
INTEG = {"Euler": mujoco.mjtIntegrator.mjINT_EULER, "RK4": mujoco.mjtIntegrator.mjINT_RK4, "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST}[args.integrator]


def pair_sequence(qseq, v0, hs):
    """Shooting, one step at a time, on all coordinates (knee followers on their polynomials, equality off).
    From the state reached so far, find the generalized force f (constant over the step) such that one step of the
    integrator lands on the next position. Returns f per step (total force, measured wrench included), the realized
    full-coordinate velocities, and the residual position error per step."""
    K = len(qseq) - 1
    m.opt.disableflags, m.opt.timestep, m.opt.integrator = NOEQ, hs, INTEG
    gain = 1.0 if args.integrator == "Euler" else 2.0   # position gained per unit acceleration: h^2 (semi-implicit Euler) or h^2 / 2
    Qs = np.stack([expand(qq, np.zeros(n))[0] for qq in qseq])
    Q, V, _, _ = expand(qseq[0], v0)
    f = np.zeros(m.nv)
    fs, Vs, res = np.zeros((K, m.nv)), np.zeros((K + 1, m.nv)), np.zeros(K)
    Vs[0] = V
    for k in range(K):
        for it in range(12):
            mujoco.mj_resetData(m, d)
            d.qpos[:], d.qvel[:], d.qfrc_applied[:] = Q, V, f
            mujoco.mj_step(m, d)
            e = Qs[k + 1] - d.qpos
            if np.abs(e).max() < 1e-13:
                break
            mujoco.mj_resetData(m, d)
            d.qpos[:], d.qvel[:] = Q, V
            mujoco.mj_forward(m, d)
            df = np.zeros(m.nv)
            mujoco.mj_mulM(m, d, df, np.ascontiguousarray(gain * e / hs**2))
            f = f + df
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qfrc_applied[:] = Q, V, f
        mujoco.mj_step(m, d)
        fs[k], res[k] = f, np.abs(Qs[k + 1] - d.qpos).max()
        Q, V = Qs[k + 1].copy(), d.qvel.copy()     # continue from the exact target position with the velocity the integrator produced
        Vs[k + 1] = V
    return fs, Vs, res


def ext_at(qr, f, mo):
    """generalized force of the measured wrench at a reference configuration"""
    d.qpos[:] = expand(qr, np.zeros(n))[0]
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    return wrench_qfrc(f, mo)


# ---- optional: one-step analysis at the data rate ---------------------------------------------
if args.onestep:
    from scipy.interpolate import CubicSpline

    spl = CubicSpline(np.arange(T) * dt, q, axis=0)
    vs, as_ = spl(np.arange(T) * dt, 1), spl(np.arange(T) * dt, 2)
    SETS = {"trans mm": ([3, 4, 5], 1e3), "pelvis deg": ([0, 1, 2], 180 / np.pi), "leg deg": (GROUPS["leg"], 180 / np.pi), "rest deg": (GROUPS["rest"], 180 / np.pi)}
    fr = np.arange(1, T - 1)
    use = ok[fr] & ok[fr + 1]
    Gs = np.stack([expand(q[t], np.zeros(n))[3] for t in range(T)])
    fp, Vp, resp = pair_sequence(q, vs[0], dt)
    m.opt.disableflags, m.opt.timestep, m.opt.integrator = NOEQ, dt, INTEG
    rows = {}
    for label, v_, a_ in (("labels: FB qd_gt, qdd_gt", qd, qdd), ("regen: spline derivatives", vs, as_)):
        eq_, ev_, tv = np.zeros((T, n)), np.zeros((T, n)), np.zeros((T, n))
        for t in fr:
            Q, V, A, G = expand(q[t], v_[t], a_[t])
            mujoco.mj_resetData(m, d)
            d.qpos[:], d.qvel[:], d.qacc[:] = Q, V, A
            mujoco.mj_inverse(m, d)
            f = d.qfrc_inverse.copy()   # total generalized force of this frame (joint torques + residual + measured wrench)
            tv[t] = G.T @ (f - wrench_qfrc(F[t], MO[t]))
            d.qpos[:], d.qvel[:], d.qfrc_applied[:] = Q, V, f
            mujoco.mj_step(m, d)
            eq_[t], ev_[t] = d.qpos[adr] - q[t + 1], d.qvel[adr] - v_[t + 1]
        rows[label] = (eq_[fr][use], ev_[fr][use], tv[fr][use])
    eq_, tv = np.zeros((T, n)), np.zeros((T, n))
    for t in fr:   # paired: the one-step error is the residual of the pairing itself
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qfrc_applied[:] = expand(q[t], np.zeros(n))[0], Vp[t], fp[t]
        mujoco.mj_step(m, d)
        eq_[t] = d.qpos[adr] - q[t + 1]
        tv[t] = Gs[t].T @ (fp[t] - ext_at(q[t], F[t], MO[t]))
    rows[f"paired with {args.integrator}"] = (eq_[fr][use], None, tv[fr][use])
    W = max(len(k) for k in rows)
    print(f"\n[one step] {args.integrator}, h = dt = {dt*1e3:.2f} ms, {use.sum()} frames (tau_frame_ok on the frame and the next), all {m.nv} coordinates driven, no feedback, no interpolation")
    print("position error after one step: rms (max)")
    print(f"  {'':>{W}} " + " ".join(f"{k:>22}" for k in SETS))
    for label, (e_, _, _) in rows.items():
        print(f"  {label:>{W}} " + " ".join(f"{np.sqrt((e_[:, i]**2).mean())*sc:>11.2e} ({np.abs(e_[:, i]).max()*sc:8.1e})" for i, sc in SETS.values()))
    print("velocity error after one step: rms, deg/s (mm/s for translation), against the same source's velocity on the next frame")
    for label, (_, e_, _) in rows.items():
        if e_ is not None:
            print(f"  {label:>{W}} " + " ".join(f"{np.sqrt((e_[:, i]**2).mean())*sc:>22.3e}" for i, sc in SETS.values()))
    lab = tau[fr][use]
    print("feed-forward torque minus the FB label at the 100 Hz frames: rms")
    print(f"  {'':>{W}} " + " ".join(f"{g:>10}" for g in GROUPS) + "   (label rms: " + ", ".join(f"{g} {np.sqrt((lab[:, idx]**2).mean()):.1f}" for g, idx in GROUPS.items()) + ")")
    for label, (_, _, tv) in rows.items():
        print(f"  {label:>{W}} " + " ".join(f"{np.sqrt(((tv - lab)[:, idx]**2).mean()):>10.3f}" for idx in GROUPS.values()))
    vdiff = (Vp[:, adr] - vs)[fr][use]
    print(f"paired: velocity the integrator carries vs spline velocity of q_gt, rms deg/s: " + " ".join(f"{k} {np.sqrt((vdiff[:, i]**2).mean())*sc:.3f}" for k, (i, sc) in SETS.items()))
    raise SystemExit

# ---- optional control: fully self-consistent feed-forward ------------------------------------
tau_sub = None
if args.regen:
    from scipy.interpolate import CubicSpline

    tgrid = np.arange(T) * dt
    spl = CubicSpline(tgrid, q, axis=0)
    qdd_data = qdd
    qd, qdd = spl(tgrid, 1), spl(tgrid, 2)
    tau_sub = np.zeros((T - 1, args.substeps, n))
    fol_sub = np.zeros((T - 1, args.substeps, len(FOL)))
    q_sub, qd_sub = np.zeros((T - 1, args.substeps, n)), np.zeros((T - 1, args.substeps, n))
    for t in range(T - 1):
        for k in range(args.substeps):
            a = k / args.substeps
            ts = tgrid[t] + a * dt
            q_sub[t, k], qd_sub[t, k] = spl(ts), spl(ts, 1)
            Q, V, A, G = expand(q_sub[t, k], qd_sub[t, k], spl(ts, 2))
            d.qpos[:], d.qvel[:], d.qacc[:] = Q, V, A
            mujoco.mj_inverse(m, d)
            full_t = d.qfrc_inverse - wrench_qfrc((1 - a) * F[t] + a * F[t + 1], (1 - a) * MO[t] + a * MO[t + 1])
            tau_sub[t, k] = G.T @ full_t
            fol_sub[t, k] = full_t[FOL]
    dtau = tau_sub[:, 0] - tau[:-1]
    print("\n[regen] feed-forward regenerated from spline(q_gt) with this model: regenerated minus label torque (all frames)")
    for g, idx in GROUPS.items():
        print(f"  {g:6s} rms diff {np.sqrt((dtau[:, idx]**2).mean()):8.3f}  label rms {np.sqrt((tau[:-1][:, idx]**2).mean()):8.3f}")
    print(f"  qdd: corr(spline, qdd_gt) = {np.corrcoef(qdd[:, 6:].ravel(), qdd_data[:, 6:].ravel())[0, 1]:.4f}")
    tau = np.concatenate([tau_sub[:, 0], tau_sub[-1:, -1]])

# ---- optional: feed-forward paired with the integrator at the sim step --------------------------
paired = None
if args.paired:
    from scipy.interpolate import CubicSpline

    S, hs = args.substeps, dt / args.substeps
    K = (T - 1) * S
    spl = CubicSpline(np.arange(T) * dt, q, axis=0)
    qs = q if S == 1 else spl(np.arange(K + 1) * hs)
    f_tot, Vs, res = pair_sequence(qs, spl(0.0, 1), hs)
    tau_full = np.zeros((K, m.nv)); tau_sub = np.zeros((T - 1, S, n))
    q_sub, qd_sub = np.zeros((T - 1, S, n)), np.zeros((T - 1, S, n))
    for t in range(T - 1):
        for k in range(S):
            j, a = t * S + k, k / S
            tau_full[j] = f_tot[j] - ext_at(qs[j], (1 - a) * F[t] + a * F[t + 1], (1 - a) * MO[t] + a * MO[t + 1])
            tau_sub[t, k] = expand(qs[j], np.zeros(n))[3].T @ tau_full[j]
            q_sub[t, k], qd_sub[t, k] = qs[j], Vs[j, adr]
    dtau = tau_sub[:, 0] - tau[:-1]
    print(f"\n[paired] force solved step by step so that {args.integrator} at h = {hs*1e3:.2f} ms lands on the next reference position (max residual {res.max():.1e})")
    print("  paired minus label torque (all frames)")
    for g, idx in GROUPS.items():
        print(f"  {g:6s} rms diff {np.sqrt((dtau[:, idx]**2).mean()):8.3f}  label rms {np.sqrt((tau[:-1][:, idx]**2).mean()):8.3f}")
    tau = np.concatenate([tau_sub[:, 0], tau_sub[-1:, -1]])
    paired = (expand(qs[0], np.zeros(n))[0], Vs[0])
    fol_sub = tau_full[:, FOL].reshape(T - 1, S, len(FOL))

    # exact closure: every coordinate driven by its own paired force, knee equality off, no feedback of any kind
    m.opt.disableflags, m.opt.timestep, m.opt.integrator = NOEQ, hs, INTEG
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = paired
    errs = np.zeros(K + 1)
    alive_x = K
    for j in range(K):
        t, a = j // S, (j % S) / S
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        d.qfrc_applied[:] = tau_full[j] + wrench_qfrc((1 - a) * F[t] + a * F[t + 1], (1 - a) * MO[t] + a * MO[t + 1])
        mujoco.mj_step(m, d)
        e = d.qpos[adr] - qs[j + 1]
        errs[j + 1] = np.abs(e).max() if np.all(np.isfinite(e)) else np.inf
        if errs[j + 1] > 0.5:
            alive_x = j + 1
            break
    cross = []
    for th in (1e-12, 1e-9, 1e-6, 1e-3, 1e-1):
        idx = np.where(errs[: alive_x + 1] > th)[0]
        cross.append(f"{th:g}: {idx[0] * hs:.3f}s" if len(idx) else f"{th:g}: -")
    sel = np.where((errs[: alive_x + 1] > 1e-10) & (errs[: alive_x + 1] < 1e-2))[0]
    lam = np.polyfit(sel * hs, np.log(errs[sel]), 1)[0] if len(sel) > 5 else float("nan")
    print(f"[paired, exact closure] all {m.nv} coordinates driven by their own paired force, {args.integrator}, no PD, no knee constraint")
    print(f"  error after one step {errs[1]:.1e} (max |q_sim - q_ref|, rad or m)")
    print(f"  error first exceeds  " + "   ".join(cross))
    print(f"  growth rate {lam:.1f} 1/s  ->  round-off horizon ln(1e16)/rate = {36.8 / lam:.2f} s;  survived {alive_x * hs:.2f} s of {K * hs:.2f} s")

# ---- 2) forward ---------------------------------------------------------------------------
m.opt.disableflags = int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
h = dt / args.substeps
m.opt.timestep = h
m.opt.integrator = INTEG
Q0, V0, _, G0 = expand(q[0], qd[0])
if paired is not None:
    Q0, V0 = paired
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
print(f"\nlocked coordinates (constant in the clip): {', '.join(names[i] for i in LOCKED) or 'none'}")
print(f"[forward] feed-forward {'paired torques' if args.paired else 'regenerated torques' if args.regen else 'labels'}{' + knee preload' if args.preload else ''} + measured wrench, PD wn [Hz] (zeta {args.zeta}), {args.integrator}, dt {h*1e3:.2f} ms, {T*dt:.2f} s")
print(f"  {'wn':>4} {'survived':>9} | {'joint rms':>10} {'joint max':>10} {'root pos rms':>13} | PD torque rms / label rms: " + " ".join(f"{g:>13}" for g in GROUPS))
res = {}
LOGSTEPS = [N_ for N_ in (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000) if N_ < (T - 1) * args.substeps]
growth_rows = []
# a critically damped PD stepped explicitly is only stable for (2 pi wn) h < 0.83; stay at 80 % of that
WN_MAX = 0.8 * 0.83 / (2 * np.pi * h)
wn_locked = min(args.wn_locked, WN_MAX)
print(f"  (step {h*1e3:.2f} ms: PD frequencies above {WN_MAX:.1f} Hz would be numerically unstable; locked coordinates held at {wn_locked:.1f} Hz)")
for wn in args.wn:
    if wn > WN_MAX:
        print(f"  {wn:4.1f}  skipped: above the stable PD frequency for this step")
        continue
    w = np.full(n, 2 * np.pi * wn)
    if wn_locked > 0:
        w[LOCKED] = 2 * np.pi * wn_locked
    kp, kd = w**2, 2 * args.zeta * w
    if args.paired and wn == 0:
        w[:] = 0.0  # paired mode: wn = 0 means no feedback anywhere, not even on the locked coordinates
    use_pd = np.any(w > 0)
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = Q0, V0
    qs, pd = np.zeros((T, n)), np.zeros((T, n))
    alive, worst = T, "-"
    elog = np.full(max(LOGSTEPS) + 1, np.nan)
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
            j = t * args.substeps + k
            if j < len(elog):   # error of the state reached after j steps, before any correction of this step
                elog[j] = np.degrees(np.abs(d.qpos[adr][ROT] - q_ref[ROT]).max())
            u_pd = Mred @ (kp * (q_ref - d.qpos[adr]) + kd * (qd_ref - d.qvel[adr])) if use_pd else np.zeros(n)
            d.ctrl[act] = (tau_sub[t, k] if tau_sub is not None else lerp(tau)) + u_pd
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)  # mj_applyFT needs up-to-date Jacobians
            d.qfrc_applied[:] = wrench_qfrc(lerp(F), lerp(MO))
            if args.preload:
                fol = fol_sub[t, k] if fol_sub is not None else lerp(fol_lab)
                for (a_f, k_drv, c_f), f_f in zip(coup, fol):
                    d.qfrc_applied[a_f] += f_f                                                               # force on the follower
                    d.qfrc_applied[adr[k_drv]] -= P.polyval(d.qpos[adr[k_drv]], P.polyder(c_f)) * f_f        # taken off the knee hinge at the current slope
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
    growth_rows.append((wn, elog))
print(f"\n[error growth] largest joint / pelvis-angle error [deg] after N steps of {h*1e3:.2f} ms (step 1 = one step from the reference state)")
print(f"  {'wn':>4} " + " ".join(f"{'N=' + str(N_):>9}" for N_ in LOGSTEPS))
for wn, elog in growth_rows:
    print(f"  {wn:4.1f} " + " ".join(f"{elog[N_]:9.1e}" if np.isfinite(elog[N_]) else f"{'-':>9}" for N_ in LOGSTEPS))
if args.out:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, frame0=f0, frame1=f1, dt=dt, ok=ok, tau_label=tau_label, tau_ff=tau, tau_mj=tau_mj, dof_names=np.array(names), q_ref=q, cop_ref=C, v_belt=np.zeros(3) if v_belt is None else v_belt, **res)
    print("saved", args.out)
