"""Shorter physics step under a 10 ms policy step: frame-level (zero-order-hold) pairing.

The ForceBody frame interval dt stays the policy step. The physics takes S Euler substeps of dt / S. Over one frame the
joint torque, the pelvis residual, the knee follower forces and the measured wrench (frame t) are held constant, exactly
what a torque policy with decimation S applies. The paired torque of a frame is the one for which the S substeps land on
the next ForceBody frame, so the reference is never interpolated. S = 1 reproduces clip_check.py --paired --preload.

Forward: knee equality on, knee preload in the state-dependent form, computed-torque PD against the substep states of
the paired rollout (--pd_rate sub: PD evaluated on every physics step; frame: evaluated once per frame and held).

usage: python scripts/hold_check.py <model.xml> <trial.npz> --belt auto [--substeps 10] [--wn 0 2 5 10 20 50] [--pd_rate sub|frame] [--out out.npz]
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
ap.add_argument("--substeps", type=int, default=10, help="physics steps per ForceBody frame (policy step); 10 = 1 ms physics for dt = 10 ms")
ap.add_argument("--wn", type=float, nargs="*", default=[0.0, 2.0, 5.0, 10.0, 20.0, 50.0])
ap.add_argument("--zeta", type=float, default=1.0)
ap.add_argument("--wn_locked", type=float, default=50.0, help="PD frequency for coordinates that are constant in the clip (locked in the osim)")
ap.add_argument("--pd_rate", default="sub", choices=["sub", "frame"], help="sub: PD evaluated on every physics step; frame: once per frame, held over the frame")
ap.add_argument("--ff", default="hold", choices=["hold", "paired1", "label"], help="feed-forward of the forward run. hold: paired with this substep count. paired1: the 10 ms paired torque, unchanged. label: ForceBody tau_selfconsistent, unchanged. See --ref for the PD reference")
ap.add_argument("--ref", default="hold", choices=["hold", "hermite"], help="PD reference between frames. hold (default): substep states of the hold-paired rollout, i.e. positions and velocities that this integrator can actually follow and that pass through every frame. hermite: cubic Hermite through q_gt, qd_gt (qd_gt is not the velocity of the semi-implicit Euler scheme, so the damping term fights the difference)")
ap.add_argument("--skip", type=int, default=-1, help="frames dropped at each end of the clip; -1 (default) drops the leading and trailing frames that ForceBody flags as not tau_frame_ok")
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
FOL = np.array([a for a, _, _ in coup], dtype=int)   # dof addresses of the knee follower joints
fol_lab = np.zeros((T, len(FOL)))                   # force inverse dynamics assigns to them (labels variant)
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




# ---- frame-level pairing: constant command over a frame, S Euler substeps, land on the next frame ----------------
NOEQ = int(mujoco.mjtDisableBit.mjDSBL_EQUALITY | mujoco.mjtDisableBit.mjDSBL_CONTACT)
from scipy.interpolate import CubicSpline

Qs = np.stack([expand(qq, np.zeros(n))[0] for qq in q])
v_init = CubicSpline(np.arange(T) * dt, q, axis=0)(0.0, 1)
KNEE = [(a_f, adr[k_drv], c_f) for a_f, k_drv, c_f in coup]


def full_force(c):
    """Command c (47): actuator torques on the ForceBody coordinates and forces on the knee followers, both constant over a
    frame. The follower force is taken off the knee hinge through the coupling slope at the current state (state-dependent
    knee preload), which is what the forward run and the RL environment do."""
    f = c.copy()
    for a_f, a_k, c_f in KNEE:
        f[a_k] -= P.polyval(d.qpos[a_k], P.polyder(c_f)) * c[a_f]
    return f


def rollout_frame(Q, V, c, t, S, hs, rec=None):
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = Q, V
    for k in range(S):
        if rec is not None:
            rec[0][k], rec[1][k] = d.qpos, d.qvel
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        d.qfrc_applied[:] = full_force(c) + wrench_qfrc(F[t], MO[t])
        mujoco.mj_step(m, d)


def pair_hold(S, guess=None):
    """Newton shooting per frame. For S > 1 the state moves under the command within the frame, so the Jacobian of the
    frame map is taken by finite differences (one rollout per coordinate, once per frame) and reused for the Newton
    corrections of that frame. For S = 1 the map is linear in the command and one correction is exact."""
    hs = dt / S
    m.opt.disableflags, m.opt.timestep, m.opt.integrator = NOEQ, hs, mujoco.mjtIntegrator.mjINT_EULER
    cs, res, its = np.zeros((T - 1, m.nv)), np.zeros(T - 1), np.zeros(T - 1, dtype=int)
    Qsub, Vsub = np.zeros((T - 1, S, m.nv)), np.zeros((T - 1, S, m.nv))
    Q, V, c = Qs[0].copy(), expand(q[0], v_init)[1], np.zeros(m.nv)
    V0 = V.copy()
    eps = 1e-2
    for t in range(T - 1):
        if guess is not None:
            c = guess[t].copy()     # start from the 10 ms paired command: with a zero command the unbalanced wrench throws the light foot segments far outside the linear range
        rollout_frame(Q, V, c, t, S, hs)
        base = d.qpos.copy()
        J = np.zeros((m.nv, m.nv))
        for i in range(m.nv):
            cp = c.copy(); cp[i] += eps
            rollout_frame(Q, V, cp, t, S, hs)
            J[:, i] = (d.qpos - base) / eps
        Jinv = np.linalg.inv(J)
        e = Qs[t + 1] - base
        for it in range(30):
            if np.abs(e).max() < 1e-13:
                break
            c = c + Jinv @ e
            rollout_frame(Q, V, c, t, S, hs)
            e = Qs[t + 1] - d.qpos
        rollout_frame(Q, V, c, t, S, hs, rec=(Qsub[t], Vsub[t]))
        cs[t], res[t], its[t] = c, np.abs(Qs[t + 1] - d.qpos).max(), it
        Q, V = Qs[t + 1].copy(), d.qvel.copy()
    return cs, Qsub, Vsub, V0, res, its


S, hs = args.substeps, dt / args.substeps
c1 = pair_hold(1)[0]
cs, Qsub, Vsub, V0, res_pair, its = pair_hold(S, guess=c1)
tau_hold, fol_hold, tau_1 = cs[:, adr], cs[:, FOL], c1[:, adr]
print(f"\n[hold pairing] command constant over a frame of {dt*1e3:.1f} ms, {S} Euler substeps of {hs*1e3:.2f} ms, lands on the next frame: max residual {res_pair.max():.1e} (Newton corrections: median {int(np.median(its))}, max {its.max()})")
print(f"  {'':6s} {'hold - label':>13} {'hold - paired(10ms)':>20} {'paired(10ms) - label':>21} {'label rms':>10}   [N m or N, rms over frames]")
rms = lambda x: np.sqrt((x**2).mean())
for g, idx in GROUPS.items():
    print(f"  {g:6s} {rms(tau_hold[:, idx] - tau[:-1][:, idx]):13.3f} {rms(tau_hold[:, idx] - tau_1[:, idx]):20.3f} {rms(tau_1[:, idx] - tau[:-1][:, idx]):21.3f} {rms(tau[:-1][:, idx]):10.3f}")

# exact closure: all coordinates driven by the hold command, knee equality off, no feedback
m.opt.disableflags, m.opt.timestep = NOEQ, hs
errs = np.zeros(T)
Q, V, alive_x = Qs[0].copy(), V0.copy(), T - 1
for t in range(T - 1):
    rollout_frame(Q, V, cs[t], t, S, hs)
    Q, V = d.qpos.copy(), d.qvel.copy()
    e = Q - Qs[t + 1]
    errs[t + 1] = np.abs(e).max() if np.all(np.isfinite(e)) else np.inf
    if errs[t + 1] > 0.5:
        alive_x = t + 1
        break
cross = []
for th in (1e-12, 1e-9, 1e-6, 1e-3, 1e-1):
    idx = np.where(errs[: alive_x + 1] > th)[0]
    cross.append(f"{th:g}: {idx[0] * dt:.3f}s" if len(idx) else f"{th:g}: -")
sel = np.where((errs[: alive_x + 1] > 1e-10) & (errs[: alive_x + 1] < 1e-2))[0]
lam = np.polyfit(sel * dt, np.log(errs[sel]), 1)[0] if len(sel) > 5 else float("nan")
print(f"[hold, exact closure] all {m.nv} coordinates driven by the hold command, no PD, no knee constraint")
print(f"  error after one frame {errs[1]:.1e} (max |q_sim - q_ref|, rad or m)")
print("  error first exceeds  " + "   ".join(cross))
print(f"  growth rate {lam:.1f} 1/s;  survived {alive_x * dt:.2f} s of {(T - 1) * dt:.2f} s")

# ---- forward: knee equality on, preload, PD against the substep states of the paired rollout ---------------------
m.opt.disableflags = int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
m.opt.timestep = hs
q_sub, qd_sub = Qsub[:, :, adr], Vsub[:, :, adr]
tau_ff, fol_ff, V_start = tau_hold, fol_hold, V0
if args.ff != "hold":
    tau_ff, fol_ff = (tau_1, c1[:, FOL]) if args.ff == "paired1" else (tau[:-1], fol_lab[:-1])
if args.ref == "hermite":
    V_start = expand(q[0], qd[0])[1]
    al = (np.arange(S) / S)[None, :, None]
    qa, qb, va, vb = q[:-1, None], q[1:, None], qd[:-1, None], qd[1:, None]
    q_sub = (2 * al**3 - 3 * al**2 + 1) * qa + (al**3 - 2 * al**2 + al) * dt * va + (-2 * al**3 + 3 * al**2) * qb + (al**3 - al**2) * dt * vb
    qd_sub = ((6 * al**2 - 6 * al) * qa + (3 * al**2 - 4 * al + 1) * dt * va + (-6 * al**2 + 6 * al) * qb + (3 * al**2 - 2 * al) * dt * vb) / dt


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
h_pd = hs if args.pd_rate == "sub" else dt
WN_MAX = 0.8 * 0.83 / (2 * np.pi * h_pd)   # explicit stepping of a critically damped PD is stable for (2 pi wn) h < 0.83; stay at 80 %
wn_locked = min(args.wn_locked, WN_MAX)
print(f"\nlocked coordinates (constant in the clip): {', '.join(names[i] for i in LOCKED) or 'none'}")
print(f"[forward] feed-forward {args.ff} + knee preload + measured wrench (held per frame), physics {hs*1e3:.2f} ms, command step {dt*1e3:.1f} ms, PD evaluated every {h_pd*1e3:.2f} ms (zeta {args.zeta}), PD reference {args.ref}")
print(f"  (PD frequencies above {WN_MAX:.1f} Hz are skipped: numerically unstable at this PD interval; locked coordinates held at {wn_locked:.1f} Hz)")
print(f"  {'wn':>4} {'survived':>9} | {'joint rms':>10} {'joint max':>10} {'root pos rms':>13} | PD torque rms / feed-forward rms: " + " ".join(f"{g:>13}" for g in GROUPS))
out = {}
for wn in args.wn:
    if wn > WN_MAX:
        print(f"  {wn:4.1f}  skipped: above the stable PD frequency")
        continue
    w = np.full(n, 2 * np.pi * wn)
    w[LOCKED] = 2 * np.pi * wn_locked
    if wn == 0:
        w[:] = 0.0   # no feedback anywhere, not even on the locked coordinates
    kp, kd = w**2, 2 * args.zeta * w
    use_pd = np.any(w > 0)
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = Qs[0], V_start
    qsim, pd2, pdm = np.zeros((T, n)), np.zeros((T, n)), np.full((T - 1, n), np.nan)
    qsim[0] = q[0]
    alive, worst = T, "-"
    for t in range(T - 1):
        mujoco.mj_forward(m, d)
        Mred = reduced_mass() if use_pd else None
        u_pd = np.zeros(n)
        pdm[t] = 0.0
        for k in range(S):
            if use_pd and (k == 0 or args.pd_rate == "sub"):
                u_pd = Mred @ (kp * (q_sub[t, k] - d.qpos[adr]) + kd * (qd_sub[t, k] - d.qvel[adr]))
            pd2[t + 1] += u_pd**2 / S
            pdm[t] += u_pd / S           # signed mean of the PD torque over the frame, for plotting
            d.ctrl[act] = tau_ff[t] + u_pd
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            d.qfrc_applied[:] = wrench_qfrc(F[t], MO[t])
            for (a_f, a_k, c_f), f_f in zip(KNEE, fol_ff[t]):
                d.qfrc_applied[a_f] += f_f
                d.qfrc_applied[a_k] -= P.polyval(d.qpos[a_k], P.polyder(c_f)) * f_f
            mujoco.mj_step(m, d)
        qsim[t + 1] = d.qpos[adr]
        if not np.all(np.isfinite(d.qpos)) or np.abs(d.qpos[adr][ROT] - q[t + 1][ROT]).max() > 1.0 or np.abs(d.qpos[adr][3:6] - q[t + 1][3:6]).max() > 0.5:
            alive, worst = t + 1, names[int(np.nanargmax(np.abs(np.nan_to_num(d.qpos[adr] - q[t + 1], nan=1e9))))]
            break
    sl = slice(0, alive)
    je = np.degrees(qsim[sl][:, ROT] - q[sl][:, ROT])
    pe = (qsim[sl][:, 3:6] - q[sl][:, 3:6]) * 1e3
    tl = slice(0, max(alive - 1, 1))
    ratios = " ".join(f"{np.sqrt(pd2[1:][tl][:, idx].mean()):6.2f}/{rms(tau_ff[tl][:, idx]):6.2f}" for idx in GROUPS.values())
    print(f"  {wn:4.1f} {alive*dt:8.2f}s | {np.sqrt((je**2).mean()):8.3f}deg {np.abs(je).max():8.3f}deg {np.sqrt((pe**2).mean()):11.2f}mm | {ratios}" + (f"  (diverged first: {worst})" if alive < T else ""))
    out[f"q_wn{wn:g}"], out[f"pd_wn{wn:g}"], out[f"pdm_wn{wn:g}"], out[f"alive_wn{wn:g}"] = qsim, np.sqrt(pd2), pdm, alive
if args.out:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, frame0=f0, frame1=f1, dt=dt, substeps=S, ok=ok, tau_label=tau, tau_ff=tau_ff, ff=args.ff, ref=args.ref, pd_rate=args.pd_rate, tau_hold=tau_hold, tau_paired1=tau_1, fol_hold=fol_hold, q_sub=q_sub, qd_sub=qd_sub, dof_names=np.array(names), q_ref=q, v_belt=np.zeros(3) if v_belt is None else v_belt, **out)
    print("saved", args.out)
