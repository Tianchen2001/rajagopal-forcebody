"""Data diagnostic for the contact module (no simulation).

Question: which state quantities determine the measured foot wrench, and can a spring-type contact model carry it?
Works in the frame of the clip_check output (use a run made with --belt auto, so the ground is at rest).

  1) sole geometry from the data: centre of pressure in the foot (calcn) frame -> sole plane, footprint, 4 contact points
  2) foot-ground geometry vs force: point heights and speeds on loaded / unloaded frames
  3) per-frame exact solve: non-negative normal forces at the 4 points that reproduce vertical force and CoP,
     the stiffness they imply, friction ratios, leftover free moment
  4) conflict test: for each loaded frame, the nearest frame of ANOTHER stride in input space; how different is the force?
     run for several candidate input sets

usage: python scripts/contact_diag.py <model.xml> <trial.npz> <clip_check_out.npz> [--png out/contact_diag.png] [--out out/contact_diag.npz]
"""
import argparse
import json
import os

import mujoco
import numpy as np
from numpy.polynomial import polynomial as P
from scipy.optimize import nnls

ap = argparse.ArgumentParser()
ap.add_argument("xml")
ap.add_argument("npz")
ap.add_argument("run", help="output of clip_check.py (ideally with --belt auto)")
ap.add_argument("--load", type=float, default=0.05, help="a foot counts as loaded above this fraction of body weight")
ap.add_argument("--d0", type=float, nargs="*", default=[0.01, 0.02, 0.04], help="rest heights [m] tried for the implied stiffness")
ap.add_argument("--gap", type=int, default=30, help="frames; a neighbour closer in time than this is the same stride")
ap.add_argument("--png", default=None)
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

z, r = np.load(args.npz, allow_pickle=True), np.load(args.run, allow_pickle=True)
f0, f1, dt = int(r["frame0"]), int(r["frame1"]), float(z["dt"])
q, C, ok = r["q_ref"].astype(float), r["cop_ref"].astype(float), z["tau_frame_ok"].astype(bool)[f0:f1]
F, M = (z[k].astype(float)[f0:f1] for k in ("grf", "contact_torque"))
feet = [str(b) for b in z["contact_bodies"]]
bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in feet]
T = len(q)
bw = m.body_mass.sum() * 9.81
UP = 1                                   # lab frame: y is up
v_belt = r["v_belt"] if "v_belt" in r else np.zeros(3)
print(f"{T} frames ({T * dt:.2f} s), body weight {bw:.1f} N, belt velocity already removed: {np.round(v_belt, 4)} m/s")
if not np.any(v_belt):
    print("  WARNING: this run is in the lab frame (belt moving). Point speeds below then include the belt speed; rerun clip_check with --belt auto.")

# ---- foot poses (knee followers on their polynomials) ---------------------------------------
X, R = np.zeros((T, len(feet), 3)), np.zeros((T, len(feet), 3, 3))
for t in range(T):
    d.qpos[:] = 0
    d.qpos[adr] = q[t]
    for a, k, c in coup:
        d.qpos[a] = P.polyval(q[t, k], c)
    mujoco.mj_kinematics(m, d)
    for c_, b in enumerate(bodies):
        X[t, c_], R[t, c_] = d.xpos[b], d.xmat[b].reshape(3, 3)

fz = F[:, :, UP]
loaded = fz > args.load * bw
pct = lambda x, ps=(5, 25, 50, 75, 95): " ".join(f"{v:8.2f}" for v in np.percentile(x, ps))
res = {}
feat_sets = {}
fig_data = []

for c_, foot in enumerate(feet):
    L = loaded[:, c_]
    print(f"\n================ {foot}: {L.sum()} loaded frames (> {args.load:.2f} BW), {(~L).sum()} unloaded ================")
    # -- 1) sole geometry from the CoP in the foot frame
    loc = np.einsum("tji,tj->ti", R[L, c_], C[L, c_] - X[L, c_])           # CoP in the calcn frame
    floor = np.median(C[L, c_, UP])
    print(f"[1] floor height (CoP, vertical): median {floor*1e3:.2f} mm, spread (5-95%) {np.ptp(np.percentile(C[L, c_, UP], [5, 95]))*1e3:.2f} mm")
    ctr = loc.mean(0)
    U, S, Vt = np.linalg.svd(loc - ctr, full_matrices=False)
    ax_long, ax_lat, nrm = Vt[0], Vt[1], Vt[2]
    print(f"    CoP cloud in the foot frame: rms along long axis {S[0]/np.sqrt(len(loc))*1e3:.1f} mm, lateral {S[1]/np.sqrt(len(loc))*1e3:.1f} mm, out of plane {S[2]/np.sqrt(len(loc))*1e3:.1f} mm")
    print("    (out of plane = how well 'the CoP lies on a fixed sole plane of a rigid foot' holds; large values mean the foot rolls over a curved sole)")
    a, b = (loc - ctr) @ ax_long, (loc - ctr) @ ax_lat
    a0, a1 = np.percentile(a, [1, 99]); b0, b1 = np.percentile(b, [1, 99])
    grow = 0.10
    a0, a1 = a0 - grow * (a1 - a0), a1 + grow * (a1 - a0); b0, b1 = b0 - grow * (b1 - b0), b1 + grow * (b1 - b0)
    pts_loc = np.array([ctr + ax_long * u + ax_lat * v for u in (a0, a1) for v in (b0, b1)])   # 4 corners of the footprint
    print(f"    footprint from the CoP excursion (+10%): {1e3*(a1-a0):.0f} mm long, {1e3*(b1-b0):.0f} mm wide -> 4 corner points")
    # -- 2) point heights and speeds
    pw = X[:, c_, None, :] + np.einsum("tij,pj->tpi", R[:, c_], pts_loc)   # [T, 4, 3] world positions
    h = pw[:, :, UP] - floor
    vel = np.zeros_like(pw)
    vel[1:-1] = (pw[2:] - pw[:-2]) / (2 * dt)
    vel[0], vel[-1] = vel[1], vel[-2]
    spd_t = np.linalg.norm(np.delete(vel, UP, axis=2), axis=2)             # tangential speed
    hmin, imin = h.min(1), h.argmin(1)
    spd_low = spd_t[np.arange(T), imin]
    print("[2] percentiles 5 25 50 75 95")
    print(f"    lowest point height, loaded   [mm]: {pct(hmin[L]*1e3)}")
    print(f"    lowest point height, unloaded [mm]: {pct(hmin[~L]*1e3)}")
    print(f"    tangential speed of the lowest point, loaded   [mm/s]: {pct(spd_low[L]*1e3)}")
    print(f"    tangential speed of the lowest point, unloaded [mm/s]: {pct(spd_low[~L]*1e3)}")
    print(f"    vertical speed of the lowest point, loaded     [mm/s]: {pct(vel[np.arange(T), imin, UP][L]*1e3)}")
    for thr in (0.002, 0.005, 0.010, 0.020):
        print(f"    loaded frames whose lowest point is more than {thr*1e3:4.0f} mm above the floor: {100*np.mean(hmin[L] > thr):5.1f}%   |  unloaded frames below it: {100*np.mean(hmin[~L] < thr):5.1f}%")
    print(f"    corr(vertical force, lowest point height) over all frames: {np.corrcoef(fz[:, c_], hmin)[0, 1]:+.3f};  over loaded frames only: {np.corrcoef(fz[L, c_], hmin[L])[0, 1]:+.3f}")
    # -- 3) per-frame exact solve: 4 non-negative normal forces reproducing vertical force and CoP
    lam, resid = np.zeros((T, 4)), np.full(T, np.nan)
    hor = [i for i in range(3) if i != UP]
    for t in np.where(L)[0]:
        A = np.vstack([np.ones(4), pw[t][:, hor[0]], pw[t][:, hor[1]]])
        rhs = fz[t, c_] * np.array([1.0, C[t, c_, hor[0]], C[t, c_, hor[1]]])
        sc = np.array([1.0, 10.0, 10.0])                                    # moments in N*dm so the three rows weigh alike
        lam[t], rn = nnls(A * sc[:, None], rhs * sc)
        resid[t] = rn / fz[t, c_]
    print("[3] vertical force + CoP from 4 non-negative point forces (exact when the CoP is inside the 4 points)")
    print(f"    relative residual: median {np.nanmedian(resid):.1e}, 95% {np.nanpercentile(resid, 95):.1e}, frames with residual > 1%: {100*np.mean(resid[L] > 0.01):.1f}%")
    for d0 in args.d0:
        comp = np.clip(d0 - h, 1e-4, None)                                  # compression of each point against a rest height d0
        act = L[:, None] & (lam > 1.0)
        k = lam[act] / comp[act]
        miss = np.mean((lam[L] > 1.0) & (h[L] > d0))
        print(f"    rest height {d0*1e3:4.0f} mm: implied stiffness k = force / compression [kN/m] percentiles 5 25 50 75 95: {pct(k/1e3)}   (ratio 95%/5% {np.percentile(k,95)/np.percentile(k,5):.1f});  loaded points above the rest height: {100*miss:.1f}%")
    mu = np.delete(F[L, c_], UP, axis=1) / fz[L, c_, None]
    print(f"    friction ratio |f_tangential| / f_vertical on loaded frames: percentiles 5 25 50 75 95: {pct(np.linalg.norm(mu, axis=1))}")
    print(f"    free moment about the vertical through the CoP [N m]: rms {np.sqrt((M[L, c_, UP]**2).mean()):.2f}, max {np.abs(M[L, c_, UP]).max():.2f};  other components rms {np.sqrt((np.delete(M[L, c_], UP, axis=1)**2).mean()):.3f}")
    # -- 4) candidate input sets for the conflict test
    w_loc = np.einsum("tji,tj->ti", R[:, c_], np.gradient(X[:, c_], dt, axis=0))
    side = foot[-1]
    leg = [i for i, nm in enumerate(names) if nm.endswith("_" + side) and nm.split("_")[0] in ("hip", "knee", "ankle")]
    other = [i for i, nm in enumerate(names) if nm.endswith("_" + ("l" if side == "r" else "r")) and nm.split("_")[0] in ("hip", "knee", "ankle")]
    qd_fd = np.gradient(q, dt, axis=0)
    pel_v = qd_fd[:, 3:6]
    tilt = R[:, c_, UP, :]                                                  # vertical direction seen from the foot: foot orientation without heading
    foot_pose = np.hstack([h, tilt])
    foot_vel = np.hstack([vel[:, :, UP], spd_t])
    feat_sets[foot] = {
        "A foot pose (4 heights + tilt)": foot_pose,
        "B = A + foot point velocities": np.hstack([foot_pose, foot_vel]),
        "C = B + this leg q, qd": np.hstack([foot_pose, foot_vel, q[:, leg], qd_fd[:, leg]]),
        "D = C + pelvis height, tilt/list, velocity": np.hstack([foot_pose, foot_vel, q[:, leg], qd_fd[:, leg], q[:, [0, 1]], q[:, [3 + UP]], pel_v]),
        "E = D + other leg q, qd": np.hstack([foot_pose, foot_vel, q[:, leg], qd_fd[:, leg], q[:, [0, 1]], q[:, [3 + UP]], pel_v, q[:, other], qd_fd[:, other]]),
    }
    idx = np.where(L & ok)[0]
    Wn = np.hstack([F[:, c_], M[:, c_]]) / bw
    print(f"[4] conflict test on {len(idx)} loaded tau_frame_ok frames: nearest frame of another stride (|dt| > {args.gap} frames) in standardized input space")
    print("    force difference to that neighbour, in body weights (vertical | tangential); smaller = the inputs determine the force better")
    base = np.abs(np.diff(fz[:, c_]))[L[1:] & L[:-1]] / bw
    print(f"    reference: change between consecutive frames, vertical: median {np.median(base):.3f}, 95% {np.percentile(base, 95):.3f}")
    for nm, Xf in feat_sets[foot].items():
        Xs = Xf[idx]
        sd = Xs.std(0)
        Xs = (Xs - Xs.mean(0)) / np.where(sd > 1e-9, sd, 1.0)
        D2 = ((Xs[:, None, :] - Xs[None, :, :])**2).sum(-1)
        D2[np.abs(idx[:, None] - idx[None, :]) <= args.gap] = np.inf
        j = D2.argmin(1)
        dv = np.abs(Wn[idx, UP] - Wn[idx[j], UP])
        dtan = np.linalg.norm(np.delete(Wn[idx, :3] - Wn[idx[j], :3], UP, axis=1), axis=1)
        dist = np.sqrt(D2[np.arange(len(idx)), j] / Xs.shape[1])
        print(f"    {nm:44s} dims {Xs.shape[1]:3d} | vertical: median {np.median(dv):.3f}  95% {np.percentile(dv, 95):.3f}  max {dv.max():.3f} | tangential: median {np.median(dtan):.3f}  95% {np.percentile(dtan, 95):.3f} | neighbour distance (std units per dim) median {np.median(dist):.2f}")
    res.update({f"{foot}_pts_loc": pts_loc, f"{foot}_h": h, f"{foot}_vel": vel, f"{foot}_lam": lam, f"{foot}_loaded": L, f"{foot}_floor": floor})
    fig_data.append((foot, hmin, spd_low, fz[:, c_] / bw, L, lam, h))

if args.out:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, dt=dt, bw=bw, **res)
    print(f"\nsaved {args.out}")
if args.png:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
    fig, axes = plt.subplots(len(fig_data), 3, figsize=(16, 4.2 * len(fig_data)), squeeze=False)
    tt = np.arange(T) * dt
    for row, (foot, hmin, spd, fzn, L, lam, h) in zip(axes, fig_data):
        row[0].scatter(hmin[~L] * 1e3, fzn[~L], s=6, color=MUTED, alpha=0.5, lw=0, label="unloaded")
        row[0].scatter(hmin[L] * 1e3, fzn[L], s=6, color=BLUE, alpha=0.6, lw=0, label="loaded")
        row[0].set_xlabel("height of the lowest sole point above the floor [mm]"); row[0].set_ylabel(f"{foot}\nvertical force [body weights]")
        row[0].set_xlim(np.percentile(hmin, 0.5) * 1e3 - 2, 60)
        row[1].scatter(spd[~L] * 1e3, fzn[~L], s=6, color=MUTED, alpha=0.5, lw=0, label="unloaded")
        row[1].scatter(spd[L] * 1e3, fzn[L], s=6, color=BLUE, alpha=0.6, lw=0, label="loaded")
        row[1].set_xlabel("tangential speed of the lowest sole point [mm/s]"); row[1].set_xscale("log")
        k = np.where(L[:, None] & (lam > 1.0), lam / np.clip(args.d0[len(args.d0) // 2] - h, 1e-4, None), np.nan) / 1e3
        win = tt <= 3.0
        for p_ in range(4):
            row[2].plot(tt[win], k[win, p_], lw=1.2, color=[BLUE, ORANGE, "#00b894", "#ee7fac"][p_], label=["heel a", "heel b", "toe a", "toe b"][p_])
        row[2].set_yscale("log"); row[2].set_xlabel("time [s]"); row[2].set_ylabel(f"implied stiffness [kN/m], rest height {args.d0[len(args.d0)//2]*1e3:.0f} mm")
        for a in row:
            a.grid(color=GRID, lw=0.6); a.set_axisbelow(True); a.tick_params(colors=MUTED, labelsize=8)
            a.legend(fontsize=8, frameon=False, loc="upper right")
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
    axes[0, 0].set_title("force vs foot height", loc="left", fontsize=10, color=INK)
    axes[0, 1].set_title("force vs foot slip speed", loc="left", fontsize=10, color=INK)
    axes[0, 2].set_title("stiffness needed at each corner point to carry the measured force", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
    fig.savefig(args.png, dpi=140)
    print(f"saved {args.png}")
