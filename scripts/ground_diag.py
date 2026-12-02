"""Ground diagnostic in the belt frame (the treadmill rolled out into a track): what a calibrated ground would look like.

Per foot, the stance phases are the footprints. For each footprint the script reports
  - where it is on the track and how far it is from the neighbouring footprints,
  - the progress variable s = pelvis position along the walking direction relative to the footprint (candidate replacement
    of time within a stance phase): range, monotonicity,
  - how similar the vertical force curves F(s) of the footprints are,
  - the ground height implied at the footprint.
Ground height: the centre of pressure, expressed in the foot frame, is the sole point that carries the load. Over all
stance phases of a foot these points trace the sole. A smooth sole surface is fitted per foot (shared by all footprints);
what is left per footprint is the height the ground must have there so that this one rigid sole touches it at the centre
of pressure. It does not depend on any contact stiffness.

usage: python scripts/ground_diag.py <model.xml> <trial.npz> --belt auto [--png out/contact/ground.png]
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
ap.add_argument("--skip", type=int, default=-1, help="frames dropped at each end of the clip; -1 (default) drops the leading and trailing frames that ForceBody flags as not tau_frame_ok")
ap.add_argument("--belt", default="auto", choices=["none", "auto"])
ap.add_argument("--belt_v", type=float, nargs=3, default=None)
ap.add_argument("--load_on", type=float, default=0.03, help="a foot is in stance while its vertical force exceeds this fraction of body weight")
ap.add_argument("--load_sole", type=float, default=0.2, help="frames above this fraction of body weight are used for the sole fit and the ground height (the centre of pressure is unreliable at small load)")
ap.add_argument("--reject", type=float, default=3.0, help="robust outlier rejection for the sole fit and the ground height: drop frames whose distance from the fitted sole exceeds this many robust standard deviations (1.4826 * median absolute deviation), refit, repeat; 0 = keep everything")
ap.add_argument("--png", default=None)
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


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

UP = np.array([0.0, 1.0, 0.0])                      # the lab y axis is vertical
bw = m.body_mass.sum() * 9.81
if v_belt is None:
    raise SystemExit("this diagnostic needs the belt frame: use --belt auto or --belt_v")
FWD = -v_belt / np.linalg.norm(v_belt)              # in the belt frame the body travels along -v_belt
LAT = np.cross(UP, FWD)
t_ax = np.arange(T) * dt
rootb = m.jnt_bodyid[np.where(m.jnt_dofadr == adr[0])[0][0]]
SIDE = [str(b).split("_")[-1] for b in z["contact_bodies"]]
AJ = [jid("ankle_angle_" + sd) for sd in SIDE]

X, R, PA, PEL = np.zeros((T, 2, 3)), np.zeros((T, 2, 3, 3)), np.zeros((T, 2, 3)), np.zeros((T, 3))
for t in range(T):
    d.qpos[:] = expand(q[t], np.zeros(n))[0]
    mujoco.mj_kinematics(m, d)
    PEL[t] = d.xpos[rootb]
    for c, b in enumerate(bodies):
        X[t, c], R[t, c], PA[t, c] = d.xpos[b], d.xmat[b].reshape(3, 3), d.xanchor[AJ[c]]
Fz = F @ UP
plate = np.median((C @ UP)[Fz > args.load_sole * bw])
print(f"\nbody weight {bw:.0f} N; walking direction {np.round(FWD, 3)}, lateral {np.round(LAT, 3)}; vertical coordinate of the centre of pressure on loaded frames: median {plate*1e3:.2f} mm, spread {np.ptp((C @ UP)[Fz > args.load_sole * bw])*1e3:.2f} mm (plate level)")

# ---- footprints -----------------------------------------------------------------------------------------------------
prints = []
for c in range(2):
    on = Fz[:, c] > args.load_on * bw
    edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < 5:
            continue
        fr = np.arange(a, b)
        heavy = fr[(Fz[fr, c] > args.load_sole * bw) & ok[fr]]          # loaded enough for a reliable centre of pressure, and flagged ok by ForceBody
        prints.append(dict(c=c, fr=fr, heavy=heavy, complete=(a > 0 and b < T), x0=float(PA[fr, c].mean(0) @ FWD), y0=float(PA[fr, c].mean(0) @ LAT)))
prints.sort(key=lambda p: p["fr"][0])

# ---- sole surface per foot from the centre of pressure in the foot frame ----------------------------------------------
sole = {}
n_notok = int(sum(((Fz[p["fr"], p["c"]] > args.load_sole * bw) & ~ok[p["fr"]]).sum() for p in prints))
print(f"reliable frames: loaded above {args.load_sole:g} body weight and tau_frame_ok ({n_notok} loaded frames dropped as not ok); footprints cut by the clip end are not used for the sole fit; outlier rejection at {args.reject:g} robust sd")
basis = lambda us_, v_: np.stack([us_**k for k in range(6)] + [v_, us_ * v_], axis=1)
for c in range(2):
    use = [p for p in prints if p["c"] == c and p["complete"]] or [p for p in prints if p["c"] == c]
    fr = np.concatenate([p["heavy"] for p in use])
    Pl = np.einsum("tji,tj->ti", R[fr, c], C[fr, c] - X[fr, c])            # centre of pressure in the foot frame
    keep = np.ones(len(fr), dtype=bool)
    for it in range(10):
        mu = Pl[keep].mean(0)
        _, _, Vt = np.linalg.svd(Pl[keep] - mu, full_matrices=False)
        e1, e2, e3 = Vt
        if np.mean(np.einsum("tij,j->ti", R[fr, c], e3) @ UP) < 0:
            e3 = -e3
        if np.mean(np.einsum("tij,j->ti", R[fr, c], e1) @ FWD) < 0:
            e1 = -e1
        e2 = np.cross(e3, e1)
        u, v, w = (Pl - mu) @ e1, (Pl - mu) @ e2, (Pl - mu) @ e3
        um, usd = u[keep].mean(), u[keep].std()
        wt = np.sqrt(Fz[fr, c] / bw)
        A = basis((u - um) / usd, v)
        coef = np.linalg.lstsq(A[keep] * wt[keep, None], w[keep] * wt[keep], rcond=None)[0]
        r = w - A @ coef
        sd = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
        new_keep = np.abs(r) <= args.reject * sd if args.reject > 0 else keep
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    sole[c] = dict(mu=mu, e=(e1, e2, e3), coef=coef, um=um, usd=usd, sd=sd)
    print(f"sole of foot {SIDE[c]}: {len(fr)} reliable frames from {len(use)} footprints, {int((~keep).sum())} rejected as outliers; centre of pressure covers {np.ptp(u[keep])*1e3:.0f} mm along the foot, {np.ptp(v[keep])*1e3:.0f} mm across; distance from the best plane {np.sqrt((w[keep]**2).mean())*1e3:.2f} mm rms, from the fitted sole surface {np.sqrt((r[keep]**2).mean())*1e3:.2f} mm rms (robust sd {sd*1e3:.2f} mm)")

# ---- per footprint -----------------------------------------------------------------------------------------------------
print(f"\nfootprints (stance = vertical force > {args.load_on:g} body weight; ground height from frames > {args.load_sole:g} body weight)")
print(f"  {'#':>2} {'foot':>4} {'t0':>6} {'dur':>5} {'x':>7} {'y':>7} | {'s range [m]':>15} {'s back':>6} | {'peak Fz/BW':>10} | {'ground: mean':>12} {'slope':>9} {'rest rms':>8} {'range':>7} {'used':>4} {'out':>3} | {'ankle height range':>18}")
for k, p in enumerate(prints):
    c, fr, hv = p["c"], p["fr"], p["heavy"]
    s = PEL[fr] @ FWD - p["x0"]
    p["s"], p["k"] = s, k
    Pl = np.einsum("tji,tj->ti", R[hv, c], C[hv, c] - X[hv, c]) - sole[c]["mu"]
    e1, e2, e3 = sole[c]["e"]
    u, v, w = Pl @ e1, Pl @ e2, Pl @ e3
    r = w - basis((u - sole[c]["um"]) / sole[c]["usd"], v) @ sole[c]["coef"]
    g = -r * (np.einsum("tij,j->ti", R[hv, c], e3) @ UP)                    # height of the fitted sole point above the plate level = ground height needed there
    xg = C[hv, c] @ FWD
    good = np.abs(r) <= args.reject * sole[c]["sd"] if args.reject > 0 else np.ones(len(r), dtype=bool)
    p.update(x_out=xg[~good], g_out=g[~good], n_out=int((~good).sum()))
    hv, u, v, w, r, g, xg = hv[good], u[good], v[good], w[good], r[good], g[good], xg[good]
    lin = np.polyfit(xg, g, 1) if len(hv) > 3 and np.ptp(xg) > 1e-3 else np.array([0.0, g.mean() if len(g) else np.nan])
    p.update(g=g, xg=xg, yg=C[hv, c] @ LAT, u=u, w=w, r=r, g_mean=float(np.mean(g)) if len(g) else np.nan, lin=lin)
    rest = g - np.polyval(lin, xg) if len(g) else np.array([np.nan])
    ank = PA[fr, c] @ UP
    print(f"  {k:2d} {SIDE[c]:>4} {fr[0]*dt:6.2f} {len(fr)*dt:5.2f} {p['x0']:7.3f} {p['y0']:7.3f} | {s.min():7.3f} {s.max():7.3f} {int((np.diff(s) < 0).sum()):6d} | {Fz[fr, c].max()/bw:10.2f} | {p['g_mean']*1e3:9.2f} mm {lin[0]*1e3:6.1f} mm/m {np.sqrt((rest**2).mean())*1e3:5.2f} mm {np.ptp(g)*1e3 if len(g) else np.nan:5.2f} mm {len(g):4d} {p['n_out']:3d} | {np.ptp(ank)*1e3:15.1f} mm" + ("" if p["complete"] else "   (cut by the clip end)"))

full = [p for p in prints if p["complete"]]
print("\nspacing along the walking direction")
for c in range(2):
    xs = np.array([p["x0"] for p in prints if p["c"] == c])
    if len(xs) > 1:
        print(f"  foot {SIDE[c]}: {len(xs)} footprints, same-foot spacing {np.diff(xs).min():.3f} .. {np.diff(xs).max():.3f} m")
xa = np.array([p["x0"] for p in prints])
print(f"  consecutive footprints (left / right alternating): {np.diff(xa).min():.3f} .. {np.diff(xa).max():.3f} m;  the centre of pressure travels {np.mean([np.ptp(p['xg']) for p in full if len(p['xg'])]):.3f} m inside a footprint")

print("\nvertical force as a function of the progress s: similarity of the complete footprints of a foot")
grid = {}
for c in range(2):
    ps = [p for p in full if p["c"] == c]
    if len(ps) < 2:
        continue
    lo, hi = max(p["s"].min() for p in ps), min(p["s"].max() for p in ps)
    if hi <= lo:
        print(f"  foot {SIDE[c]}: the footprints share no common range of s")
        continue
    sg = np.linspace(lo, hi, 60)
    curves = np.stack([np.interp(sg, p["s"], Fz[p["fr"], c] / bw) if np.all(np.diff(p["s"]) > 0) else np.full(60, np.nan) for p in ps])
    mean = np.nanmean(curves, 0)
    grid[c] = (sg, curves, mean)
    print(f"  foot {SIDE[c]}: {len(ps)} footprints on the common range s = {lo:.3f} .. {hi:.3f} m; deviation from the mean curve {np.sqrt(np.nanmean((curves - mean)**2)):.3f} BW rms, {np.nanmax(np.abs(curves - mean)):.3f} BW max (peak of the mean curve {np.nanmax(mean):.2f} BW)")
gm = np.array([p["g_mean"] for p in full if len(p["g"])])
gall = np.concatenate([p["g"] for p in full])
sl = np.array([p["lin"][0] for p in full])
print(f"\nimplied ground (complete footprints, reliable frames): slopes {sl.min()*1e3:.1f} .. {sl.max()*1e3:.1f} mm/m")
print(f"implied ground: footprint mean heights {gm.min()*1e3:.2f} .. {gm.max()*1e3:.2f} mm (std {gm.std()*1e3:.2f} mm); all loaded frames {np.sqrt((gall**2).mean())*1e3:.2f} mm rms, {np.abs(gall).max()*1e3:.2f} mm max, relative to the plate level")

# ---- figure ------------------------------------------------------------------------------------------------------------
if args.png:
    INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    COL = {"r": "#257de0", "l": "#f47230"}
    NAME = {"r": "right foot", "l": "left foot"}
    fig = plt.figure(figsize=(16, 11.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.3, 1.5], hspace=0.42, wspace=0.16)
    axT, axG = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :])
    axF, axS = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])

    def style(a):
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
        a.tick_params(colors=MUTED, labelsize=8)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color(GRID)

    axT.plot(PEL @ FWD, PEL @ LAT, color=MUTED, lw=1.0, label="pelvis")
    done = set()
    for p in prints:
        sd = SIDE[p["c"]]
        axT.plot(p["xg"], p["yg"], color=COL[sd], lw=2.0, label=None if sd in done else f"{NAME[sd]}: centre of pressure")
        axT.annotate(str(p["k"]), (p["xg"].mean() if len(p["xg"]) else p["x0"], p["yg"].mean() if len(p["yg"]) else p["y0"]), xytext=(0, 9 if sd == "l" else -15), textcoords="offset points", ha="center", fontsize=8, color=MUTED)
        axG.plot(p["x_out"], p["g_out"] * 1e3, "x", ms=3.5, mew=0.8, color="#b5b5b5", label=None if (done or not len(p["x_out"])) else "rejected")
        axG.plot(p["xg"], p["g"] * 1e3, ".", ms=3.5, color=COL[sd], alpha=1.0 if p["complete"] else 0.35, label=None if sd in done else f"{NAME[sd]}: reliable frames")
        if len(p["g"]):
            xx = np.array([p["xg"].min(), p["xg"].max()])
            axG.plot(xx, np.polyval(p["lin"], xx) * 1e3, color=INK, lw=1.4, label=None if done else "smooth slope per footprint")
        done.add(sd)
    axG.axhline(0, color=MUTED, lw=0.8)
    xlim = (min(PEL @ FWD) - 0.2, max(max(p["xg"].max() for p in prints if len(p["xg"])), max(PEL @ FWD)) + 0.2)
    for a in (axT, axG):
        a.set_xlim(*xlim)
        style(a)
    axT.set_ylabel("across [m]", color=MUTED)
    axT.set_title("top view of the track (belt frame): footprints numbered in time order", loc="left", fontsize=10, color=INK)
    axT.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=8, frameon=False)
    axG.set_ylabel("ground height [mm]", color=MUTED)
    axG.set_xlabel("position along the walking direction [m]", color=MUTED)
    axG.set_title("implied ground height at the centre of pressure, relative to the plate level (0 = flat; faint = footprint cut by the clip end)", loc="left", fontsize=10, color=INK)
    axG.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=8, frameon=False)
    done = set()
    for p in prints:
        sd = SIDE[p["c"]]
        axF.plot(p["s"], Fz[p["fr"], p["c"]] / bw, color=COL[sd], lw=1.1, alpha=0.8 if p["complete"] else 0.3, label=None if sd in done else NAME[sd])
        axS.plot(p["u"] * 1e3, p["r"] * 1e3, ".", ms=3, color=COL[sd], label=None if sd in done else NAME[sd])
        done.add(sd)
    axF.set_xlabel("progress s: pelvis position relative to the footprint, along the walking direction [m]", color=MUTED)
    axF.set_ylabel("vertical force [body weight]", color=MUTED)
    axF.set_title("vertical force against progress s", loc="left", fontsize=10, color=INK)
    axS.axhline(0, color=MUTED, lw=0.8)
    axS.set_xlabel("position of the centre of pressure along the foot [mm]", color=MUTED)
    axS.set_ylabel("distance from the fitted sole [mm]", color=MUTED)
    axS.set_title("centre of pressure minus fitted sole (foot frame)", loc="left", fontsize=10, color=INK)
    for a in (axF, axS):
        style(a)
        a.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=8, frameon=False)
    fig.suptitle(f"ground diagnostic, {os.path.basename(args.npz)}: {len(prints)} footprints, {T * dt:.2f} s", x=0.01, ha="left", fontsize=11, color=INK)
    os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
    fig.savefig(args.png, dpi=130, bbox_inches="tight")
    print("saved", args.png)
