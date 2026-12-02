"""Plot feed-forward (ID) and applied (feed-forward + PD) torque of the ForceBody labels and of the paired torques.

Reads the files written by clip_check.py: <dir>/fd_labels<suffix>.npz and <dir>/fd_paired<suffix>.npz (suffix "" or "_preload").
Default figure, one row per coordinate, four columns:
  1) FB label:  feed-forward and applied torque of the label run, the PD torque is the filled band between them
  2) paired:    same for the paired run (same y axis as column 1)
  3) feed-forward difference, paired minus FB label
  4) PD torque of the two runs
--summary: one figure over all coordinates with rms / max of (variant - label), plus a printed table.

usage: python scripts/plot_torques.py out out/torques.png [--suffix _preload] [--wn 10] [--coords names or groups: pelvis leg_r leg_l lumbar arm_r arm_l lower upper all] [--t0 0 --t1 2.5] [--summary]
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("png")
ap.add_argument("--suffix", default="", help="e.g. _preload")
ap.add_argument("--coords", nargs="*", default=["pelvis_tilt", "pelvis_ty", "hip_flexion_r", "knee_angle_r", "ankle_angle_r"])
ap.add_argument("--t0", type=float, default=0.0)
ap.add_argument("--t1", type=float, default=2.5)
ap.add_argument("--summary", action="store_true", help="one figure over ALL coordinates: rms and max of (variant - label) next to the label rms, plus a printed table")
ap.add_argument("--variants", nargs="*", default=["paired"], help="variants shown with --summary")
ap.add_argument("--wn", type=float, default=10.0, help="PD frequency [Hz] of the forward run whose PD torque is shown")
ap.add_argument("--applied", type=float, default=None, help="with --summary: compare feed-forward + PD at this PD frequency instead of the feed-forward torque")
args = ap.parse_args()

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"labels": "#257de0", "regen": "#00b894", "paired": "#f47230"}
NAME = {"labels": "FB label", "regen": "regen", "paired": "paired"}

runs = {}
for v in ("labels", "regen", "paired"):
    p = os.path.join(args.dir, f"fd_{v}{args.suffix}.npz")
    if os.path.exists(p):
        runs[v] = np.load(p, allow_pickle=True)
    else:
        print(f"missing {p}, skipped")
z0 = next(iter(runs.values()))
if "tau_label" not in z0:
    raise SystemExit("these files have no tau_label / tau_ff: rerun clip_check.py with the current version")
names = [str(x) for x in z0["dof_names"]]
dt, ok, label = float(z0["dt"]), z0["ok"].astype(bool), z0["tau_label"]
T = len(label)
t = np.arange(T) * dt
LOCKED = [nm for i, nm in enumerate(names) if np.ptp(z0["q_ref"][:, i]) < 1e-6]   # constant in the clip (locked in the osim): never plotted
if LOCKED:
    print(f"locked coordinates, not plotted: {', '.join(LOCKED)}")


def curve(v):
    """torque of variant v per frame; with --applied, feed-forward + the PD torque of the same step"""
    z = runs[v]
    y = z["tau_ff"].copy()
    if args.applied is not None:
        pd = z[f"pd_wn{args.applied:g}"]
        y[:-1] += pd[1:]          # clip_check stores the PD torque of step t at index t + 1
        y[-1] = np.nan
    return y


show = [v for v in ("regen", "paired") if v in runs]
if args.applied is not None and "labels" in runs:
    show = ["labels"] + show
Y = {v: curve(v) for v in show}

# rms table over tau_frame_ok frames (whole clip)
GROUPS = {"rootM": [0, 1, 2], "rootF": [3, 4, 5], "leg": [i for i, nm in enumerate(names) if nm.split("_")[0] in ("hip", "knee", "ankle")]}
GROUPS["rest"] = [i for i in range(6, len(names)) if i not in GROUPS["leg"]]
what = f"applied torque at wn {args.applied:g} Hz" if args.applied is not None else "feed-forward torque"
print(f"{what} minus FB label, rms over tau_frame_ok frames (N·m; rootF in N)")
print(f"  {'':>14} " + " ".join(f"{g:>8}" for g in GROUPS))
print(f"  {'label rms':>14} " + " ".join(f"{np.sqrt((label[ok][:, i]**2).mean()):8.2f}" for i in GROUPS.values()))
for v in show:
    dd = (Y[v] - label)[ok]
    print(f"  {NAME[v]:>14} " + " ".join(f"{np.sqrt(np.nanmean(dd[:, i]**2)):8.2f}" for i in GROUPS.values()))

if args.summary:
    vs_ = [v for v in args.variants if v in Y]
    lab_rms = np.sqrt((label[ok]**2).mean(0))
    stat = {v: (np.sqrt(np.nanmean((Y[v] - label)[ok]**2, 0)), np.nanmax(np.abs((Y[v] - label)[ok]), 0)) for v in vs_}
    print(f"\nper coordinate, tau_frame_ok frames ({ok.sum()}): label rms | " + " | ".join(f"{v} - label: rms, max, rms / label rms" for v in vs_))
    for i, nm in enumerate(names):
        if nm in LOCKED:
            continue
        print(f"  {nm:>18} {lab_rms[i]:8.2f} | " + " | ".join(f"{stat[v][0][i]:7.2f} {stat[v][1][i]:8.2f} {100 * stat[v][0][i] / max(lab_rms[i], 1e-9):6.1f}%" for v in vs_))
    free = [i for i, nm in enumerate(names) if nm not in LOCKED]
    y = np.arange(len(free))[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.27 * len(free) + 1.6))
    ax.scatter(lab_rms[free], y, s=42, color=INK, zorder=3, label="FB label, rms")
    for k, v in enumerate(vs_):
        off = (k - (len(vs_) - 1) / 2) * 0.28
        ax.hlines(y + off, stat[v][0][free], stat[v][1][free], color=COLOR[v], lw=1.2, zorder=2)
        ax.scatter(stat[v][0][free], y + off, s=42, color=COLOR[v], zorder=3, label=f"{v} minus label, rms")
        ax.scatter(stat[v][1][free], y + off, s=42, facecolors="white", edgecolors=COLOR[v], linewidths=1.5, zorder=3, label=f"{v} minus label, max")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([names[i] for i in free], fontsize=8, color=INK)
    ax.set_ylim(-0.8, len(free) - 0.2)
    ax.set_xlabel("torque [N·m]  (pelvis_tx / ty / tz: force [N]), log scale", color=MUTED)
    ax.grid(axis="x", which="both", color=GRID, lw=0.6)
    ax.grid(axis="y", color="#f3f3f3", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"{what} minus ForceBody label, all coordinates ({ok.sum()} tau_frame_ok frames)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
    fig.savefig(args.png, dpi=150)
    print(f"saved {args.png}")
    raise SystemExit

sel = (t >= args.t0) & (t <= args.t1)
for v in ("labels", "paired"):
    if v not in runs:
        raise SystemExit(f"need fd_{v}{args.suffix}.npz for this figure")
key = f"pd_wn{args.wn:g}"
FF, PD = {}, {}
for v in ("labels", "paired"):
    FF[v] = runs[v]["tau_ff"]
    PD[v] = np.full_like(FF[v], np.nan)
    PD[v][:-1] = runs[v][key][1:]      # clip_check stores the PD torque of step t at index t + 1
SETS = {"pelvis": names[:6],
        "leg_r": [nm for nm in names if nm.endswith("_r") and nm.split("_")[0] in ("hip", "knee", "ankle", "subtalar", "mtp")],
        "leg_l": [nm for nm in names if nm.endswith("_l") and nm.split("_")[0] in ("hip", "knee", "ankle", "subtalar", "mtp")],
        "lumbar": [nm for nm in names if nm.startswith("lumbar")],
        "arm_r": [nm for nm in names if nm.endswith("_r") and nm.split("_")[0] in ("arm", "elbow", "pro", "wrist")],
        "arm_l": [nm for nm in names if nm.endswith("_l") and nm.split("_")[0] in ("arm", "elbow", "pro", "wrist")]}
SETS["lower"] = SETS["pelvis"] + SETS["leg_r"] + SETS["leg_l"]
SETS["upper"] = SETS["lumbar"] + SETS["arm_r"] + SETS["arm_l"]
SETS["all"] = names
args.coords = [c for x in args.coords for c in SETS.get(x, [x])]     # group names expand to their coordinates
coords = [c for c in args.coords if c in names and c not in LOCKED]
for c in args.coords:
    if c not in names:
        print(f"unknown coordinate {c}; available: {', '.join(names)}")
rms = lambda x: np.sqrt(np.nanmean(x[ok]**2))


def robust(arrs):
    """symmetric y limit from the 99.5th percentile, so one outlier frame does not set the scale"""
    return 1.25 * max(np.nanpercentile(np.abs(a[sel & ok]), 99.5) for a in arrs) + 1e-9


fig, axes = plt.subplots(len(coords), 4, figsize=(20, 2.4 * len(coords) + 1.0), sharex=True, squeeze=False)
for r, c in enumerate(coords):
    i = names.index(c)
    unit = "N" if i in (3, 4, 5) else "N·m"
    ax = axes[r]
    for a, v in zip(ax[:2], ("labels", "paired")):
        ff, ap_ = FF[v][:, i], FF[v][:, i] + PD[v][:, i]
        a.fill_between(t[sel], ff[sel], ap_[sel], color=COLOR[v], alpha=0.35, lw=0, label="PD")
        a.plot(t[sel], ap_[sel], color=COLOR[v], lw=1.0, label="applied")
        a.plot(t[sel], ff[sel], color=INK, lw=1.4, label="feed-forward")
        a.set_title(f"PD rms {rms(PD[v][:, i]):.2f} {unit}", loc="right", fontsize=8, color=MUTED, pad=3)
    lo = min(a.get_ylim()[0] for a in ax[:2]); hi = max(a.get_ylim()[1] for a in ax[:2])
    for a in ax[:2]:
        a.set_ylim(lo, hi)
    dff = FF["paired"][:, i] - label[:, i]
    ax[2].plot(t[sel], dff[sel], color=INK, lw=1.3)
    ax[2].set_title(f"rms {rms(dff):.2f} {unit}", loc="right", fontsize=8, color=MUTED, pad=3)
    lim = robust([dff]); ax[2].set_ylim(-lim, lim)
    for v in ("labels", "paired"):
        ax[3].plot(t[sel], PD[v][sel, i], color=COLOR[v], lw=1.3, label=f"{NAME[v]}  (rms {rms(PD[v][:, i]):.2f} {unit})")
    lim = robust([PD["labels"][:, i], PD["paired"][:, i]]); ax[3].set_ylim(-lim, lim)
    ax[3].legend(loc="lower right", bbox_to_anchor=(1.0, 0.98), fontsize=8, frameon=False, ncol=2, borderaxespad=0)
    ax[0].set_ylabel(f"{c}\n[{unit}]", color=INK)
    for a in ax:
        if a in (ax[2], ax[3]):
            a.axhline(0, color=MUTED, lw=0.6)
        for k in np.where(~ok & sel)[0]:      # frames ForceBody flags as not ok
            a.axvspan(t[k] - dt / 2, t[k] + dt / 2, color="#f0f0f0", lw=0)
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
        a.tick_params(colors=MUTED, labelsize=8)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color(GRID)
for a, ttl in zip(axes[0], ("FB label: feed-forward and applied", "paired: feed-forward and applied", "feed-forward difference: paired minus FB label", f"PD torque at wn {args.wn:g} Hz")):
    a.set_title(ttl, loc="left", fontsize=10, color=INK, pad=24)
for a in axes[0, :2]:
    a.legend(loc="lower left", bbox_to_anchor=(0.0, 0.98), fontsize=8, frameon=False, ncol=3, borderaxespad=0, handlelength=1.5, columnspacing=1.0)
for a in axes[-1]:
    a.set_xlabel("time [s]", color=MUTED)
    a.set_xlim(args.t0, min(args.t1, t[-1]))
fig.suptitle(f"feed-forward (ID) and PD torque, FB label vs paired, PD wn {args.wn:g} Hz{', with knee preload' if 'preload' in args.suffix else ''};  grey vertical bands: tau_frame_ok false", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.97))
os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
fig.savefig(args.png, dpi=150)
print(f"saved {args.png}")
