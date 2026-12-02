"""Curves of the feed-forward torque and the PD correction for the runs of hold_check.py (shorter physics step, 10 ms command step).

Give one npz per run (hold_check.py --out, same --substeps, different --ff). One row per coordinate:
  first column:  the feed-forward candidates over time: FB label, paired at 10 ms, paired at the current substep count (hold)
  one column per run: feed-forward of that run (dark line) and applied torque = feed-forward + PD (colored line), PD is the filled band
  last column:   PD torque of every run (mean over the substeps of each frame)

usage: python scripts/plot_hold.py out/fd/hold_s10_hold.npz out/fd/hold_s10_paired1.npz out/fd/hold_s10_label.npz --png out/fd/hold_s10.png [--wn 10] [--coords leg_r] [--t0 0 --t1 1.5]
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("npz", nargs="+")
ap.add_argument("--png", required=True)
ap.add_argument("--wn", type=float, default=10.0, help="PD frequency [Hz] of the forward run shown")
ap.add_argument("--coords", nargs="*", default=["pelvis_tilt", "pelvis_ty", "hip_flexion_r", "knee_angle_r", "ankle_angle_r"])
ap.add_argument("--t0", type=float, default=0.0)
ap.add_argument("--t1", type=float, default=1.5)
args = ap.parse_args()

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"label": "#257de0", "paired1": "#f47230", "hold": "#00b894"}
runs = [np.load(p, allow_pickle=True) for p in args.npz]
z0 = runs[0]
S = int(z0["substeps"])
NAME = {"label": "FB label", "paired1": "paired at 10 ms", "hold": f"paired at {10 / S:g} ms (hold)"}
names = [str(x) for x in z0["dof_names"]]
dt, ok = float(z0["dt"]), z0["ok"].astype(bool)[:-1]
K = len(z0["tau_hold"])
t = np.arange(K) * dt
key = f"pdm_wn{args.wn:g}"
for p, z in zip(args.npz, runs):
    if key not in z:
        raise SystemExit(f"{p} has no {key}: rerun hold_check.py (current version) with --wn {args.wn:g} --out")
    if int(z["substeps"]) != S:
        raise SystemExit("the runs must share --substeps")
LOCKED = [nm for i, nm in enumerate(names) if np.ptp(z0["q_ref"][:, i]) < 1e-6]
SETS = {"pelvis": names[:6],
        "leg_r": [nm for nm in names if nm.endswith("_r") and nm.split("_")[0] in ("hip", "knee", "ankle", "subtalar", "mtp")],
        "leg_l": [nm for nm in names if nm.endswith("_l") and nm.split("_")[0] in ("hip", "knee", "ankle", "subtalar", "mtp")],
        "lumbar": [nm for nm in names if nm.startswith("lumbar")],
        "arm_r": [nm for nm in names if nm.endswith("_r") and nm.split("_")[0] in ("arm", "elbow", "pro", "wrist")],
        "arm_l": [nm for nm in names if nm.endswith("_l") and nm.split("_")[0] in ("arm", "elbow", "pro", "wrist")]}
SETS["lower"] = SETS["pelvis"] + SETS["leg_r"] + SETS["leg_l"]
SETS["upper"] = SETS["lumbar"] + SETS["arm_r"] + SETS["arm_l"]
SETS["all"] = names
coords = [c for x in args.coords for c in SETS.get(x, [x])]
for c in coords:
    if c not in names:
        print(f"unknown coordinate {c}; available: {', '.join(names)}")
coords = [c for c in coords if c in names and c not in LOCKED]
sel = (t >= args.t0) & (t <= args.t1)
rms = lambda x: np.sqrt(np.nanmean(x[ok]**2))
CAND = {"label": z0["tau_label"][:K], "paired1": z0["tau_paired1"], "hold": z0["tau_hold"]}
ffs = [str(z["ff"]) for z in runs]


def style(a):
    a.grid(color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.tick_params(colors=MUTED, labelsize=8)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        a.spines[sp].set_color(GRID)


nc = len(runs) + 2
fig, axes = plt.subplots(len(coords), nc, figsize=(5.2 * nc, 2.4 * len(coords) + 1.2), sharex=True, squeeze=False)
for r, c in enumerate(coords):
    i = names.index(c)
    unit = "N" if i in (3, 4, 5) else "N·m"
    ax = axes[r]
    for v in ("hold", "paired1", "label"):
        ax[0].plot(t[sel], CAND[v][sel, i], color=COLOR[v], lw=1.6 if v == "label" else 1.1, label=NAME[v], zorder=3 if v == "label" else 2)
    ax[0].set_title(f"minus FB label, rms: 10 ms {rms(CAND['paired1'][:, i] - CAND['label'][:, i]):.1f}, hold {rms(CAND['hold'][:, i] - CAND['label'][:, i]):.1f} {unit}", loc="right", fontsize=8, color=MUTED, pad=3)
    ax[0].set_ylabel(f"{c}\n[{unit}]", color=INK)
    for a, z, v in zip(ax[1:-1], runs, ffs):
        ff, pd = z["tau_ff"][:K, i], z[key][:, i]
        a.fill_between(t[sel], ff[sel], (ff + pd)[sel], color=COLOR[v], alpha=0.35, lw=0, label="PD")
        a.plot(t[sel], (ff + pd)[sel], color=COLOR[v], lw=1.0, label="applied")
        a.plot(t[sel], ff[sel], color=INK, lw=1.3, label="feed-forward")
        a.set_title(f"PD rms {rms(pd):.2f} {unit}", loc="right", fontsize=8, color=MUTED, pad=3)
        ax[-1].plot(t[sel], pd[sel], color=COLOR[v], lw=1.2, label=f"{NAME[v]}  ({rms(pd):.2f})")
    lo = min(a.get_ylim()[0] for a in ax[:-1]); hi = max(a.get_ylim()[1] for a in ax[:-1])
    for a in ax[:-1]:
        a.set_ylim(lo, hi)
    ax[-1].axhline(0, color=MUTED, lw=0.6)
    ax[-1].legend(loc="lower right", bbox_to_anchor=(1.0, 0.98), fontsize=7.5, frameon=False, ncol=len(runs), borderaxespad=0, handlelength=1.2, columnspacing=0.8)
    for a in ax:
        style(a)
titles = ["feed-forward candidates"] + [f"run: {NAME[v]}" for v in ffs] + ["PD torque (legend: rms)"]
for a, ttl in zip(axes[0], titles):
    a.set_title(ttl, loc="left", fontsize=10, color=INK, pad=24)
for a in axes[0, :-1]:
    a.legend(loc="lower left", bbox_to_anchor=(0.0, 0.98), fontsize=8, frameon=False, ncol=3, borderaxespad=0, handlelength=1.5, columnspacing=1.0)
for a in axes[-1]:
    a.set_xlabel("time [s]", color=MUTED)
    a.set_xlim(args.t0, min(args.t1, t[-1]))
alive = ", ".join(f"{NAME[v]}: {int(z[f'alive_wn{args.wn:g}']) * dt:.2f} s" for z, v in zip(runs, ffs))
fig.suptitle(f"physics step {dt / S * 1e3:g} ms ({S} substeps), command step {dt * 1e3:g} ms, PD wn {args.wn:g} Hz evaluated every {'physics step' if str(z0['pd_rate']) == 'sub' else 'frame'};  survived: {alive}", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.97))
os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
fig.savefig(args.png, dpi=130)
print(f"saved {args.png}")
