"""Joint torques of a trained policy against the paired (ForceBody-consistent) torques.

Reads out/rl/<name>/eval.npz written by `train_ppo.py --eval` (deterministic policy, started at frame 0).
One row per joint, two columns:
  left   the torque the policy applied at every 10 ms step, and the paired torque
  right  the same after a low-pass filter (default 6 Hz, zero phase): is the slow part of the policy torque the paired torque,
         with jitter on top, or is it a different torque altogether?

usage: python scripts/plot_policy_torques.py out/rl/<name> out/rl/<name>/torques_leg_r.png [--coords leg_r] [--t0 0 --t1 3] [--cut 6]
       coords: joint names or groups leg_r leg_l lumbar arm_r arm_l lower upper all
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("png")
ap.add_argument("--coords", nargs="*", default=["leg_r"])
ap.add_argument("--t0", type=float, default=0.0)
ap.add_argument("--t1", type=float, default=3.0)
ap.add_argument("--skip", type=float, default=0.3, help="seconds at the start left out of the printed and titled statistics (start-up transient, filter edge)")
ap.add_argument("--cut", type=float, default=6.0, help="low-pass cut-off [Hz] for the right column")
args = ap.parse_args()

z = np.load(os.path.join(args.run, "eval.npz"), allow_pickle=True)
names = [str(x) for x in z["dof_names"]]
ctrl = [int(i) for i in z["ctrl_idx"]]
cn = [names[i] for i in ctrl]
pol, ref, dt = z["tau_policy"], z["tau_paired"], float(z["dt"])
T = len(pol)
t = np.arange(T) * dt
b, a = butter(2, args.cut / (0.5 / dt))
pol_lp, ref_lp = filtfilt(b, a, pol, axis=0), filtfilt(b, a, ref, axis=0)

grp = lambda side, keys: [nm for nm in cn if nm.endswith("_" + side) and nm.split("_")[0] in keys]
SETS = {"leg_r": grp("r", ("hip", "knee", "ankle")), "leg_l": grp("l", ("hip", "knee", "ankle")), "lumbar": [nm for nm in cn if nm.startswith("lumbar")],
        "arm_r": grp("r", ("arm", "elbow", "pro")), "arm_l": grp("l", ("arm", "elbow", "pro"))}
SETS["lower"], SETS["upper"], SETS["all"] = SETS["leg_r"] + SETS["leg_l"], SETS["lumbar"] + SETS["arm_r"] + SETS["arm_l"], cn
coords = [c for x in args.coords for c in SETS.get(x, [x]) if c in cn]

K0 = int(round(args.skip / dt))
rms = lambda x: np.sqrt((x[K0:]**2).mean())
corr = lambda x, y: np.corrcoef(x[K0:], y[K0:])[0, 1]
print(f"{T} steps ({T * dt:.2f} s), statistics without the first {args.skip:g} s. Per joint [N m]: paired rms | policy rms | policy - paired rms | after {args.cut:g} Hz low-pass: policy - paired rms, correlation")
for j, nm in enumerate(cn):
    print(f"  {nm:18s} {rms(ref[:, j]):7.1f} | {rms(pol[:, j]):7.1f} | {rms(pol[:, j] - ref[:, j]):7.1f} | {rms(pol_lp[:, j] - ref_lp[:, j]):7.1f}  {corr(pol_lp[:, j], ref_lp[:, j]):+.2f}")

INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
sel = (t >= args.t0) & (t <= args.t1)
fig, axes = plt.subplots(len(coords), 2, figsize=(15, 2.4 * len(coords) + 1.0), sharex=True, squeeze=False)
for r, nm in enumerate(coords):
    j = cn.index(nm)
    a0, a1 = axes[r]
    a0.plot(t[sel], pol[sel, j], color=BLUE, lw=0.9, label="policy")
    a0.plot(t[sel], ref[sel, j], color=INK, lw=1.6, label="paired")
    a1.plot(t[sel], pol_lp[sel, j], color=BLUE, lw=1.4, label="policy, low-pass")
    a1.plot(t[sel], ref_lp[sel, j], color=INK, lw=1.6, label="paired, low-pass")
    lim = 1.3 * max(np.abs(pol_lp[sel, j]).max(), np.abs(ref_lp[sel, j]).max())
    a1.set_ylim(-lim, lim)
    a0.set_ylabel(f"{nm}\n[N m]", color=INK)
    a0.set_title(f"rms: policy {rms(pol[:, j]):.0f}, paired {rms(ref[:, j]):.0f}, difference {rms(pol[:, j] - ref[:, j]):.0f}", loc="right", fontsize=8, color=MUTED, pad=3)
    a1.set_title(f"difference rms {rms(pol_lp[:, j] - ref_lp[:, j]):.1f}, correlation {corr(pol_lp[:, j], ref_lp[:, j]):+.2f}", loc="right", fontsize=8, color=MUTED, pad=3)
    for a_ in (a0, a1):
        a_.grid(color=GRID, lw=0.6); a_.set_axisbelow(True); a_.tick_params(colors=MUTED, labelsize=8)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a_.spines[sp].set_color(GRID)
axes[0, 0].set_title("torque at every step", loc="left", fontsize=10, color=INK, pad=22)
axes[0, 1].set_title(f"after a {args.cut:g} Hz low-pass filter", loc="left", fontsize=10, color=INK, pad=22)
for a_ in axes[0]:
    a_.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=8, frameon=False, ncol=2, borderaxespad=0)
for a_ in axes[-1]:
    a_.set_xlabel("time [s]", color=MUTED)
    a_.set_xlim(args.t0, min(args.t1, t[-1]))
fig.suptitle(f"policy torque vs paired torque, {os.path.basename(os.path.normpath(args.run))}", x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.97))
os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
fig.savefig(args.png, dpi=140)
print(f"saved {args.png}")
