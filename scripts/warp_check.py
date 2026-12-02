"""Does the model behave the same in MuJoCo Warp as in CPU MuJoCo? (first step of the GPU port; no RL involved)

Both backends get the same model (with the lock equalities of the RL environment), the same states and the same forces.
  A  inverse dynamics on every frame of the clip (paired accelerations, equality off): generalized force, Warp vs CPU
  B  one forward step from every frame with the paired torques + foot wrench + knee preload (equality on): next state, Warp vs CPU,
     and each against the reference
  C  closed-loop run from frame 0 with the PD targets of the reference solution (forces recomputed from the current state every
     step by the same CPU code for both backends): Warp trajectory vs CPU trajectory

usage: python scripts/warp_check.py <model.xml> <clip.npz exported by contact_check.py --export> [--device cuda:0] [--steps 150]
needs: uv add "mujoco-warp~=4.0.1"
"""
import argparse

import mujoco
import numpy as np
import warp as wp

wp.config.quiet = True
import mujoco_warp as mjw

from rajagopal_forcebody.env import FBTrackEnv

ap = argparse.ArgumentParser()
ap.add_argument("xml")
ap.add_argument("clip")
ap.add_argument("--device", default=None, help="warp device, e.g. cuda:0 or cpu (default: warp's default)")
ap.add_argument("--steps", type=int, default=150)
args = ap.parse_args()
if args.device:
    wp.set_device(args.device)
print(f"warp {wp.__version__}, device {wp.get_device()}, mujoco {mujoco.__version__}; Warp computes in single precision")

env = FBTrackEnv(args.xml, args.clip, action_mode="residual", rsi=False, horizon=10**9)     # paired torques, zero residual
mjm, T, h = env.m, env.T, env.dt
nq, nv, nu = mjm.nq, mjm.nv, mjm.nu
names = env.names
grp = {"pelvis rotation [deg]": [0, 1, 2], "pelvis position [mm]": [3, 4, 5], "leg joints [deg]": [i for i, nm in enumerate(names) if nm.split("_")[0] in ("hip", "knee", "ankle")],
       "other joints [deg]": [i for i, nm in enumerate(names) if i >= 6 and nm.split("_")[0] not in ("hip", "knee", "ankle")]}
unit = lambda g: 1e3 if "mm" in g else np.degrees(1.0)


def to_warp(d, **arrs):
    for k, v in arrs.items():
        getattr(d, k).assign(np.ascontiguousarray(v, dtype=np.float32))


def report(title, a, b):
    """a, b: [N, 37] coordinate values; prints rms / max of a - b per group"""
    print(f"  {title}")
    for g, idx in grp.items():
        e = (a[:, idx] - b[:, idx]) * unit(g)
        print(f"      {g:22s} rms {np.sqrt((e**2).mean()):10.5f}   max {np.abs(e).max():10.5f}")


# ---- A: inverse dynamics ----------------------------------------------------------------------------------------------------
N = T - 1
qacc = (env.qvel_ref[1:] - env.qvel_ref[:-1]) / h
flags = mjm.opt.disableflags
mjm.opt.disableflags = int(flags) | int(mujoco.mjtDisableBit.mjDSBL_EQUALITY)
dc = mujoco.MjData(mjm)
inv_cpu = np.zeros((N, nv))
for t in range(N):
    dc.qpos[:], dc.qvel[:], dc.qacc[:] = env.qpos_ref[t], env.qvel_ref[t], qacc[t]
    mujoco.mj_inverse(mjm, dc)
    inv_cpu[t] = dc.qfrc_inverse
mw = mjw.put_model(mjm)
dw = mjw.make_data(mjm, nworld=N)
to_warp(dw, qpos=env.qpos_ref[:N], qvel=env.qvel_ref[:N], qacc=qacc)
mjw.inverse(mw, dw)
inv_w = dw.qfrc_inverse.numpy().astype(np.float64)
mjm.opt.disableflags = flags
G_rot = [int(a) for i, a in enumerate(env.adr) if i not in (3, 4, 5)]
G_tr = [int(env.adr[i]) for i in (3, 4, 5)]
print(f"\n[A] inverse dynamics on {N} frames, Warp minus CPU (generalized force; N m on rotations, N on pelvis translation)")
for lab, idx in (("rotational coordinates", G_rot), ("pelvis translation", G_tr)):
    e = inv_w[:, idx] - inv_cpu[:, idx]
    print(f"      {lab:24s} rms {np.sqrt((e**2).mean()):.5f}   max {np.abs(e).max():.5f}   (CPU values rms {np.sqrt((inv_cpu[:, idx]**2).mean()):.2f})")

# ---- B: one forward step from every frame ----------------------------------------------------------------------------------------
ctrl, qfrc, q1_cpu = np.zeros((N, nu)), np.zeros((N, nv)), np.zeros((N, nq))
zero = np.zeros(env.action_space.shape)
for t in range(N):
    env.d.qpos[:], env.d.qvel[:] = env.qpos_ref[t], env.qvel_ref[t]
    env.d.qacc_warmstart[:] = 0
    env.apply_forces(zero, t)
    ctrl[t], qfrc[t] = env.d.ctrl, env.d.qfrc_applied
    mujoco.mj_step(mjm, env.d)
    q1_cpu[t] = env.d.qpos
mw = mjw.put_model(mjm)
dw = mjw.make_data(mjm, nworld=N)
to_warp(dw, qpos=env.qpos_ref[:N], qvel=env.qvel_ref[:N], ctrl=ctrl, qfrc_applied=qfrc)
mjw.step(mw, dw)
q1_w = dw.qpos.numpy().astype(np.float64)
adr_q = np.array([mjm.jnt_qposadr[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in names])
print(f"\n[B] one {h*1e3:.0f} ms step from each of {N} reference frames, paired torques + foot wrench + knee preload, equality on")
report("Warp minus CPU", q1_w[:, adr_q], q1_cpu[:, adr_q])
report("CPU minus reference (for scale)", q1_cpu[:, adr_q], env.qpos_ref[1:, adr_q])
report("Warp minus reference", q1_w[:, adr_q], env.qpos_ref[1:, adr_q])

# ---- C: closed-loop run, PD targets of the reference solution ------------------------------------------------------------------
e_cpu = FBTrackEnv(args.xml, args.clip, target_base="paired", rsi=False, horizon=10**9)
e_frc = FBTrackEnv(args.xml, args.clip, target_base="paired", rsi=False, horizon=10**9)       # force calculator fed with the Warp state
zero = np.zeros(e_cpu.action_space.shape)
e_cpu.reset(); e_frc.reset()
mw = mjw.put_model(mjm)
dw = mjw.make_data(mjm, nworld=1)
to_warp(dw, qpos=e_cpu.qpos_ref[:1], qvel=e_cpu.qvel_ref[:1])
K = min(args.steps, T - 2)
qc, qw = np.zeros((K, nq)), np.zeros((K, nq))
for k in range(K):
    e_cpu.apply_forces(zero, k)
    mujoco.mj_step(mjm, e_cpu.d)
    qc[k] = e_cpu.d.qpos
    e_frc.d.qpos[:], e_frc.d.qvel[:] = dw.qpos.numpy()[0], dw.qvel.numpy()[0]
    e_frc.apply_forces(zero, k)
    to_warp(dw, ctrl=e_frc.d.ctrl[None], qfrc_applied=e_frc.d.qfrc_applied[None])
    mjw.step(mw, dw)
    qw[k] = dw.qpos.numpy()[0]
print(f"\n[C] closed loop from frame 0, PD targets of the reference solution (CPU alone survives about 1.6 s): largest joint / pelvis-angle difference [deg]")
ROTq = adr_q[[i for i in range(len(names)) if i not in (3, 4, 5)]]
print("      step    Warp - CPU    CPU - reference    Warp - reference")
for k in [0, 1, 2, 4, 9, 19, 49, 99, 149]:
    if k < K:
        f = lambda a, b: np.degrees(np.abs(a[ROTq] - b[ROTq]).max())
        print(f"      {k + 1:4d}   {f(qw[k], qc[k]):11.5f}   {f(qc[k], e_cpu.qpos_ref[k + 1]):14.5f}   {f(qw[k], e_cpu.qpos_ref[k + 1]):15.5f}")
print("\nreading: [A] and [B] should differ by single-precision round-off only (about 1e-4 relative). In [C] the difference grows because the\nsystem is unstable (errors multiply by about 2.7 per step without feedback); what matters is that Warp tracks the reference as well as CPU does.")
