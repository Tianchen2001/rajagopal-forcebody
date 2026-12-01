"""Verify the exported MJCF against the nimble skeleton: FK and inverse dynamics at random states.

usage: python scripts/verify_mjcf.py <osim> <model.xml> [n_samples]
Coupled knee joints are eliminated analytically (q_dep = poly(theta)), so torques are compared
on the 37 ForceBody coordinates: tau = G^T qfrc_inverse.
"""
import json
import os
import sys

import mujoco
import numpy as np
import nimblephysics as nimble
from numpy.polynomial import polynomial as P

osim, xml = os.path.abspath(sys.argv[1]), sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 200
meta = json.load(open(os.path.splitext(xml)[0] + ".json"))
s = nimble.biomechanics.OpenSimParser.parseOsim(osim).skeleton
s.setGravity(np.array([0.0, -meta["gravity"], 0.0]))
n = s.getNumDofs()
names = meta["dof_names"]

m = mujoco.MjModel.from_xml_path(xml)
d = mujoco.MjData(m)
m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_EQUALITY | mujoco.mjtDisableBit.mjDSBL_CONTACT
adr = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in names])
coup = [(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, c["joint"])], names.index(c["driver"]), np.array(c["polycoef"])) for c in meta["couplings"]]
print(f"mujoco: nq {m.nq} nv {m.nv} nbody {m.nbody - 1} mass {m.body_mass.sum():.6f} | nimble: dofs {n} mass {s.getMass():.6f}")


def expand(q, qd, qdd):
    Q, V, A = np.zeros(m.nv), np.zeros(m.nv), np.zeros(m.nv)
    G = np.zeros((m.nv, n))
    Q[adr], V[adr], A[adr] = q, qd, qdd
    G[adr, np.arange(n)] = 1.0
    for a, k, c in coup:
        d1, d2 = P.polyval(q[k], P.polyder(c)), P.polyval(q[k], P.polyder(c, 2))
        Q[a], V[a], A[a] = P.polyval(q[k], c), d1 * qd[k], d1 * qdd[k] + d2 * qd[k] ** 2
        G[a, k] = d1
    return Q, V, A, G


rng = np.random.default_rng(0)
lo = np.array([s.getDofByIndex(i).getPositionLowerLimit() for i in range(n)])
hi = np.array([s.getDofByIndex(i).getPositionUpperLimit() for i in range(n)])
lo, hi = np.clip(lo, -1.0, 1.0), np.clip(hi, -1.0, 1.0)
custom = sorted({k for _, k, _ in coup})
for k in custom:
    lo[k], hi[k] = max(s.getDofByIndex(k).getPositionLowerLimit(), 0.0), min(s.getDofByIndex(k).getPositionUpperLimit(), 2.0)

pos_err, rot_err, tau_err, tau_mag = [], [], [], []
for _ in range(N):
    q = rng.uniform(lo, hi)
    q[:3] = rng.uniform(-0.5, 0.5, 3)
    qd, qdd = rng.normal(0, 2.0, n), rng.normal(0, 10.0, n)
    s.setPositions(q); s.setVelocities(qd)
    tau_n = s.getInverseDynamics(qdd)
    Q, V, A, G = expand(q, qd, qdd)
    d.qpos[:], d.qvel[:], d.qacc[:] = Q, V, A
    mujoco.mj_inverse(m, d)
    tau_m = G.T @ d.qfrc_inverse
    tau_err.append(tau_m - tau_n); tau_mag.append(tau_n)
    for bi in range(s.getNumBodyNodes()):
        b = s.getBodyNode(bi)
        T = b.getWorldTransform().matrix()
        mb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b.getName())
        pos_err.append(np.linalg.norm(d.xpos[mb] - T[:3, 3]))
        rot_err.append(np.arccos(np.clip((np.trace(d.xmat[mb].reshape(3, 3).T @ T[:3, :3]) - 1) / 2, -1, 1)))
tau_err, tau_mag = np.array(tau_err), np.array(tau_mag)
print(f"FK   body position err: max {max(pos_err)*1e3:.5f} mm | orientation err: max {max(rot_err)*1e3:.5f} mrad")
print(f"ID   torque err: max {np.abs(tau_err).max():.5f}, rms {np.sqrt((tau_err**2).mean()):.5f} (torque rms {np.sqrt((tau_mag**2).mean()):.2f}) [N·m / N]")
worst = np.argsort(-np.abs(tau_err).max(0))[:6]
print("     worst dofs:", ", ".join(f"{names[i]} {np.abs(tau_err[:, i]).max():.4f}" for i in worst))
