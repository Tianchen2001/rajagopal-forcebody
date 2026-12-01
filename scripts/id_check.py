"""ID consistency check: nimble ID on the pass-2 skeleton vs ForceBody torque labels.

usage: python scripts/id_check.py <osim> <trial.npz> [out.npz]
"""
import os
import sys
import numpy as np
import nimblephysics as nimble

osim, npz = os.path.abspath(sys.argv[1]), sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else None

s = nimble.biomechanics.OpenSimParser.parseOsim(osim).skeleton
n = s.getNumDofs()
d = np.load(npz, allow_pickle=True)
q, qd, qdd = (d[k].astype(np.float64) for k in ("q_gt", "qd_gt", "qdd_gt"))
T = q.shape[0]
bodies = [s.getBodyNode(str(b)) for b in d["contact_bodies"]]
names = [s.getDofByIndex(i).getName() for i in range(n)]
ok = d["tau_frame_ok"].astype(bool)

FLIP = np.array([-1.0, 1.0, -1.0])  # skel_world -> addb_lab
forces = {
    "raw": (d["grf"], d["cop"], d["contact_torque"]),
    "aligned_flipped": (d["grf_aligned"] * FLIP, d["cop_aligned_foot"] * FLIP, d["contact_torque_aligned"] * FLIP),
}
forces = {k: tuple(a.astype(np.float64) for a in v) for k, v in forces.items()}


def run_id(g, F, P, M):
    s.setGravity(np.array([0.0, -g, 0.0]))
    tau = np.zeros((T, n))
    for t in range(T):
        s.setPositions(q[t])
        s.setVelocities(qd[t])
        tau[t] = s.getInverseDynamics(qdd[t])
        for c, b in enumerate(bodies):
            f = F[t, c]
            if not np.any(f) and not np.any(M[t, c]):
                continue
            p = b.getWorldTransform().translation()
            m_o = M[t, c] + np.cross(P[t, c] - p, f)  # moment about the body origin
            tau[t] -= s.getWorldJacobian(b).T @ np.concatenate([m_o, f])
    return tau


def rmse(a, b, idx):
    return float(np.sqrt(np.mean((a[ok][:, idx] - b[ok][:, idx]) ** 2)))


LEG = [i for i, nm in enumerate(names) if nm.split("_")[0] in ("hip", "knee", "ankle")]
ROOT_M, ROOT_F = [0, 1, 2], [3, 4, 5]
labels = {"tau_selfconsistent": d["tau_selfconsistent"].astype(np.float64), "tau_gt_det": d["tau_gt_det"].astype(np.float64)}

print(f"frames {T}, tau_frame_ok {ok.sum()}, mass {s.getMass():.4f}, leg dofs {len(LEG)}")
print(f"{'gravity':>8} {'forces':>16} {'label':>19} | {'rootM':>8} {'rootF':>8} {'leg':>8}   (RMSE: N·m, N, N·m)")
res = {}
for g in (9.81, 9.80665):
    for fk, (F, P, M) in forces.items():
        tau = run_id(g, F, P, M)
        res[(g, fk)] = tau
        for lk, lab in labels.items():
            print(f"{g:8.5f} {fk:>16} {lk:>19} | {rmse(tau, lab, ROOT_M):8.3f} {rmse(tau, lab, ROOT_F):8.3f} {rmse(tau, lab, LEG):8.3f}")

best = min(((k, lk) for k in res for lk in labels), key=lambda x: rmse(res[x[0]], labels[x[1]], list(range(n))))
(g, fk), lk = best
tau, lab, sig = res[(g, fk)], labels[lk], d["sigma_tau"].astype(np.float64)
print(f"\nbest: gravity {g}, forces {fk}, label {lk}")
print(f"{'dof':>18} {'rmse':>9} {'max|err|':>9} {'label rms':>10} {'med sigma':>10} {'corr':>7}")
for i, nm in enumerate(names):
    e = tau[ok, i] - lab[ok, i]
    c = np.corrcoef(tau[ok, i], lab[ok, i])[0, 1] if np.std(lab[ok, i]) > 1e-9 and np.std(tau[ok, i]) > 1e-9 else float("nan")
    print(f"{nm:>18} {np.sqrt(np.mean(e**2)):9.4f} {np.abs(e).max():9.4f} {np.sqrt(np.mean(lab[ok, i]**2)):10.3f} {np.median(sig[ok, i]):10.3f} {c:7.4f}")
if out:
    np.savez(out, tau_nimble=tau, gravity=g, forces=fk, label=lk, dof_names=np.array(names))
    print("saved", out)
