"""Single-clip tracking environment on the ForceBody twin (CPU MuJoCo, gymnasium API).

The person is the fixed MJCF model. Per step (one physics step = one data frame, Euler):
  - contact: the measured foot wrench of the current frame, attached to the ankle joint centre (zero when the data has no force,
    never pulls down)
  - pelvis: the paired 6-DoF residual of the current frame (not controlled by the policy)
  - knee: follower preload (if the clip was exported with --preload), knee equality on
  - locked coordinates (constant in the clip, locked in the osim: subtalar, mtp, wrist): joint equality constraints added at load
    time (lock="equality", default) or a computed-torque PD (lock="pd"); never controlled by the policy
  - policy: one action per remaining joint

Interfaces kept open (constructor arguments):
  action_mode  "pd"       pd_kind "lambda" (default): every joint at wn; "lambda_var": heavy joints at a lower frequency (between wn_min
                          and wn), which makes them softer in N m/rad. Both use the computed-torque form described next.
                          PD target = base + action * act_scale [rad] (act_scale per joint, by default sized so the reference solution fits in [-1, 1]), torque = Lambda(q) (kp (target - q) + kd (vel_target - qd)),
                          Lambda = joint-space inertia with the pelvis free, kp = (2 pi wn)^2, kd = 2 zeta 2 pi wn     (default)
               "torque"   torque = action * torque scale                 (no prior)
               "residual" torque = paired torque + action * torque scale
  target_base  "nominal"  PD target around the mean pose of the clip, velocity target 0                              (default)
               "ref"      PD target around the reference pose of the next frame, velocity target = reference velocity
               "paired"   PD target around the targets that reproduce the paired (ForceBody-consistent) torques: inverse dynamics as a
                          prior. Zero action = the paired torques plus the PD feedback; the action range is act_frac of the no-prior range
  ck           (KS, CS, KR, CR) load-scaled spring-damper of the foot towards the reference foot of the current frame; default off
  term_rot / term_pos   termination thresholds;  rsi  random start frame;  horizon  episode length in steps
Reward: motion tracking only (joint angles, pelvis pose, joint velocities), each in [0, 1] with weights 0.6 / 0.3 / 0.1; no torque or
force terms. Optional regularizer rate_w * sum_j (a_j[t] - a_j[t-1])^2 (action_rate_l2 of the mjlab tracking task; there the weight is
0.1 against tracking terms that sum to 5, i.e. 0.02 on the scale used here). The mjlab task has two more penalties, joint limits and
self-collision; they do not apply here (the model has no joint limits and contact is off).

clip file: scripts/contact_check.py <xml> <trial.npz> --paired --preload --belt auto --cval time --export out/rl/clip.npz
"""
import json
import os

import gymnasium as gym
import mujoco
import numpy as np
from numpy.polynomial import polynomial as P

UP = 1  # lab frame: y is up


class FBTrackEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, xml, clip, action_mode="pd", target_base="nominal", act_scale=None, pd_kind="lambda", pd_angle=0.3, wn_min=3.0, act_frac=0.05, rate_w=0.0, obs_last_action=True, wn=10.0, zeta=1.0, lock="equality", ck=(0.0, 0.0, 0.0, 0.0), term_rot=1.0, term_pos=0.5, horizon=500, rsi=True, torque_scale=1.5, min_scale=5.0, future=(1, 5, 10), seed=None):
        meta = json.load(open(os.path.splitext(xml)[0] + ".json"))
        self.names = meta["dof_names"]
        n = self.n = len(self.names)
        m = mujoco.MjModel.from_xml_path(xml)
        jid = lambda nm: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)
        self.adr = np.array([m.jnt_dofadr[jid(nm)] for nm in self.names])
        self.coup = [(m.jnt_dofadr[jid(c["joint"])], self.names.index(c["driver"]), np.array(c["polycoef"])) for c in meta["couplings"]]
        self.dcoup = [P.polyder(c) for _, _, c in self.coup]
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, nm if i >= 6 else "residual_" + nm) for i, nm in enumerate(self.names)])
        z = np.load(clip, allow_pickle=True)
        self.locked = [int(i) for i in z["locked"]]
        if lock == "equality" and self.locked:                   # same joints and ids; only the equality list gets longer
            spec = mujoco.MjSpec.from_file(xml)
            for i in self.locked:
                e_ = spec.add_equality()
                e_.type, e_.objtype, e_.name1 = mujoco.mjtEq.mjEQ_JOINT, mujoco.mjtObj.mjOBJ_JOINT, self.names[i]
                e_.data[0] = float(z["q_ref"][0, i])
                e_.solref, e_.solimp = [0.005, 1.0], [0.9999, 0.9999, 0.001, 0.5, 2.0]
            m = spec.compile()
        self.m, self.d, self.lock = m, mujoco.MjData(m), lock
        self.dt = float(z["dt"])
        self.T = len(z["q_ref"])
        self.q_ref, self.qd_ref, self.qpos_ref, self.qvel_ref = z["q_ref"], z["qd_ref"], z["qpos_ref"], z["qvel_ref"]
        self.tau_ff, self.fol, self.preload = z["tau_ff"], z["fol"], bool(z["preload"])
        self.FW, self.MF, self.PR = z["foot_force"], z["foot_moment"], z["foot_point"]
        assert str(z["foot_point_kind"]) == "ankle", "export the clip with the wrench attached to the ankle (--cref ankle, the default)"
        self.bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, str(b)) for b in z["contact_bodies"]]
        self.AJ = [jid("ankle_angle_" + str(b)[-1]) for b in z["contact_bodies"]]
        self.wl = 2 * np.pi * float(z["wn_locked"]) if lock == "pd" else 0.0
        self.ctrl_idx = [i for i in range(6, n) if i not in self.locked]          # coordinates the policy drives
        self.ROT = [i for i in range(n) if i not in (3, 4, 5)]
        m.opt.timestep, m.opt.integrator = self.dt, mujoco.mjtIntegrator.mjINT_EULER
        m.opt.disableflags = int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.action_mode, self.ck, self.target_base, self.act_scale = action_mode, tuple(ck), target_base, act_scale
        self.kp, self.kd = (2 * np.pi * wn)**2, 2 * zeta * 2 * np.pi * wn
        self.q_nom = self.q_ref[:, self.ctrl_idx].mean(0)
        self.free_idx = list(range(6)) + (self.locked if lock == "pd" else [])   # coordinates that are not driven by the policy and not constrained
        self.pd_kind, self.rate_w, self.a_prev, self.obs_last_action = pd_kind, rate_w, None, obs_last_action
        # PD in computed-torque form: torque = Lambda(q) (w_j^2 (target - q) + 2 zeta w_j (vel_target - qd)). The joint errors then decay
        # independently of each other, each at its own frequency w_j, which is what keeps the explicit 10 ms step stable.
        self.w_j = np.full(len(self.ctrl_idx), 2 * np.pi * wn)
        Ld = []
        for t in range(0, self.T, 10):
            self.d.qpos[:], self.d.qvel[:] = self.qpos_ref[t], self.qvel_ref[t]
            mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d); mujoco.mj_crb(self.m, self.d)
            Ld.append(np.diag(self._lambda()))
        self.eff = np.median(np.array(Ld), axis=0)                 # inertia each joint sees with the other joints held
        if pd_kind == "lambda_var":
            # softer on the heavy joints: frequency such that the largest paired torque of the joint is pd_angle [rad] of target
            # offset, kept between wn_min and wn. Light joints (ankle) stay at wn, heavy ones (hip, knee, lumbar) go down.
            want = np.sqrt(np.maximum(np.abs(self.tau_ff[:, self.ctrl_idx]).max(0), 1.0) / pd_angle / self.eff)
            self.w_j = np.clip(want, 2 * np.pi * wn_min, 2 * np.pi * wn)
        self.kp_j, self.kd_j = self.w_j**2, 2 * zeta * self.w_j
        if action_mode == "pd":
            self.ref_t = self.reference_targets()                 # PD targets that reproduce the paired torques on the reference
            base = np.stack([self._base(t) for t in range(self.T)])
            self.ref_action_unscaled = self.ref_t - base           # zero for the "paired" base
            if act_scale is None:
                if target_base == "paired":                       # small range around the paired targets: act_frac of the no-prior range
                    self.act_scale = act_frac * np.maximum(1.2 * np.abs(self.ref_t - self.q_nom).max(0), 0.1)
                else:                                             # no prior: the reference solution must fit inside [-1, 1]
                    self.act_scale = np.maximum(1.2 * np.abs(self.ref_action_unscaled).max(0), 0.1)
        self.term_rot, self.term_pos, self.horizon, self.rsi, self.future = term_rot, term_pos, horizon, rsi, tuple(future)
        self.scale = np.maximum(torque_scale * np.abs(self.tau_ff[:, self.ctrl_idx]).max(0), min_scale)   # N m per unit action
        self.action_space = gym.spaces.Box(-1.0, 1.0, (len(self.ctrl_idx),), np.float32)
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (len(self._obs()),), np.float32)

    # ---- pieces of one step ------------------------------------------------------------------
    def _G_cols(self, cols):
        """columns of the map from the 37 coordinates to all dofs (knee followers follow the knee angle)"""
        G = np.zeros((self.m.nv, len(cols)))
        qk = self.d.qpos[self.adr]
        for j, i in enumerate(cols):
            G[self.adr[i], j] = 1.0
            for (a, k, _), dc in zip(self.coup, self.dcoup):
                if k == i:
                    G[a, j] = P.polyval(qk[k], dc)
        return G

    def _locked_pd(self, t):
        """computed-torque PD that holds the locked coordinates, returned as torques on all 37 coordinates"""
        if not self.locked or self.wl <= 0:
            return np.zeros(self.n)
        L = self.locked
        q, v = self.d.qpos[self.adr], self.d.qvel[self.adr]
        acc = self.wl**2 * (self.q_ref[t, L] - q[L]) + 2 * self.wl * (self.qd_ref[t, L] - v[L])
        Gl = self._G_cols(L)
        Ma = np.zeros(self.m.nv)
        mujoco.mj_mulM(self.m, self.d, Ma, np.ascontiguousarray(Gl @ acc))
        Gall = self._G_cols(range(self.n))
        return Gall.T @ Ma

    def _lambda(self):
        C, Fr = self.ctrl_idx, self.free_idx
        G = self._G_cols(range(self.n))
        MG = np.zeros_like(G)
        col = np.zeros(self.m.nv)
        for i in range(self.n):                                  # mass matrix times each column (works across MuJoCo versions)
            mujoco.mj_mulM(self.m, self.d, col, np.ascontiguousarray(G[:, i]))
            MG[:, i] = col
        Mr = G.T @ MG
        return Mr[np.ix_(C, C)] - Mr[np.ix_(C, Fr)] @ np.linalg.solve(Mr[np.ix_(Fr, Fr)], Mr[np.ix_(Fr, C)])

    def reference_targets(self):
        """PD targets that reproduce the paired torques on the reference, one row per frame (used to size the action range)"""
        C = self.ctrl_idx
        out = np.zeros((self.T, len(C)))
        for t in range(self.T):
            self.d.qpos[:], self.d.qvel[:] = self.qpos_ref[t], self.qvel_ref[t]
            mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d); mujoco.mj_crb(self.m, self.d)
            vt = self.qd_ref[min(t + 1, self.T - 1), C] if self.target_base == "ref" else 0.0
            acc = np.linalg.solve(self._lambda(), self.tau_ff[t, C])
            out[t] = self.q_ref[t, C] + (acc - self.kd_j * (vt - self.qd_ref[t, C])) / self.kp_j
        return out

    def _base(self, t):
        if self.target_base == "paired":
            return self.ref_t[min(t, self.T - 1)]
        return self.q_ref[min(t + 1, self.T - 1), self.ctrl_idx] if self.target_base == "ref" else self.q_nom

    def _pd_torque(self, a, t):
        """PD target -> joint torques. Lambda is the inertia the controlled joints see with the pelvis (and PD-locked joints) free,
        so the commanded joint accelerations come out decoupled and nothing is applied to the pelvis."""
        C = self.ctrl_idx
        q, v = self.d.qpos[self.adr], self.d.qvel[self.adr]
        vt = self.qd_ref[min(t + 1, self.T - 1), C] if self.target_base == "ref" else 0.0
        target = self._base(t) + a * self.act_scale
        Lam = self._lambda()
        return Lam @ (self.kp_j * (target - q[C]) + self.kd_j * (vt - v[C]))

    def _contact(self, t):
        m, d = self.m, self.d
        out = np.zeros(m.nv)
        KS, CS, KR, CR = self.ck
        for c, b in enumerate(self.bodies):
            f, mom = self.FW[c, t].copy(), self.MF[c, t].copy()
            if not (np.any(f) or np.any(mom)):
                continue                                        # the data has no contact on this foot at this frame
            pa = d.xanchor[self.AJ[c]].copy()
            load = max(f[UP], 0.0)
            if load > 0 and (KS or CS or KR or CR):
                v6 = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
                Rm = d.xmat[b].reshape(3, 3)
                va = v6[3:] + np.cross(v6[:3], pa - d.xpos[b])
                f = f - KS * load * (pa - self.PR[c, t]) - CS * load * (va - self._ref_va[c])
                mom = mom + Rm @ (KR * load * np.cross(self._ref_up[c], Rm[UP])) - CR * load * (v6[:3] - self._ref_w[c])
                f[UP] = max(f[UP], 0.0)                         # the ground cannot pull
            mujoco.mj_applyFT(m, d, f, mom, pa, b, out)
        return out

    def _ref_foot(self, t):
        """reference foot quantities of frame t, only needed when the spring is on"""
        if not any(self.ck):
            return
        d2 = mujoco.MjData(self.m)
        d2.qpos[:], d2.qvel[:] = self.qpos_ref[t], self.qvel_ref[t]
        mujoco.mj_kinematics(self.m, d2); mujoco.mj_comPos(self.m, d2); mujoco.mj_comVel(self.m, d2)
        self._ref_va, self._ref_up, self._ref_w = [], [], []
        for c, b in enumerate(self.bodies):
            v6 = np.zeros(6)
            mujoco.mj_objectVelocity(self.m, d2, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
            self._ref_va.append(v6[3:] + np.cross(v6[:3], d2.xanchor[self.AJ[c]] - d2.xpos[b]))
            self._ref_up.append(d2.xmat[b].reshape(3, 3)[UP].copy())
            self._ref_w.append(v6[:3].copy())

    def _obs(self):
        d, t = self.d, min(self.t, self.T - 1)
        q, v = d.qpos[self.adr], d.qvel[self.adr]
        parts = [q[6:], q[0:3], [q[3 + UP]], 0.1 * v[6:], v[0:6]]
        for k in self.future:                                   # reference of the coming frames, relative to the current state
            tk = min(t + k, self.T - 1)
            parts += [self.q_ref[tk] - q, 0.1 * self.qd_ref[tk][6:]]
        if self.obs_last_action:                                 # the previous action, as in the mjlab tracking task (needed for the action-rate term)
            parts.append(self.a_prev if self.a_prev is not None else np.zeros(len(self.ctrl_idx)))
        return np.concatenate(parts).astype(np.float32)

    # ---- gym API -----------------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = int(self.rng.integers(0, self.T - 20)) if self.rsi else 0
        if options and "t0" in options:
            self.t = int(options["t0"])
        self.steps = 0
        self.a_prev = None
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:], self.d.qvel[:] = self.qpos_ref[self.t], self.qvel_ref[self.t]
        mujoco.mj_forward(self.m, self.d)
        return self._obs(), {}

    def apply_forces(self, action, t):
        """Everything the environment applies at frame t for the current state in self.d: actuator torques in d.ctrl, foot wrench and
        knee preload in d.qfrc_applied. Returns the clipped action and the policy torques. (Also used to drive another physics
        backend with identical forces.)"""
        m, d = self.m, self.d
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        tau = np.zeros(self.n)
        tau[:6] = self.tau_ff[t, :6]                             # pelvis residual of the data
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_comVel(m, d)
        mujoco.mj_crb(m, d)                                      # mass matrix for the PD
        if self.action_mode == "pd":
            tau[self.ctrl_idx] = self._pd_torque(a, t)
        else:
            tau[self.ctrl_idx] = a * self.scale + (self.tau_ff[t, self.ctrl_idx] if self.action_mode == "residual" else 0.0)
        tau_pol = tau[self.ctrl_idx].copy()
        if self.lock == "pd":                                     # without constraints the locked joints need the holding torque of the data plus the PD
            tau[self.locked] = self.tau_ff[t, self.locked]
            tau = tau + self._locked_pd(t)
        d.ctrl[self.act] = tau
        self._ref_foot(t)
        d.qfrc_applied[:] = self._contact(t)
        if self.preload:
            for (a_f, k_drv, _), dc, f_f in zip(self.coup, self.dcoup, self.fol[t]):
                d.qfrc_applied[a_f] += f_f
                d.qfrc_applied[self.adr[k_drv]] -= P.polyval(d.qpos[self.adr[k_drv]], dc) * f_f
        return a, tau_pol

    def step(self, action):
        m, d, t = self.m, self.d, self.t
        a, tau_pol = self.apply_forces(action, t)
        mujoco.mj_step(m, d)
        self.t += 1
        self.steps += 1
        t1 = self.t
        q, v = d.qpos[self.adr], d.qvel[self.adr]
        e_rot = q[self.ROT] - self.q_ref[t1][self.ROT]
        e_pos = q[3:6] - self.q_ref[t1][3:6]
        e_vel = v[6:] - self.qd_ref[t1][6:]
        bad = (not np.all(np.isfinite(d.qpos))) or np.abs(e_rot).max() > self.term_rot or np.abs(e_pos).max() > self.term_pos
        r_pose = np.exp(-2.0 * float(e_rot @ e_rot))
        r_root = np.exp(-40.0 * float(e_pos @ e_pos))
        r_vel = np.exp(-0.005 * float(e_vel @ e_vel))
        reward = 0.0 if bad else 0.6 * r_pose + 0.3 * r_root + 0.1 * r_vel
        a_raw = np.asarray(action, dtype=np.float64)
        if self.rate_w and self.a_prev is not None and not bad:   # action_rate_l2 as in the mjlab tracking task: sum over joints of the squared change
            reward -= self.rate_w * float(np.sum((a_raw - self.a_prev)**2))
        self.a_prev = a_raw.copy()
        end = t1 >= self.T - 1
        trunc = (not bad) and (end or self.steps >= self.horizon)
        info = {"t": t1, "err_rot_deg": float(np.degrees(np.abs(e_rot).max())) if not bad else np.nan, "tau_policy": tau_pol, "tau_data": self.tau_ff[t, self.ctrl_idx], "com": d.subtree_com[0].copy(), "action": a.copy()}
        if bad:                                                   # which coordinate left the allowed range first (for diagnostics only)
            er = np.nan_to_num(np.abs(e_rot), nan=np.inf) / self.term_rot
            ep = np.nan_to_num(np.abs(e_pos), nan=np.inf) / self.term_pos
            info["fail"] = self.names[self.ROT[int(er.argmax())]] if er.max() >= ep.max() else self.names[3 + int(ep.argmax())]
        obs = self._obs() if not bad else np.zeros(self.observation_space.shape, np.float32)
        return obs, float(reward), bool(bad), bool(trunc), info


if __name__ == "__main__":   # sanity check
    import sys

    xml, clip = sys.argv[1], sys.argv[2]
    cases = [(dict(action_mode="residual"), "zero", "paired torques + zero residual"),
             (dict(target_base="nominal"), "ref", "PD, no prior: targets of the reference solution"),
             (dict(target_base="nominal"), "zero", "PD, no prior: zero action"),
             (dict(target_base="paired"), "zero", "PD, paired base: zero action")]
    for kw, act, label in cases:
        env = FBTrackEnv(xml, clip, rsi=False, horizon=10**9, **kw)
        env.reset()
        n_, first, worst = 0, None, 0.0
        while True:
            a = np.zeros(env.action_space.shape) if act == "zero" else env.ref_action_unscaled[env.t] / env.act_scale
            _, r, term, trunc, info = env.step(a)
            n_ += 1
            first = first if first is not None else info["err_rot_deg"]
            worst = max(worst, 0.0 if np.isnan(info["err_rot_deg"]) else info["err_rot_deg"])
            if term or trunc:
                break
        print(f"{label:56s}: one step {first:8.4f} deg, largest {worst:6.2f} deg, survived {n_ * env.dt:.2f} s of {(env.T - 1) * env.dt:.2f} s")
    env = FBTrackEnv(xml, clip)
    print(f"observations {env.observation_space.shape[0]}, actions {env.action_space.shape[0]} ({', '.join(env.names[i] for i in env.ctrl_idx)})")
    for kw_ in (dict(target_base="nominal"), dict(target_base="paired")):
        env = FBTrackEnv(xml, clip, **kw_)
        print(f"{kw_}: joint, action range [rad], torque per 0.1 of action [N m] (largest paired torque of the joint [N m])")
        for j_, (i, w_, ef, sc) in enumerate(zip(env.ctrl_idx, env.w_j, env.eff, env.act_scale)):
            if env.names[i].split("_")[0] in ("hip", "knee", "ankle", "lumbar") and not env.names[i].endswith("_l"):
                print(f"  {env.names[i]:18s} {sc:6.3f} {0.1 * sc * w_**2 * ef:8.1f}   ({np.abs(env.tau_ff[:, i]).max():.0f})")
