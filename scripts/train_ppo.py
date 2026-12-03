"""PPO on the single-clip tracking environment (CPU MuJoCo, one process per environment, stable-baselines3).

train: python scripts/train_ppo.py <model.xml> <clip.npz> --name pd_s0 [--n_envs 32] [--steps 3e7] [--seed 0]
                                   [--action_mode pd|torque|residual] [--target_base nominal|ref] [--ck KS CS KR CR] [--lock equality|pd]
eval:  python scripts/train_ppo.py <model.xml> <clip.npz> --name pd_s0 --eval
Outputs go to out/rl/<name>/ : progress.csv, model.zip, vecnormalize.pkl, checkpoints, eval.npz
"""
import argparse
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread per process: the matrices are tiny, and the
    os.environ.setdefault(_v, "1")                                         # environment processes must not oversubscribe the machine

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import CSVOutputFormat, configure, filter_excluded_keys
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize

from rajagopal_forcebody.contact_env import FBContactEnv
from rajagopal_forcebody.env import FBTrackEnv

ap = argparse.ArgumentParser()
ap.add_argument("xml")
ap.add_argument("clip")
ap.add_argument("--name", required=True)
ap.add_argument("--out", default="out/rl")
ap.add_argument("--n_envs", type=int, default=32)
ap.add_argument("--steps", type=float, default=3e7)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--action_mode", default="pd", choices=["pd", "torque", "residual"])
ap.add_argument("--target_base", default="nominal", choices=["nominal", "ref", "paired"], help="paired = PD targets of the inverse-dynamics solution as the base (prior)")
ap.add_argument("--act_frac", type=float, default=0.05, help="paired base: action range as a fraction of the no-prior range")
ap.add_argument("--lock", default="equality", choices=["equality", "pd"])
ap.add_argument("--ck", type=float, nargs=4, default=[0.0, 0.0, 0.0, 0.0])
ap.add_argument("--wn", type=float, default=10.0, help="PD frequency [Hz] of the PD-target action")
ap.add_argument("--pd_kind", default="lambda", choices=["lambda", "lambda_var"], help="lambda: every joint at --wn (first run); lambda_var: heavy joints at a lower frequency, between --wn_min and --wn")
ap.add_argument("--wn_min", type=float, default=3.0)
ap.add_argument("--pd_angle", type=float, default=0.3, help="lambda_var: target offset [rad] that should produce the largest paired torque of a joint")
ap.add_argument("--rate_w", type=float, default=0.0, help="weight of action_rate_l2 = sum over joints of the squared action change (0 = off; 0.02 is the mjlab tracking weight on this reward scale)")
ap.add_argument("--no_last_action", action="store_true", help="leave the previous action out of the observation (as in the first run)")
ap.add_argument("--ground", default="none", choices=["none", "contact"], help="none: foot wrench by time only (the runs so far). contact: FBContactEnv, the same wrench plus a solver-based vertical support under each loaded ankle (exact on the reference)")
ap.add_argument("--tc", type=float, default=0.02, help="--ground contact: time constant of the contact [s]")
ap.add_argument("--rho", type=float, default=0.9, help="--ground contact: share of the measured vertical force the contact carries on the reference")
ap.add_argument("--solimp", type=float, nargs=5, default=[0.001, 0.95, 0.005, 0.5, 2.0], help="--ground contact: impedance of the contact; the default ramps up from zero over 5 mm so the support engages smoothly")
ap.add_argument("--term_rot", type=float, default=1.0)
ap.add_argument("--term_pos", type=float, default=0.5)
ap.add_argument("--horizon", type=int, default=500)
ap.add_argument("--log_std", type=float, default=-2.0, help="initial log standard deviation of the action noise")
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--resume", action="store_true", help="continue the run --name for another --steps environment steps: environment settings, policy, optimizer state and observation normalization are taken from the run folder; only --steps, --n_envs and --lr are read from the command line")
ap.add_argument("--eval", action="store_true")
ap.add_argument("--where", action="store_true", help="with --eval: start every 10 frames and report where in the gait the episodes end and which coordinate fails")
ap.add_argument("--bench", action="store_true", help="time the environments and the policy for a few hundred steps and exit")
ap.add_argument("--torch_threads", type=int, default=1, help="threads of the policy network while collecting (small batches: 1 is fastest)")
ap.add_argument("--update_threads", type=int, default=8, help="threads during the PPO update (large batches)")
args = ap.parse_args()

run = os.path.join(args.out, args.name)
os.makedirs(run, exist_ok=True)
env_kw = dict(xml=args.xml, clip=args.clip, action_mode=args.action_mode, target_base=args.target_base, lock=args.lock, ck=tuple(args.ck), wn=args.wn, pd_kind=args.pd_kind, pd_angle=args.pd_angle, wn_min=args.wn_min, act_frac=args.act_frac, rate_w=args.rate_w, obs_last_action=not args.no_last_action,
              term_rot=args.term_rot, term_pos=args.term_pos, horizon=args.horizon)


ground = dict(kind=args.ground, tc=args.tc, rho=args.rho, solimp=tuple(args.solimp))


def make(rank, **over):
    def f():
        if ground["kind"] == "contact":
            return FBContactEnv(seed=args.seed * 1000 + rank, tc=ground["tc"], rho=ground["rho"], solimp=ground["solimp"], **{**env_kw, **over})
        return FBTrackEnv(seed=args.seed * 1000 + rank, **{**env_kw, **over})
    return f


class EpInfo(BaseCallback):
    """save the latest model every `every` rollouts"""

    def __init__(self, every=20):
        super().__init__()
        self.every, self.k = every, 0

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        torch.set_num_threads(args.torch_threads)

    def _on_rollout_end(self):
        torch.set_num_threads(args.update_threads)       # the update that follows works on large batches
        self.k += 1
        if self.k % self.every == 0:
            self.model.save(os.path.join(run, "model"))
            self.model.get_vec_normalize_env().save(os.path.join(run, "vecnormalize.pkl"))


class SortedCSV(CSVOutputFormat):
    """progress.csv with a fixed column order. The stock writer adds new columns in the iteration order of a Python set, which
    changes from one process to the next, so every run had its columns in a different order."""

    def write(self, key_values, key_excluded, step=0):
        key_values = filter_excluded_keys(key_values, key_excluded, "csv")
        extra = sorted(key_values.keys() - set(self.keys))
        if extra:
            self.keys.extend(extra)
            self.file.seek(0)
            lines = self.file.readlines()
            self.file.seek(0)
            self.file.write(",".join(self.keys) + "\n")
            for line in lines[1:]:
                self.file.write(line[:-1] + self.separator * len(extra) + "\n")
        self.file.write(",".join("" if key_values.get(k) is None else str(key_values[k]) for k in self.keys) + "\n")
        self.file.flush()


def make_logger():
    lg = configure(run, ["stdout", "csv"])
    for fmt in lg.output_formats:
        if isinstance(fmt, CSVOutputFormat):
            fmt.__class__ = SortedCSV
    return lg


def restore_env():
    """environment settings of an existing run (options added later fall back to what the run was made with)"""
    saved = json.load(open(os.path.join(run, "args.json")))
    for k in ("action_mode", "target_base", "lock", "ck", "wn", "pd_kind", "pd_angle", "wn_min", "act_frac", "rate_w"):
        env_kw[k] = tuple(saved[k]) if k == "ck" else saved.get(k, {"pd_kind": "lambda", "pd_angle": 0.3, "wn_min": 3.0, "act_frac": 0.05, "rate_w": 0.0}.get(k))
    ground.update(kind=saved.get("ground", "none"), tc=saved.get("tc", 0.02), rho=saved.get("rho", 0.9), solimp=tuple(saved.get("solimp", [0.9, 0.95, 0.001, 0.5, 2.0])))   # contact runs made before --solimp existed used the stock impedance       # runs made before this option had no ground model
    env_kw["obs_last_action"] = not saved.get("no_last_action", True)      # runs made before this option had no previous action in the observation
    return saved


if __name__ == "__main__":
    torch.set_num_threads(args.torch_threads)
    if args.bench:
        import time

        venv = SubprocVecEnv([make(i) for i in range(args.n_envs)]) if args.n_envs > 1 else DummyVecEnv([make(0)])
        obs = venv.reset()
        act = np.zeros((args.n_envs,) + venv.action_space.shape, np.float32)
        t0 = time.time()
        for _ in range(300):
            venv.step(act)
        t_env = (time.time() - t0) / 300
        model = PPO("MlpPolicy", venv, device="cpu", policy_kwargs=dict(net_arch=dict(pi=[512, 256, 128], vf=[512, 256, 128]), activation_fn=torch.nn.ELU))
        ot = torch.as_tensor(obs, dtype=torch.float32)
        t0 = time.time()
        with torch.no_grad():
            for _ in range(300):
                model.policy(ot)
        t_pol = (time.time() - t0) / 300
        print(f"{args.n_envs} envs: environments {t_env*1e3:.2f} ms per vector step, policy {t_pol*1e3:.2f} ms per vector step -> about {args.n_envs / (t_env + t_pol):.0f} steps/s while collecting")
        venv.close()
        raise SystemExit
    if args.resume:
        import shutil

        saved = restore_env()
        for k in ("term_rot", "term_pos", "horizon"):
            env_kw[k] = saved.get(k, env_kw[k])
        venv = SubprocVecEnv([make(i) for i in range(args.n_envs)]) if args.n_envs > 1 else DummyVecEnv([make(0)])
        venv = VecNormalize.load(os.path.join(run, "vecnormalize.pkl"), VecMonitor(venv))
        venv.training, venv.norm_reward = True, False
        model = PPO.load(os.path.join(run, "model"), env=venv, device="cpu", custom_objects=dict(learning_rate=args.lr))
        part = 1
        while os.path.exists(os.path.join(run, f"progress_part{part}.csv")):
            part += 1
        if os.path.exists(os.path.join(run, "progress.csv")):       # the logger starts a new progress.csv: keep the earlier one
            shutil.move(os.path.join(run, "progress.csv"), os.path.join(run, f"progress_part{part}.csv"))
        shutil.copy(os.path.join(run, "model.zip"), os.path.join(run, f"model_part{part}.zip"))
        shutil.copy(os.path.join(run, "vecnormalize.pkl"), os.path.join(run, f"vecnormalize_part{part}.pkl"))
        model.set_logger(make_logger())
        print(f"resuming {run} at {model.num_timesteps} steps for another {int(args.steps)} ({args.n_envs} envs); earlier log and model kept as progress_part{part}.csv, model_part{part}.zip, vecnormalize_part{part}.pkl")
        model.learn(total_timesteps=int(args.steps), callback=EpInfo(), reset_num_timesteps=False)
        model.save(os.path.join(run, "model"))
        venv.save(os.path.join(run, "vecnormalize.pkl"))
        venv.close()
    elif not args.eval:
        json.dump(vars(args), open(os.path.join(run, "args.json"), "w"), indent=1)
        venv = SubprocVecEnv([make(i) for i in range(args.n_envs)]) if args.n_envs > 1 else DummyVecEnv([make(0)])
        venv = VecNormalize(VecMonitor(venv), norm_obs=True, norm_reward=False, clip_obs=10.0)
        n_steps = 512
        model = PPO("MlpPolicy", venv, n_steps=n_steps, batch_size=max(256, args.n_envs * n_steps // 4), n_epochs=5, gamma=0.99, gae_lambda=0.95, learning_rate=args.lr,
                    clip_range=0.2, ent_coef=0.0, max_grad_norm=1.0, seed=args.seed, device="cpu", verbose=1,
                    policy_kwargs=dict(net_arch=dict(pi=[512, 256, 128], vf=[512, 256, 128]), activation_fn=torch.nn.ELU, log_std_init=args.log_std))
        model.set_logger(make_logger())
        print(f"run {run}: {args.n_envs} envs, {venv.observation_space.shape[0]} observations, {venv.action_space.shape[0]} actions, action mode {args.action_mode}"
              + (f" (base {args.target_base}, {args.wn:g} Hz)" if args.action_mode == "pd" else "") + f", lock {args.lock}, spring {args.ck}")
        print("  watch rollout/ep_len_mean (steps of 10 ms survived, at most the horizon) and rollout/ep_rew_mean")
        model.learn(total_timesteps=int(args.steps), callback=EpInfo())
        model.save(os.path.join(run, "model"))
        venv.save(os.path.join(run, "vecnormalize.pkl"))
        venv.close()
    else:
        restore_env()
        venv = VecNormalize.load(os.path.join(run, "vecnormalize.pkl"), DummyVecEnv([make(0, rsi=False, horizon=10**9)]))
        venv.training = False
        model = PPO.load(os.path.join(run, "model"), device="cpu")
        env = venv.envs[0]
        print(f"deterministic policy from {run}, started on the reference at several frames (termination: {env.term_rot} rad / {env.term_pos} m)")
        if args.where:
            from collections import Counter

            bw = env.m.body_mass.sum() * 9.81
            load = env.FW[:, :, 1] > 0.05 * bw                       # [foot, frame] loaded in the data
            feet = [str(b)[-1].upper() for b in np.load(args.clip, allow_pickle=True)["contact_bodies"]]

            def phase(t):
                t = min(t, env.T - 1)
                lab = "+".join(f for f, on in zip(feet, load[:, t]) if on) or "flight"
                lab = {"R+L": "double support", "L+R": "double support"}.get(lab, lab + " single support" if lab != "flight" else lab)
                ev = []
                for c, f in enumerate(feet):
                    w = load[c, max(t - 5, 0): t + 1]
                    if len(w) > 1 and np.any(np.diff(w.astype(int)) == 1):
                        ev.append(f"{f} touchdown")
                    if len(w) > 1 and np.any(np.diff(w.astype(int)) == -1):
                        ev.append(f"{f} liftoff")
                return lab, (", ".join(ev) if ev else "no contact change in the last 5 frames")

            surv, ph, evs, fails, rows = [], Counter(), Counter(), Counter(), []
            for t0 in range(0, env.T - 30, 10):
                obs, _ = env.reset(options={"t0": t0})
                n_ = 0
                while True:
                    a, _ = model.predict(venv.normalize_obs(obs[None]), deterministic=True)
                    obs, r, term, trunc, info = env.step(a[0])
                    n_ += 1
                    if term or trunc:
                        break
                surv.append(n_)
                if term:
                    lab, ev = phase(info["t"])
                    ph[lab] += 1; evs[ev] += 1; fails[info.get("fail", "?")] += 1
                    rows.append((t0, n_, info["t"], lab, ev, info.get("fail", "?")))
            surv = np.array(surv)
            print(f"deterministic policy from {run}: {len(surv)} starts (every 10 frames), {len(rows)} ended by termination, the rest reached the end of the clip")
            print(f"  steps survived: mean {surv.mean():.0f}, median {np.median(surv):.0f}, min {surv.min()}, max {surv.max()}")
            for title, cnt in (("contact state of the data at the frame where the episode ended", ph), ("contact change shortly before the end", evs), ("coordinate that left the allowed range", fails)):
                print(f"  {title}:")
                for k, v in cnt.most_common(8):
                    print(f"      {v:3d}  {k}")
            print("  start frame -> steps survived, end frame, contact state, recent contact change, failing coordinate")
            for r_ in rows:
                print(f"    {r_[0]:4d} -> {r_[1]:4d}  {r_[2]:4d}  {r_[3]:18s} {r_[4]:42s} {r_[5]}")
            raise SystemExit
        for t0 in (0, 100, 200, 300, 400):
            if t0 >= env.T - 20:
                continue
            obs, _ = env.reset(options={"t0": t0})
            errs, taus, datas, qs, coms, acts = [], [], [], [], [], []
            while True:
                a, _ = model.predict(venv.normalize_obs(obs[None]), deterministic=True)
                obs, r, term, trunc, info = env.step(a[0])
                qs.append(env.d.qpos[env.adr].copy())
                if not term:
                    errs.append(info["err_rot_deg"]); taus.append(info["tau_policy"]); datas.append(info["tau_data"])
                    coms.append(info["com"]); acts.append(info["action"])
                if term or trunc:
                    break
            errs, taus, datas = np.array(errs), np.array(taus), np.array(datas)
            leg = [j for j, i in enumerate(env.ctrl_idx) if env.names[i].split("_")[0] in ("hip", "knee", "ankle")]
            msg = f"  start frame {t0:3d}: survived {len(qs) * env.dt:5.2f} s of {(env.T - 1 - t0) * env.dt:.2f} s"
            if len(errs):
                msg += f", largest joint error mean {errs.mean():.2f} deg / max {errs.max():.2f} deg, leg torque minus paired torque rms {np.sqrt(((taus - datas)[:, leg]**2).mean()):.1f} N m (paired rms {np.sqrt((datas[:, leg]**2).mean()):.1f})"
            print(msg)
            if t0 == 0 and len(errs) > 20:
                import mujoco

                n_ = len(errs)
                qa, coms, acts = np.array(qs)[:n_], np.array(coms), np.array(acts)
                d2 = mujoco.MjData(env.m)
                com_ref = np.zeros((n_, 3))
                for k in range(n_):                                   # centre of mass of the reference at the same frames
                    d2.qpos[:] = env.qpos_ref[k]            # info['com'] is the centre of mass before the step, i.e. of frame k
                    mujoco.mj_kinematics(env.m, d2); mujoco.mj_comPos(env.m, d2)
                    com_ref[k] = d2.subtree_com[0]
                qr = env.q_ref[1: n_ + 1]
                print("    drift over time [cm] (x forward, y up, z lateral): pelvis position minus reference | whole-body centre of mass minus reference")
                for k in range(0, n_, 100):
                    pe, ce = 100 * (qa[k, 3:6] - qr[k, 3:6]), 100 * (coms[k] - com_ref[k])
                    print(f"      t = {(k + 1) * env.dt:4.1f} s   pelvis {pe[0]:+7.2f} {pe[1]:+7.2f} {pe[2]:+7.2f}   |   centre of mass {ce[0]:+7.2f} {ce[1]:+7.2f} {ce[2]:+7.2f}")
                print("    per joint: tracking error rms [deg] | torque rms, policy vs paired [N m] | frame-to-frame torque change rms, policy vs paired [N m] | action: mean |a|, frame-to-frame change rms")
                C = env.ctrl_idx
                for j, i in enumerate(C):
                    print(f"      {env.names[i]:18s} {np.degrees(np.sqrt(((qa[:, i] - qr[:, i])**2).mean())):6.2f} | {np.sqrt((taus[:, j]**2).mean()):8.1f} {np.sqrt((datas[:, j]**2).mean()):7.1f} | "
                          f"{np.sqrt((np.diff(taus[:, j])**2).mean()):8.1f} {np.sqrt((np.diff(datas[:, j])**2).mean()):7.1f} | {np.abs(acts[:, j]).mean():5.2f} {np.sqrt((np.diff(acts[:, j])**2).mean()):5.2f}")
                rot = [0, 1, 2]
                print(f"      pelvis orientation error rms [deg]: tilt {np.degrees(np.sqrt(((qa[:, 0] - qr[:, 0])**2).mean())):.2f}, list {np.degrees(np.sqrt(((qa[:, 1] - qr[:, 1])**2).mean())):.2f}, rotation {np.degrees(np.sqrt(((qa[:, 2] - qr[:, 2])**2).mean())):.2f}")
            if t0 == 0:
                np.savez(os.path.join(run, "eval.npz"), q=np.array(qs), q_ref=env.q_ref, tau_policy=taus, tau_paired=datas, dof_names=np.array(env.names), ctrl_idx=np.array(env.ctrl_idx), dt=env.dt)
                zc = np.load(args.clip, allow_pickle=True)
                if "cop_ref" in zc.files:                            # file for scripts/render_clip.py (reference grey, policy blue)
                    q_pol = np.zeros_like(env.q_ref)
                    q_pol[0] = env.q_ref[0]
                    q_pol[1: len(qs) + 1] = np.array(qs)[: env.T - 1]
                    np.savez(os.path.join(run, "render.npz"), frame0=zc["frame0"], frame1=zc["frame1"], q_ref=env.q_ref, cop_ref=zc["cop_ref"], q_wn0=q_pol)
                    print(f"  wrote {os.path.join(run, 'render.npz')} for render_clip.py (use --wn 0)")
                else:
                    print("  (no video file: export the clip again with the current contact_check.py to get cop_ref into it)")
