"""FBTrackEnv with a ground reaction that responds to the foot (first version: vertical feedback and slip damping).

The measured wrench of the current frame is still looked up by time and attached to the ankle joint centre. What changes is
how it reacts when the foot is not where the data has it. Per loaded foot, with the sole point = the foot material point
that sits at the measured centre of pressure of this frame:

    alpha = clip(1 - kz * dz - cz * dvz, 0, alpha_max)        dz, dvz: height and vertical velocity of the sole point
    wrench = alpha * measured wrench                            minus those of the reference
    + horizontal force -ch * (alpha * Fz) * (slip velocity of the sole point minus that of the reference), applied at the sole point

On the reference dz = dvz = 0 and the slip term is zero, so the wrench is exactly the measured one. A foot that is lower
than in the data gets more support, a higher one less, down to zero (the ground never pulls). The whole wrench is scaled,
so the force keeps its line of action and the horizontal force vanishes together with the vertical one. Feet that carry no
load in the data get no force. kz [1/m], cz [s/m], ch [s/m] are relative to the measured vertical force.
"""
import mujoco
import numpy as np

from .env import UP, FBTrackEnv

HOR = [i for i in range(3) if i != UP]


class FBGroundEnv(FBTrackEnv):
    def __init__(self, xml, clip, ground=(15.0, 0.1, 0.1), gpoint="cop", alpha_max=3.0, **kw):
        super().__init__(xml, clip, **kw)
        self.ground, self.gpoint, self.alpha_max = tuple(ground), gpoint, alpha_max
        cop = np.load(clip, allow_pickle=True)["cop_ref"]            # (T, foot, 3), belt frame
        m, d2 = self.m, mujoco.MjData(self.m)
        self.g_loc, self.g_z, self.g_v = np.zeros((self.T, 2, 3)), np.zeros((self.T, 2)), np.zeros((self.T, 2, 3))
        for t in range(self.T):
            d2.qpos[:], d2.qvel[:] = self.qpos_ref[t], self.qvel_ref[t]
            mujoco.mj_kinematics(m, d2); mujoco.mj_comPos(m, d2); mujoco.mj_comVel(m, d2)
            for c, b in enumerate(self.bodies):
                if self.FW[c, t][UP] <= 0:
                    continue
                x, Rm = d2.xpos[b], d2.xmat[b].reshape(3, 3)
                p = cop[t, c] if gpoint == "cop" else d2.xanchor[self.AJ[c]]
                v6 = np.zeros(6)
                mujoco.mj_objectVelocity(m, d2, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
                self.g_loc[t, c] = Rm.T @ (p - x)                    # sole point in the foot frame
                self.g_z[t, c] = p[UP]
                self.g_v[t, c] = v6[3:] + np.cross(v6[:3], p - x)
        self.alpha = np.ones(2)                                      # last scaling per foot, for diagnostics

    def _ref_foot(self, t):
        return

    def _contact(self, t):
        m, d = self.m, self.d
        out = np.zeros(m.nv)
        kz, cz, ch = self.ground
        self.alpha[:] = 1.0
        for c, b in enumerate(self.bodies):
            f, mom = self.FW[c, t].copy(), self.MF[c, t].copy()
            if not (np.any(f) or np.any(mom)):
                continue
            pa = d.xanchor[self.AJ[c]].copy()
            load = f[UP]
            if load > 0 and (kz or cz or ch):
                x, Rm = d.xpos[b], d.xmat[b].reshape(3, 3)
                p = x + Rm @ self.g_loc[t, c]
                v6 = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v6, 0)
                dv = v6[3:] + np.cross(v6[:3], p - x) - self.g_v[t, c]
                a = float(np.clip(1.0 - kz * (p[UP] - self.g_z[t, c]) - cz * dv[UP], 0.0, self.alpha_max))
                self.alpha[c] = a
                f, mom = a * f, a * mom
                if ch and a > 0:
                    fs = np.zeros(3)
                    fs[HOR] = -ch * a * load * dv[HOR]
                    mujoco.mj_applyFT(m, d, fs, np.zeros(3), p, b, out)
            mujoco.mj_applyFT(m, d, f, mom, pa, b, out)
        return out
