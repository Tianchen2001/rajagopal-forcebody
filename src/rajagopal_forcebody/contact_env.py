"""FBTrackEnv with a solver-based point contact per foot (no foot or ground geometry is designed; time-indexed).

Per foot there is one contact point and one horizontal plane, both given by the data frame by frame:
  - the point is the foot material point at the measured centre of pressure of the frame (a small sphere moved there),
  - the plane height is set so that, on the reference, the MuJoCo contact carries the fraction `rho` of the measured vertical
    force (never more, so the remainder never pulls down). Frames without load in the data have no contact.
The contact itself (normal force, friction) is computed by the MuJoCo constraint solver, i.e. implicitly, so it can be stiff
at the 10 ms step. What the contact does not carry on the reference is added by time, attached to the ankle as before:

    applied by time:  measured wrench(t) - contact wrench on the reference(t)
    plus:             contact wrench of the solver for the current state and the current torques

On the reference with the paired torques the two contact terms cancel and the motion is the same as without contact.
Away from it the difference is the reaction of a ground: it resists the foot going down or sliding, and it lets go when the
foot lifts. The model file is not changed: sphere and plane geoms are added in memory when the model is loaded.
"""
import mujoco
import numpy as np
from numpy.polynomial import polynomial as P

from .env import UP, FBTrackEnv

OFF = -100.0   # plane height used to switch a contact off


class FBContactEnv(FBTrackEnv):
    def __init__(self, xml, clip, tc=0.02, rho=0.9, mu=0.0, radius=0.01, point="ankle", solimp=(0.001, 0.95, 0.005, 0.5, 2.0), **kw):
        super().__init__(xml, clip, **kw)
        z = np.load(clip, allow_pickle=True)
        cop = z["cop_ref"]
        # ---- same model, rebuilt in memory with the locks of the base class plus one sphere per foot and one plane per foot
        spec = mujoco.MjSpec.from_file(xml)
        if self.lock == "equality":
            for i in self.locked:
                e_ = spec.add_equality()
                e_.type, e_.objtype, e_.name1 = mujoco.mjtEq.mjEQ_JOINT, mujoco.mjtObj.mjOBJ_JOINT, self.names[i]
                e_.data[0] = float(z["q_ref"][0, i])
                e_.solref, e_.solimp = [0.005, 1.0], [0.9999, 0.9999, 0.001, 0.5, 2.0]
        quat = [np.sqrt(0.5), -np.sqrt(0.5), 0.0, 0.0] if UP == 1 else [1.0, 0.0, 0.0, 0.0]     # plane normal along the vertical axis
        for c, bname in enumerate(str(b) for b in z["contact_bodies"]):
            bit = 2 << c
            common = dict(condim=3 if mu > 0 else 1, friction=[max(mu, 1e-6), 0.005, 0.0001], solref=[tc, 1.0], solimp=list(solimp))   # mu = 0: normal force only
            spec.worldbody.add_geom(name=f"fb_plane_{c}", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5.0, 5.0, 0.1], quat=quat, contype=0, conaffinity=bit, rgba=[0.5, 0.5, 0.5, 0.2], **common)
            spec.body(bname).add_geom(name=f"fb_point_{c}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0, 0], contype=bit, conaffinity=0, rgba=[0.9, 0.2, 0.2, 1], **common)
        m_old = self.m
        m = spec.compile()
        assert m.nv == m_old.nv and np.allclose(m.body_mass, m_old.body_mass) and np.allclose(m.body_inertia, m_old.body_inertia), "the contact geoms must not change the dynamics"
        m.opt.timestep, m.opt.integrator = self.dt, mujoco.mjtIntegrator.mjINT_EULER
        m.opt.disableflags = int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)   # geoms are moved every frame; the precomputed bounding-volume trees would be stale
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        m.opt.tolerance, m.opt.iterations = 1e-12, 200
        self.m, self.d = m, mujoco.MjData(m)
        self.gp = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"fb_point_{c}") for c in range(2)]
        self.gl = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"fb_plane_{c}") for c in range(2)]
        m.geom_sameframe[self.gp + self.gl] = 0                      # these geoms are moved at run time: their own pose must be used, not the body frame
        self.tc, self.rho, self.radius, self.point = tc, rho, radius, point
        self._calibrate(cop)

    # ---- helpers -------------------------------------------------------------------------------
    def _place(self, t, h=None):
        """sphere at the sole point of frame t, plane at its calibrated height (or at h)"""
        for c in range(2):
            self.m.geom_pos[self.gp[c]] = self.c_loc[t, c]
            self.m.geom_pos[self.gl[c]][UP] = (self.c_h[t, c] if h is None else h[c]) if self.c_on[t, c] else OFF

    def _base_forces(self, t, d):
        """forces of the reference solution at frame t for the state in d: paired torques, pelvis residual, knee preload (no foot wrench)"""
        d.ctrl[:] = 0.0
        tau = self.tau_ff[t].copy()
        if self.lock == "equality":
            tau[self.locked] = 0.0                                # as in the environment: locked joints are held by their constraints, not by a torque
        d.ctrl[self.act] = tau
        d.qfrc_applied[:] = 0.0
        if self.preload:
            for (a_f, k_drv, _), dc, f_f in zip(self.coup, self.dcoup, self.fol[t]):
                d.qfrc_applied[a_f] += f_f
                d.qfrc_applied[self.adr[k_drv]] -= P.polyval(d.qpos[self.adr[k_drv]], dc) * f_f

    def _contact_at(self, d, qacc):
        """contact force (world, on the foot) and contact position per foot if the system accelerates with qacc, for the constraints in d"""
        m = self.m
        f, pos = np.zeros((2, 3)), np.zeros((2, 3))
        if d.nefc == 0 or d.ncon == 0:
            return f, pos
        jar = np.zeros(d.nefc)
        mujoco.mj_mulJacVec(m, d, jar, qacc)
        jar -= d.efc_aref
        mujoco.mj_constraintUpdate(m, d, jar, None, 0)
        force = d.efc_force.copy()
        for i in range(d.ncon):
            con = d.contact[i]
            c = self.gp.index(con.geom2) if con.geom2 in self.gp else self.gp.index(con.geom1) if con.geom1 in self.gp else None
            if c is None or con.efc_address < 0:
                continue
            rows = slice(con.efc_address, con.efc_address + con.dim)
            vec = np.zeros(d.nefc)
            vec[rows] = force[rows]
            Q = np.zeros(m.nv)
            mujoco.mj_mulJacTVec(m, d, Q, vec)
            jacp = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jacp, None, con.pos, self.bodies[c])
            f[c] = np.linalg.lstsq(jacp.T, Q, rcond=None)[0]       # the force on the foot at the contact position that gives this generalized force
            pos[c] = con.pos
        return f, pos

    def _calibrate(self, cop):
        m, d, T = self.m, self.d, self.T
        self.c_on = self.FW[:, :, UP].T > 0                         # (T, foot)
        self.c_loc, self.c_h = np.zeros((T, 2, 3)), np.full((T, 2), OFF)
        self.c_f, self.c_mom = np.zeros((T, 2, 3)), np.zeros((T, 2, 3))
        self.c_pen = np.zeros((T, 2))
        for t in range(T):
            if not self.c_on[t].any():
                continue
            mujoco.mj_resetData(m, d)
            d.qpos[:], d.qvel[:] = self.qpos_ref[t], self.qvel_ref[t]
            # reference acceleration: no contact, measured wrench at the ankle
            self.m.geom_pos[self.gl[0]][UP] = self.m.geom_pos[self.gl[1]][UP] = OFF
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            self._base_forces(t, d)
            pa, bottom = np.zeros((2, 3)), np.zeros(2)
            for c, b in enumerate(self.bodies):
                pa[c] = d.xanchor[self.AJ[c]]
                mujoco.mj_applyFT(m, d, self.FW[c, t], self.MF[c, t], pa[c], b, d.qfrc_applied)
                if self.c_on[t, c]:
                    p = cop[t, c] if self.point == "cop" else pa[c]
                    self.c_loc[t, c] = d.xmat[b].reshape(3, 3).T @ (p - d.xpos[b])
                    bottom[c] = p[UP] - self.radius
            mujoco.mj_forward(m, d)
            a_ref = d.qacc.copy()
            # plane height per foot by bisection: contact normal force at the reference acceleration = rho * measured vertical force
            lo, hi = bottom - 0.05, bottom + 0.05
            target = self.rho * self.FW[:, t, UP]
            for it in range(40):
                h = 0.5 * (lo + hi)
                self._place(t, h)
                mujoco.mj_forward(m, d)
                f, _ = self._contact_at(d, a_ref)
                up = f[:, UP] < target
                lo, hi = np.where(up, h, lo), np.where(up, hi, h)
            h = lo                                                 # the side that carries at most the target
            self.c_h[t] = np.where(self.c_on[t], h, OFF)
            self._place(t)
            mujoco.mj_forward(m, d)
            f, pos = self._contact_at(d, a_ref)
            for c in range(2):
                if self.c_on[t, c]:
                    self.c_f[t, c], self.c_mom[t, c] = f[c], np.cross(pos[c] - pa[c], f[c])
                    self.c_pen[t, c] = h[c] - bottom[c]
        self.FWc = self.FW - self.c_f.transpose(1, 0, 2)            # what is still applied by time
        self.MFc = self.MF - self.c_mom.transpose(1, 0, 2)
        mujoco.mj_resetData(m, d)

    # ---- the foot wrench of the environment -------------------------------------------------------
    def _ref_foot(self, t):
        return

    def _contact(self, t):
        m, d = self.m, self.d
        self._place(t)
        out = np.zeros(m.nv)
        for c, b in enumerate(self.bodies):
            f, mom = self.FWc[c, t], self.MFc[c, t]
            if np.any(f) or np.any(mom):
                mujoco.mj_applyFT(m, d, f, mom, d.xanchor[self.AJ[c]], b, out)
        return out

    def contact_force(self):
        """solver contact force per foot (world, on the foot) of the last step"""
        return self._contact_at(self.d, self.d.qacc.copy())[0]
