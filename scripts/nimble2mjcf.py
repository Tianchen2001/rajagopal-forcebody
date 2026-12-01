"""Export the nimble skeleton parsed from an OpenSim model to a torque-driven MJCF.

The nimble skeleton is the model the ForceBody torque labels were computed on, so
kinematics are read from nimble numerically (no OpenSim joint semantics re-implemented);
masses / COMs / inertias come from the osim Body entries and are cross-checked with nimble.

usage: python scripts/nimble2mjcf.py <osim> <out.xml> [--gravity 9.81]
writes <out.xml> and <out>.json (dof order, joint names, knee coupling polynomials)
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
import nimblephysics as nimble
from scipy.spatial.transform import Rotation as R

ap = argparse.ArgumentParser()
ap.add_argument("osim")
ap.add_argument("out")
ap.add_argument("--gravity", type=float, default=9.81)
ap.add_argument("--poly_margin", type=float, default=0.2, help="rad beyond the joint limits covered by the coupling fit")
args = ap.parse_args()

osim = os.path.abspath(args.osim)
s = nimble.biomechanics.OpenSimParser.parseOsim(osim).skeleton
n = s.getNumDofs()
dof_names = [s.getDofByIndex(i).getName() for i in range(n)]

# ---- inertial parameters from the osim ---------------------------------------------------
osim_bodies = {}
for b in ET.parse(osim).getroot().iter("Body"):
    inertia = b.findtext("inertia")
    if inertia is None:
        inertia = " ".join(b.findtext("inertia_" + k) for k in ("xx", "yy", "zz", "xy", "xz", "yz"))
    osim_bodies[b.get("name")] = (float(b.findtext("mass")), np.array(b.findtext("mass_center").split(), float), np.array(inertia.split(), float))


def rel(body, q):
    s.setPositions(q)
    Tc = body.getWorldTransform().matrix()
    p = body.getParentBodyNode()
    return Tc if p is None else np.linalg.inv(p.getWorldTransform().matrix()) @ Tc


def fmt(v):
    return " ".join(f"{x:.12g}" for x in np.atleast_1d(v))


def rot_axis_anchor(D):
    rv = R.from_matrix(D[:3, :3]).as_rotvec()
    ang = np.linalg.norm(rv)
    axis = rv / ang
    anchor = np.linalg.lstsq(np.eye(3) - D[:3, :3], D[:3, 3], rcond=None)[0]  # point on the axis (min norm)
    return axis, ang, anchor


root = ET.Element("mujoco", model=os.path.splitext(os.path.basename(args.out))[0])
ET.SubElement(root, "compiler", angle="radian", inertiafromgeom="false", autolimits="true", boundmass="0", boundinertia="0", balanceinertia="false")
ET.SubElement(root, "option", gravity=f"0 {-args.gravity:.12g} 0", timestep="0.002")
default = ET.SubElement(root, "default")
ET.SubElement(default, "joint", armature="0", damping="0", frictionloss="0", stiffness="0", limited="false")
ET.SubElement(default, "geom", contype="0", conaffinity="0", rgba="0.8 0.7 0.6 1")
worldbody = ET.SubElement(root, "worldbody")
equality = ET.SubElement(root, "equality")
actuator = ET.SubElement(root, "actuator")

elems, meta = {}, {"dof_names": dof_names, "joints": [], "couplings": [], "gravity": args.gravity}
q0 = np.zeros(n)
EPS = 0.3

for bi in range(s.getNumBodyNodes()):
    body = s.getBodyNode(bi)
    name = body.getName()
    parent = body.getParentBodyNode()
    joint = body.getParentJoint()
    T0 = rel(body, q0)
    T0i = np.linalg.inv(T0)
    e = ET.SubElement(worldbody if parent is None else elems[parent.getName()], "body", name=name, pos=fmt(T0[:3, 3]), quat=fmt(R.from_matrix(T0[:3, :3]).as_quat()[[3, 0, 1, 2]]))
    elems[name] = e

    mass, com, inertia = osim_bodies[name]
    assert abs(mass - body.getMass()) < 1e-9 and np.allclose(com, body.getLocalCOM(), atol=1e-9), f"inertial mismatch on {name}"
    ET.SubElement(e, "inertial", pos=fmt(com), mass=fmt(mass), fullinertia=fmt(inertia))
    ET.SubElement(e, "geom", type="sphere", size="0.015", pos=fmt(com))

    idx = [joint.getIndexInSkeleton(i) for i in range(joint.getNumDofs())]
    jtype = joint.getType()
    specs = []  # (dof index, kind, axis, anchor)
    if jtype.startswith("CustomJoint"):
        # 1-dof spatial mechanism: D(theta) = Trans(u) * Euler(order; a1, a2, a3) about the joint origin, in the child frame.
        # One Euler angle equals theta (the driver hinge); the other angles and u are functions of theta -> polynomial equalities.
        assert len(idx) == 1, "only 1-dof custom joints are handled"
        i = idx[0]
        d = s.getDofByIndex(i)
        lo, hi = d.getPositionLowerLimit() - args.poly_margin, d.getPositionUpperLimit() + args.poly_margin
        th = np.linspace(lo, hi, 400)
        Tc = joint.getTransformFromChildBodyNode().matrix()
        Rc, anchor = Tc[:3, :3], Tc[:3, 3]
        order = str(joint.getAxisOrder()).split(".")[-1]
        flip = np.array([joint.getFlipAxisMap()["XYZ".index(c)] for c in order])  # a flipped axis = same rotation, opposite sign
        A, U = [], []
        for t in th:
            q = q0.copy(); q[i] = t
            D = T0i @ rel(body, q)
            A.append(R.from_matrix(Rc.T @ D[:3, :3] @ Rc).as_euler(order))
            U.append(D[:3, 3] - (anchor - D[:3, :3] @ anchor))
        A, U = np.array(A) * flip, np.array(U)
        drv = int(np.argmin([np.abs(A[:, k] - th).max() for k in range(3)]))
        assert np.abs(A[:, drv] - th).max() < 1e-9, f"{name}: no Euler angle of the custom joint equals the coordinate"

        def couple(jname, kind, axis, pos, y):
            coef = np.polynomial.polynomial.polyfit(th, y, 4)
            err = np.abs(np.polynomial.polynomial.polyval(th, coef) - y).max()
            ET.SubElement(e, "joint", name=jname, type=kind, axis=fmt(axis), pos=fmt(pos))
            ET.SubElement(equality, "joint", joint1=jname, joint2=dof_names[i], polycoef=fmt(coef), solref="0.005 1", solimp="0.9999 0.9999 0.001")
            meta["couplings"].append({"joint": jname, "driver": dof_names[i], "kind": kind, "polycoef": coef.tolist(), "fit_max_err": float(err), "range": [lo, hi]})

        for k, ax in enumerate("xyz"):
            if np.abs(U[:, k]).max() > 1e-9:
                couple(f"{dof_names[i]}_t{ax}", "slide", np.eye(3)[k], np.zeros(3), U[:, k])
        for k, letter in enumerate(order):
            axis = Rc[:, "XYZ".index(letter)] * flip[k]
            if k == drv:
                ET.SubElement(e, "joint", name=dof_names[i], type="hinge", axis=fmt(axis), pos=fmt(anchor))
                meta["joints"].append(dof_names[i])
                ET.SubElement(actuator, "motor", name=dof_names[i], joint=dof_names[i], gear="1")
            elif np.abs(A[:, k]).max() > 1e-9:
                couple(f"{dof_names[i]}_r{letter.lower()}", "hinge", axis, anchor, A[:, k])
    else:
        for i in idx:
            q = q0.copy(); q[i] = EPS
            D = T0i @ rel(body, q)
            if np.linalg.norm(R.from_matrix(D[:3, :3]).as_rotvec()) < 1e-12:
                specs.append((i, "slide", D[:3, 3] / EPS, np.zeros(3)))
            else:
                axis, ang, anchor = rot_axis_anchor(D)
                assert abs(ang - EPS) < 1e-9, f"{dof_names[i]}: non-unit rotation gain"
                specs.append((i, "hinge", axis, anchor))
        specs.sort(key=lambda x: x[1] != "slide")  # translations first in the chain, then rotations in dof order

    for i, kind, axis, anchor in specs:
        d = s.getDofByIndex(i)
        ET.SubElement(e, "joint", name=dof_names[i], type=kind, axis=fmt(axis), pos=fmt(anchor))
        meta["joints"].append(dof_names[i])
        if i >= 6:
            ET.SubElement(actuator, "motor", name=dof_names[i], joint=dof_names[i], gear="1")
        else:
            ET.SubElement(actuator, "motor", name="residual_" + dof_names[i], joint=dof_names[i], gear="1")

ET.indent(root)
ET.ElementTree(root).write(args.out)
json.dump(meta, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)
print(f"wrote {args.out}: {s.getNumBodyNodes()} bodies, {n} dofs, mass {s.getMass():.6f}")
for c in meta["couplings"]:
    unit = "mm" if c["kind"] == "slide" else "mrad"
    print(f"  coupling {c['joint']} <- {c['driver']}: quartic fit max err {c['fit_max_err']*1e3:.5f} {unit}")
