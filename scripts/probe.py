import os
import sys
import numpy as np
import nimblephysics as nimble

osim, npz = sys.argv[1], sys.argv[2]
s = nimble.biomechanics.OpenSimParser.parseOsim(os.path.abspath(osim)).skeleton
print("nimble: dofs", s.getNumDofs(), "bodies", s.getNumBodyNodes(), "mass", s.getMass())
print("bodies:", [s.getBodyNode(i).getName() for i in range(s.getNumBodyNodes())])
print("dofs:", [s.getDofByIndex(i).getName() for i in range(s.getNumDofs())])
print("joints:", [s.getJoint(i).getType() for i in range(s.getNumJoints())])

d = np.load(npz, allow_pickle=True)
print("\nnpz keys:")
for k in sorted(d.files):
    a = d[k]
    if a.ndim == 0 or a.size <= 4:
        print(f"  {k:32s} {str(a.dtype):10s} {a.tolist()}")
    else:
        print(f"  {k:32s} {str(a.dtype):10s} {a.shape}")
