"""
This module is used as an interface to call the Clarabel solver for solving
conic programs.
"""

import clarabel
import numpy as np
import warnings
import time
import sys

from scipy.sparse import csr_matrix, csc_matrix, vstack
from .solution import Solution


version = clarabel.__version__
name = 'Clarabel'
info = f'{name} {version}'

def solve(form, display=True, log=False, params={}):

    if any(form.vtype != 'C'):
        raise RuntimeError('The solver does not support mixed-integer optimization.')

    obj = form.obj
    A = form.linear
    b = form.const
    sense = form.sense
    lb = form.lb
    ub = form.ub
    qmat = form.qmat
    xmat = form.xmat
    lmi = form.lmi


    num_cols = A.shape[1]
    idx_lb = np.argwhere(lb > -np.inf).flatten().tolist()
    idx_ub = np.argwhere(ub < np.inf).flatten().tolist()
    num_lb = len(idx_lb)
    num_ub = len(idx_ub)

    Aeq = A[sense == 1, :]
    Aineq = A[sense == 0, :]
    Abound = csr_matrix(([-1]*num_lb + [1]*num_ub,
                         (np.arange(num_lb + num_ub), idx_lb + idx_ub)),
                        shape=[num_lb + num_ub, num_cols])

    qmat = form.qmat
    Asoc = []
    q_dims = []
    for q in qmat:
        Asoc.append(csr_matrix(([-1] * len(q), (np.arange(len(q)), q)),
                               shape=(len(q), num_cols)))
        q_dims.append(len(q))

    xmat = form.xmat
    Aexc = []
    for e in xmat:
        ix, jx = [0, 1, 2], [e[0], e[2], e[1]]
        Aexc.append(csr_matrix((-np.ones(3), (ix, jx)), shape=(3, num_cols)))
    ep_num = len(xmat)

    Aspc = []
    bspc = []
    s_dims = []
    Aspc_eq = []
    bspc_eq = []
    for mc in lmi:
        dim = mc['dim']
        vdim = dim * (1+dim) // 2
        i, j = np.tril_indices(dim)
        k = i*dim + j

        scales = np.array([1 if ii==jj else 2**0.5 for ii, jj in zip(i, j)])
        sp_scales = csr_matrix((scales, (range(vdim), range(vdim))), shape=(vdim, vdim))

        Aspc.append(-sp_scales@mc['linear'][k, :])
        bspc.extend((-scales*mc['const'][i, j]).tolist())
        s_dims.append(dim)

        i1, j1 = np.tril_indices(dim, -1)
        k1, k2 = i1*dim + j1, i1 + j1*dim
        Aspc_eq.append(mc['linear'][k1, :] - mc['linear'][k2, :])
        bspc_eq.extend((mc['const'][i1, j1] - mc['const'][j1, i1]).tolist())
    num_spc_eq = len(bspc_eq)

    Amat = vstack([Aeq] + Aspc_eq + [Aineq, Abound] +
                  Asoc + Aexc + Aspc).tocsc()

    bvec = np.array(b[sense == 1].tolist() + bspc_eq +
                    b[sense == 0].tolist() + (-lb[idx_lb]).tolist() + (ub[idx_ub]).tolist() +
                    [0]*sum(q_dims) + [0]*(3*ep_num) + bspc)

    cones = []
    if Aeq.shape[0] + num_spc_eq > 0:
        cones.append(clarabel.ZeroConeT(Aeq.shape[0] + num_spc_eq))
    if Aineq.shape[0]+ num_lb + num_ub > 0:
        cones.append(clarabel.NonnegativeConeT(Aineq.shape[0] + num_lb + num_ub))
    for q in q_dims:
        cones.append(clarabel.SecondOrderConeT(q))
    cones.extend([clarabel.ExponentialConeT()] * ep_num)
    for d in s_dims:
        cones.append(clarabel.PSDTriangleConeT(d))

    settings = clarabel.DefaultSettings()
    settings.max_iter = 1000000
    settings.verbose = log
    for param, value in params.items():
        #exec('settings.{0} = {1}'.format(param, value))
        setattr(settings, param, value)

    P = csc_matrix((num_cols, num_cols))
    solver = clarabel.DefaultSolver(P, obj, Amat, bvec, cones, settings)

    solver_obj = sys.modules[__name__]
    if display:
        print('', f'Being solved by {solver_obj.info}...', sep='', flush=True)
        time.sleep(0.2)
    sol = solver.solve()
    stime = sol.solve_time
    status = sol.status.__repr__()

    if display:
        print('Solution status: {0}'.format(status))
        print('Running time: {0:0.4f}s'.format(stime))

    if status in ['Solved', 'MaxIterations', 'MaxTime']:
        solution = Solution(solver_obj, sol.obj_val, np.array(sol.x), status, stime, y=None)
    else:
        warnings.warn('Fail to find the optimal solution.')
        solution = Solution(solver_obj, np.nan, None, status, stime, y=None)

    return solution
