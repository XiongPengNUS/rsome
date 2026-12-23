"""
This module is used as an interface to call the ECOS solver for solving
(mixed-integer) linear, second-order cone, or exponential cone programs.
"""

import ecos
import numpy as np
import warnings
import time
import sys

import scipy.sparse as sp
from .solution import Solution


version = ecos.__version__
name = 'ECOS'
info = f'{name} {version}'

def solve(form, display=True, log=False, params={}):

    if form.lmi:
        err = 'The solver is incapable of addressing semidefinite cone constraints.'
        raise RuntimeError(err)
    
    bool_idx = [i for i in range(len(form.vtype)) if form.vtype[i] == 'B']
    int_idx = [i for i in range(len(form.vtype)) if form.vtype[i] == 'I']

    cols = form.linear.shape[1]
    eq_idx = np.argwhere(form.sense == 1).flatten()
    ineq_idx = np.argwhere(form.sense == 0).flatten()
    num_ineq = len(ineq_idx)

    c = form.obj

    Gl = form.linear[ineq_idx]

    zlb_idx = np.argwhere(form.lb > -np.inf).flatten()
    num_zlb = len(zlb_idx)
    Glb = sp.csr_matrix((-np.ones(num_zlb),
                         (np.arange(num_zlb, dtype='int'), zlb_idx)),
                        (num_zlb, cols))
    zub_idx = np.argwhere(form.ub < np.inf).flatten()
    num_zub = len(zub_idx)
    Gub = sp.csr_matrix((np.ones(num_zub),
                         (np.arange(num_zub, dtype='int'), zub_idx)),
                        (num_zub, cols))

    Gsc = []
    sc_dim = []
    qmat = form.qmat
    for q in qmat:
        num = len(q)
        socone = sp.csc_matrix((-np.ones(num),
                                (np.arange(num, dtype='int'), q)),
                               (num, cols))
        Gsc.append(socone)
        sc_dim.append(num)

    Gec = []
    xmat = form.xmat
    for e in xmat:
        expcone = sp.csc_matrix((-np.ones(3),
                                 (np.arange(3, dtype='int'), e)),
                                (3, cols))
        Gec.append(expcone)

    G = sp.csc_matrix(sp.vstack([Gl, Glb, Gub] + Gsc + Gec))
    h = np.hstack((form.const[ineq_idx],
                   -form.lb[zlb_idx],
                   form.ub[zub_idx],
                   np.zeros(sum(sc_dim)), np.zeros(len(xmat)*3)))

    dims = {'l': num_ineq + num_zlb + num_zub,
            'q': sc_dim, 'e': len(xmat)}
    if len(eq_idx) > 0:
        A = sp.csc_matrix(form.linear[eq_idx])
        b = form.const[eq_idx]
    else:
        A = b = None

    solver_obj = sys.modules[__name__]
    if display:
        print(f'Being solved by {solver_obj.info}...', flush=True)
        time.sleep(0.2)

    kwargs = dict(verbose=log, max_iters=100000)
    for param, value in params.items():
        kwargs[param] = value
    if len(bool_idx) + len(int_idx) == 0:
        sol = ecos.solve(c, G, h, dims, A, b, **kwargs)

        if len(qmat) + len(xmat) == 0:
            num_constr, num_var = form.linear.shape
            pi = np.ones(num_constr) * np.nan
            upi = np.zeros(num_var)
            lpi = np.zeros(num_var)

            pi[eq_idx] = - sol['y']
            pi[ineq_idx] = - sol['z'][:num_ineq]
            lpi[zlb_idx] = sol['z'][num_ineq + np.arange(num_zlb)]
            upi[zub_idx] = - sol['z'][num_ineq + num_zlb + np.arange(num_zub)]

            y = {'pi': pi, 'upi': upi, 'lpi': lpi}
        else:
            y = None
    else:
        if 'mi_max_iters' not in kwargs:
            kwargs['mi_max_iters'] = 1000000
        if 'mi_verbose' not in kwargs:
            kwargs['mi_verbose'] = log
        sol = ecos.solve(
            c, G, h, dims, A, b,
            bool_vars_idx=bool_idx, int_vars_idx=int_idx,
            **kwargs
        )
        y = None

    info = sol['info']
    stime = info['timing']['runtime']
    status = info['infostring']

    if display:
        print('Solution status: {0}'.format(status))
        print('Running time: {0:0.4f}s'.format(stime))

    if info['exitFlag'] in [0, 10]:
        x_vec = sol['x']
        solution = Solution(solver_obj, info['pcost'], x_vec, status, stime, y=y)
    else:
        warnings.warn('Fail to find the optimal solution.')
        solution = Solution(solver_obj, np.nan, None, status, stime)

    return solution
