import numpy as np
import time
import scipy
import scipy.optimize as opt
import warnings
import sys

from .solution import Solution


info = f'Scipy {scipy.__version__}'


def solve(form, display=True, log=False, params={}):

    if form.qmat + form.xmat + form.lmi:
        err = 'The solver is incapable of addressing conic constraints.'
        raise RuntimeError(err)

    A = form.linear
    sense = form.sense
    vtype = form.vtype
    num_constr = A.shape[0]

    solver_obj = sys.modules[__name__]
    if all(vtype == 'C'):
        indices_eq = (form.sense == 1)
        indices_ineq = (form.sense == 0)
        linear_eq = form.linear[indices_eq, :] if len(indices_eq) else None
        linear_ineq = form.linear[indices_ineq, :] if len(indices_ineq) else None
        const_eq = form.const[indices_eq] if len(indices_eq) else None
        const_ineq = form.const[indices_ineq] if len(indices_ineq) else None

        bounds = [(lb, ub) for lb, ub in zip(form.lb, form.ub)]

        default = {'maxiter': 10000000}

        if display:
            print('Being solved by the Scipy LP solver...', flush=True)
            time.sleep(0.2)
        t0 = time.time()
        res = opt.linprog(form.obj, A_ub=linear_ineq, b_ub=const_ineq,
                          A_eq=linear_eq, b_eq=const_eq,
                          bounds=bounds, options=default)
        stime = time.time() - t0
        if display:
            print('Solution status: {0}'.format(res.status))
            print('Running time: {0:0.4f}s'.format(stime))

        if res.status == 0:
            objval = float(form.obj @ res.x)

            pi = np.ones(num_constr) * np.nan
            upi = res['upper']['marginals']
            lpi = res['lower']['marginals']
            pi[indices_eq] = res['eqlin']['marginals']
            pi[indices_ineq] = res['ineqlin']['marginals']
            y = {'pi': pi, 'upi': upi, 'lpi': lpi}

            return Solution(solver_obj, objval, res.x, res.status, stime, y=y)
        else:
            status = res.status
            msg = 'Fail to find the optimal solution, '
            reasons = ('iteration limit is reached.' if status == 1 else
                       'the problem appears to be infeasible.' if status == 2 else
                       'the problem appears to be unbounded.' if status == 3 else
                       'numerical difficulties encountered.')
            msg += 'because {}'.format(reasons)
            warnings.warn(msg)
            return Solution(solver_obj, np.nan, None, status, stime)
    else:
        b_u = form.const
        b_l = np.array([-np.inf] * A.shape[0])
        bool_eq = (sense == 1)
        b_l[bool_eq] = b_u[bool_eq]

        bool_bin = (vtype == 'B')
        lb = form.lb
        ub = form.ub
        lb[bool_bin] = 0
        ub[bool_bin] = 1

        integrality = np.zeros(A.shape[1])
        integrality[vtype != 'C'] = 1

        if display:
            print('Being solved by the Scipy MILP solver...', flush=True)
            time.sleep(0.2)
        t0 = time.time()
        res = opt.milp(form.obj,
                       constraints=opt.LinearConstraint(A, b_l, b_u),
                       bounds=opt.Bounds(lb, ub),
                       integrality=integrality)
        stime = time.time() - t0
        if display:
            print('Solution status: {0}'.format(res.status))
            print('Running time: {0:0.4f}s'.format(stime))

        if res.status == 0:
            objval = float(form.obj @ res.x)
            return Solution(solver_obj, objval, res.x, res.status, stime)
        else:
            msg = 'Fail to find the optimal solution.'
            warnings.warn(msg)
            return Solution(solver_obj, np.nan, None, res.status, stime)
