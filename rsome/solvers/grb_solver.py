"""
This module is used as an interface to call the Gurobi solver for solving
(mixed-integer) linear or second-order cone programs.
"""

import numpy as np
import warnings
import time
import sys

from .solution import Solution


try:
    import gurobipy as gp
    from gurobipy import GurobiError

    version = '.'.join([str(d) for d in gp.gurobi.version()])
    name = 'Gurobi'
    info = f'{name} {version}'
except:
    gp = None

def solve(form, display=True, log=False, params={}):

    if len(form.xmat) > 0:
        err = (
            "The solver is incapable of addressing exponential cone"
            "constraints."
        )
        raise RuntimeError(err)
    if len(form.lmi) > 0:
        err = (
            "The solver is incapable of addressing positive semidefinite cone"
            "constraints."
        )
        raise RuntimeError(err)
    if gp is None: 
        raise ImportError("The Gurobi package is not installed.")

    nv = form.linear.shape[1]
    vtype = list(form.vtype)

    grb = gp.Model()
    x = grb.addMVar(nv, lb=form.lb, ub=form.ub, vtype=vtype)

    indices_eq = (form.sense == 1)
    indices_ineq = (form.sense == 0)
    linear_eq = form.linear[indices_eq, :]
    linear_ineq = form.linear[indices_ineq, :]
    const_eq = form.const[indices_eq]
    const_ineq = form.const[indices_ineq]
    if len(indices_eq) > 0:
        c_eq = grb.addMConstr(linear_eq, x, '=', const_eq)
        # grb.addMConstrs(linear_eq, x, '=', const_eq)
    if len(indices_ineq) > 0:
        c_ineq = grb.addMConstr(linear_ineq, x, '<', const_ineq)
        # grb.addMConstrs(linear_ineq, x, '<', const_ineq)

    for constr in form.qmat:
        index_right = constr[0:1]
        index_left = constr[1:]
        A = np.eye(len(index_left))
        grb.addConstr(x[index_left] @ A @ x[index_left] <=
                      x[index_right] @ x[index_right])

    grb.setObjective(form.obj @ x)

    if not log:
        grb.setParam('LogToConsole', 0)
    try:
        for param, value in params.items():
            if eval('grb.Params.{}'.format(param)) is None:
                raise ValueError('Unknown parameter')
            grb.setParam(param, value)

    except (TypeError, AttributeError, ValueError):
        raise ValueError('Incorrect parameters or values.')
    
    solver_obj = sys.modules[__name__]
    if display:
        print(f'Being solved by {solver_obj.info}...', flush=True)
        time.sleep(0.2)
    grb.optimize()
    if display:
        print('Solution status: {0}'.format(grb.Status))
        print('Running time: {0:0.4f}s'.format(grb.Runtime))

    try:
        pi = np.ones(form.linear.shape[0]) * np.nan
        upi = np.zeros(nv)
        lpi = np.zeros(nv)
        pi[indices_eq] = c_eq.pi
        pi[indices_ineq] = c_ineq.pi
        rc = x.rc
        upi[rc < 0] = rc[rc < 0]
        lpi[rc > 0] = rc[rc > 0]
        y = {'pi': pi, 'upi': upi, 'lpi': lpi}
    except GurobiError:
        y = None

    try:
        solution = Solution(solver_obj, grb.ObjVal, np.array(grb.getAttr('X')),
                            grb.Status, grb.Runtime, y=y)
    except AttributeError:
        warnings.warn('Fail to find the optimal solution.')
        solution = Solution(solver_obj, np.nan, None, grb.Status, grb.Runtime)

    return solution
