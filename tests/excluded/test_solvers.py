import numpy as np
import pandas as pd
import pytest

from rsome import ro
from rsome import lpg_solver as lpg
from rsome import eco_solver as eco
from rsome import clb_solver as clb
from rsome import grb_solver as grb
from rsome import msk_solver as msk
from rsome import cpt_solver as cpt

from tests.check_funs import _check_no_solution, _check_optimal_solution


np.random.seed(0)

@pytest.mark.parametrize('shape1, shape2', [
    ((6, 3), (3, 6)),
    ((1, 15), (15, 1)),
    ((1, 1), (1, 1))
])
def test_linear_solver(shape1, shape2):

    r = np.random.randn(*shape2)
    xv = np.random.randn(*shape1)

    model = ro.Model()
    x = model.dvar(shape1)
    model.min((x@abs(r)).sum())
    model.st(x <= 0)

    _check_no_solution(model, lpg)
    _check_no_solution(model, eco)
    _check_no_solution(model, clb)
    _check_no_solution(model, grb, open_source=False)
    _check_no_solution(model, msk, open_source=False)
    _check_no_solution(model, cpt, open_source=False)

    _check_no_solution(model, 'Scipy')
    _check_no_solution(model, 'Ecos')
    _check_no_solution(model, 'Clarabel')
    _check_no_solution(model, 'Gurobi', open_source=False)
    _check_no_solution(model, 'Mosek', open_source=False)
    _check_no_solution(model, 'COPT', open_source=False)
    with pytest.raises(KeyError):
        model.solve('rsome')
    with pytest.raises(RuntimeError):
        x.get()
    
    model = ro.Model()
    x = model.dvar(shape1, 'B')
    model.min((x@r).sum())
    model.st(x <= -0.5)
    _check_no_solution(model, lpg)
    _check_no_solution(model, eco)
    _check_no_solution(model, clb, solver_error=True)
    _check_no_solution(model, grb, open_source=False)
    _check_no_solution(model, msk, open_source=False)
    _check_no_solution(model, cpt, open_source=False)

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar(5)
    z = model.dvar(3)
    model.min((x@r).sum() + y.sum() + z.sum())
    model.st(x == xv)
    model.st(0 <= y, y <= 0)
    model.st(-2 <= z, z <= 0)
    target = (xv@r).sum() - 2*3
    _check_optimal_solution(model, target, 'Scipy')
    _check_optimal_solution(model, target, 'Ecos')
    _check_optimal_solution(model, target, 'Clarabel', dual=False)
    _check_optimal_solution(model, target, 'Gurobi', open_source=False)
    _check_optimal_solution(model, target, 'Mosek', open_source=False)
    _check_optimal_solution(model, target, 'COPT', dual=False, open_source=False)

    model = ro.Model()
    x = model.dvar(shape1, vtype='B')
    model.max((x*xv).sum())
    model.st(x >= 0)
    target = xv[xv > 0].sum()
    _check_optimal_solution(model, target, 'Scipy', mip=True)
    _check_optimal_solution(model, target, 'Ecos', mip=True)
    _check_optimal_solution(model, target, 'Clarabel', solver_error=True, mip=True)
    _check_optimal_solution(model, target, 'Gurobi', mip=True, open_source=False)
    _check_optimal_solution(model, target, 'Mosek', mip=True, open_source=False)
    _check_optimal_solution(model, target, 'COPT', mip=True, open_source=False)

    model = ro.Model()
    x = model.dvar(shape1, vtype='I')
    model.max((x).sum())
    model.st(0.1 + x <= 10*xv)
    target = np.floor(10*xv - 0.1).sum()
    _check_optimal_solution(model, target, 'Scipy', mip=True)
    _check_optimal_solution(model, target, 'Ecos', mip=True)
    _check_optimal_solution(model, target, 'Clarabel', solver_error=True, mip=True)
    _check_optimal_solution(model, target, 'Gurobi', mip=True, open_source=False)
    _check_optimal_solution(model, target, 'Mosek', mip=True, open_source=False)
    _check_optimal_solution(model, target, 'COPT', mip=True, open_source=False)


@pytest.mark.parametrize('shape1, shape2', [
    ((12, 3), (3,)),
    ((1, 15), (15,)),
    ((1, 1), (1,))
])
def test_soc_solver(shape1, shape2):

    np.random.seed(0)

    r = np.random.randn(*shape2)
    xv = np.random.randn(*shape1)

    model = ro.Model()
    x = model.dvar(shape1)
    model.min((x@r).norm() + 3.5)
    model.st(x == xv)
    target = np.linalg.norm(xv@r) + 3.5
    _check_optimal_solution(model, target, 'Scipy', solver_error=True)
    _check_optimal_solution(model, target, 'Ecos')
    _check_optimal_solution(model, target, 'Clarabel')
    _check_optimal_solution(model, target, 'Gurobi', open_source=False)
    _check_optimal_solution(model, target, 'Mosek', open_source=False)
    _check_optimal_solution(model, target, 'COPT', open_source=False)


@pytest.mark.parametrize('shape1, shape2', [
    ((6, 4), (4,)),
    ((12, 3), (3,)),
    ((1, 15), (15,)),
    ((1, 1), (1,))
])
def test_exp_solver(shape1, shape2):

    np.random.seed(0)

    r = np.random.randn(*shape2)
    xv = np.random.randn(*shape1)

    model = ro.Model()
    x = model.dvar(shape1)
    model.min((x@r).norm() + (x).exp().sum())
    model.st(x == xv + 0.1)
    target = np.linalg.norm((xv+0.1)@r) + np.exp(xv+0.1).sum()
    _check_optimal_solution(model, target, 'Scipy', solver_error=True)
    _check_optimal_solution(model, target, 'Ecos')
    _check_optimal_solution(model, target, 'Clarabel')
    _check_optimal_solution(model, target, 'Gurobi', solver_error=True)
    _check_optimal_solution(model, target, 'Mosek', open_source=False)
    _check_optimal_solution(model, target, 'COPT', open_source=False)


@pytest.mark.parametrize('n', [
    13, 18, 23
])
def test_rootdet_solver(n):

    np.random.seed(0)
    vec = np.random.rand(n, 10*n)
    yv = np.random.rand(n)
    A = vec@vec.T

    model = ro.Model()
    X = model.dvar(n, 'S')
    y = model.dvar(n, vtype='B')
    model.max(X.rootdet() + y.log().sum())
    model.st(X == A, y == yv)
    _check_no_solution(model, lpg, solver_error=True)
    _check_no_solution(model, eco, solver_error=True)
    _check_no_solution(model, clb, solver_error=True)
    _check_no_solution(model, grb, solver_error=True, open_source=False)
    _check_no_solution(model, msk, solver_error=True, open_source=False)
    _check_no_solution(model, cpt, solver_error=True, open_source=False)

    model = ro.Model()
    X = model.dvar(n, 'S')
    y = model.dvar(n)
    model.max(X.rootdet() + y.log().sum())
    model.st(X == A, y >= yv)
    _check_no_solution(model, lpg, solver_error=True)
    _check_no_solution(model, eco, solver_error=True)
    _check_no_solution(model, clb)
    _check_no_solution(model, grb, solver_error=True, open_source=False)
    _check_no_solution(model, msk, open_source=False)
    _check_no_solution(model, cpt, open_source=False)

    model = ro.Model()
    X = model.dvar(n, 'S')
    model.max(X.rootdet())
    model.st(X == A)
    target = np.linalg.det(A)**(1/n)
    _check_optimal_solution(model, target, 'Scipy', solver_error=True)
    _check_optimal_solution(model, target, 'Ecos', solver_error=True)
    _check_optimal_solution(model, target, 'Clarabel')
    _check_optimal_solution(model, target, 'Gurobi', solver_error=True)
    _check_optimal_solution(model, target, 'Mosek', open_source=False)
    _check_optimal_solution(model, target, 'COPT', open_source=False)
