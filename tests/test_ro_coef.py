import numpy as np
import pandas as pd
import pytest

from rsome import ro

from tests.check_funs import _check_no_solution, _check_optimal_solution, _check_expr_values


np.random.seed(0)
gap = 1e-4

@pytest.mark.parametrize('shape1, shape2', [
    ((1, 4, 5), (5, 4)),
    ((2, 10, 3), (3, 10)),
    ((3, 1, 9, 6), (6, 9)),
    ((2, 4, 12, 1), (1, 12)),
    ((1, 1, 15), (15, 1)),
    ((3, 1, 1), (1, 1))
])
def test_det_coef(shape1, shape2):

    xv = np.random.randn(*shape1)
    cs = np.random.randn(shape2[-1])
    ds = np.random.randn(shape1[-2])

    model = ro.Model()
    x = model.dvar(shape1)
    a = model.dvar((shape1[-1], shape1[-1]))
    z = model.coef(shape2)
    b = model.coef()

    model.max(((x@z)@cs).sum() + b)
    model.st(b*x == xv)

    with pytest.raises(ValueError):
        z.exp()
    with pytest.raises(ValueError):
        (a).schur(z.sum(axis=1)[None, :], 1)

    with pytest.raises(RuntimeError):
        model.solve()

    for i in range(5):
        zv = np.random.randn(*shape2)
        bv = np.random.randn()
        z.set(zv)
        b.set(bv)

        _check_optimal_solution(model, (((xv / bv)@zv)@cs).sum() + bv)

    model = ro.Model()
    x = model.dvar(shape1)
    r = model.coef(shape1)
    b = model.coef()

    model.min((x*r).sum() + b)
    model.st(x + r == xv)

    for _ in range(10):
        rv = np.random.randn(*shape1)
        bv = np.random.randn()
        r.set(rv)
        b.set(bv)
        _check_optimal_solution(model, ((xv - rv)*rv).sum() + bv)

    model = ro.Model()
    x = model.dvar(shape1)
    r = model.coef(shape1)
    b = model.coef()

    model.min(x.sum())
    model.st(x + r == xv)

    with pytest.raises(ValueError):
        b.set(rv)

    for _ in range(10):
        rv = np.random.randn(*shape1)
        bv = np.random.randn()
        r.set(rv)
        b.set(bv)
        _check_optimal_solution(model, (xv - rv).sum())


@pytest.mark.parametrize('shape1, shape2', [
    ((4, 5), (5, 4)),
    ((10, 3), (3, 10)),
    ((9, 6), (6, 9)),
    ((12, 1), (1, 12)),
    ((1, 15), (15, 1)),
    ((1, 1), (1, 1))
])
def test_ro_coef(shape1, shape2):

    xv = np.random.randn(*shape1)
    zv = np.random.randn(*shape2)

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    theta = model.coef()
    with pytest.raises(ValueError):
        model.minmax((x*z.T).sum(), forall=(theta <= 1))
    with pytest.raises(ValueError):
        model.maxmin((x*z.T).sum(), forall=(theta <= 1))

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    theta = model.coef()
    with pytest.raises(ValueError):
        x.adapt(theta)
    with pytest.raises(ValueError):
        (2*x + 3).adapt(z)

    model.minmax((x*z.T).sum(), forall=((z - zv).abs() <= theta))
    model.st(x == xv)

    with pytest.raises(RuntimeError):
        model.solve()

    for _ in range(10):
        tv = np.random.rand() * 0.1
        theta.set(tv)
        target = (xv*zv.T).sum() + abs(xv*tv).sum()
        _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    theta = model.coef(shape2)

    model.maxmin((x*z.T).sum(), forall=((z - zv).abs() <= theta))
    model.st(x == xv)

    with pytest.raises(RuntimeError):
        model.solve()

    for _ in range(10):
        tv = np.random.rand(*shape2) * 0.1
        theta.set(tv)
        target = (xv*zv.T).sum() - abs(xv*tv.T).sum()
        _check_optimal_solution(model, target)
