import numpy as np
import pytest

from rsome import ro

from tests.check_funs import _check_optimal_solution, _check_expr_values


np.random.seed(0)
gap = 1e-4


@pytest.mark.parametrize('n, m', [
    (13, 20),
    (18, 5),
    (17, 39),
    (19, 1),
    (16, 1)
])
def test_schur_complement(n, m):

    A = np.random.rand(n, n)
    b = np.random.rand(n)
    c = np.random.rand(n)
    d = np.random.rand()
    model = ro.Model()
    x = model.dvar(n)
    obj = (c@x + d)
    model.min(obj)
    model.st(obj.schur(A@x + b, np.eye(n)))
    target = (A@x + b).sumsqr()
    _check_optimal_solution(model, target)

    Bv = np.random.rand(n, m)
    model = ro.Model()
    A = model.dvar((n, n))
    B = model.dvar((n, m))
    C = np.eye(m)
    model.min(A.trace())
    model.st(A.schur(B, C))
    model.st(B == Bv)
    target = Bv @ Bv.T
    _check_optimal_solution(model, A.trace())
    _check_expr_values(A, target, var=True)

    model = ro.Model()
    A = model.dvar(n, 'S')
    B = np.eye(n)
    vec = np.random.rand(n, n*m*5)
    C = vec@vec.T / n / m
    model.min(A.trace())
    model.st(A.schur(B, C))
    target = np.eye(n)
    _check_optimal_solution(model, A.trace())
    _check_expr_values(A@C, target)


@pytest.mark.parametrize('n', [
    13, 18, 17, 26
])
def test_rootdet(n):

    vec = np.random.rand(n, 10*n)
    A = vec@vec.T

    model = ro.Model()
    X = model.dvar(n, 'S')
    model.max(X.rootdet())
    model.st(X == A)
    target = np.linalg.det(A)**(1/n)
    _check_optimal_solution(model, target)

@pytest.mark.parametrize('n, m', [
    (3, 5),
    (2, 9),
    (12, 3),
    (17, 1),
    (1, 10)
])
def test_schur(n, m):

    Bv = np.random.rand(n, m)
    model = ro.Model()
    A = model.dvar((n, n))
    B = model.dvar((n, m))
    C = np.eye(m)
    model.min(A.trace())
    sc = (A - 2).schur(B, C)
    model.st(sc)
    model.st(B == Bv)
    target = A.trace()
    _check_optimal_solution(model, target)
    psd_mat = C - B.get().T@ np.linalg.inv((A - 2).get())@B.get()
    assert (np.linalg.eigvals(psd_mat) >= -gap).all()


@pytest.mark.parametrize('n, m', [
    (3, 5),
    (2, 9),
    (12, 3),
    (17, 1),
    (1, 10)
])
def test_ro_lmi(n, m):

    xv = np.random.rand(n)
    zv = np.random.rand(n)

    model = ro.Model()
    x = model.dvar(n)
    z = model.rvar(n)
    U = model.rvar((n, n))
    uset = (U.schur((z - zv), 1), U == np.eye(n))
    model.minmax(x@z, uset)
    model.st(x == xv)
    target = xv@zv + np.linalg.norm(xv)
    _check_optimal_solution(model, target)

    xv = np.random.rand(n)
    zv = np.random.rand(m, n)

    model = ro.Model()
    x = model.dvar(n)
    z = model.rvar((m, n))
    U = model.rvar((n, n))
    uset = [U == np.eye(n)] + [U.schur((z[i] - zv[i]), 1) for i in range(m)]
    model.minmax((z@x).sum(), uset)
    model.st(x == xv)
    target = (zv@xv).sum() + np.linalg.norm(xv) * m
    _check_optimal_solution(model, target)

    Xv = np.random.rand(n, n)
    Zv = np.random.randn(n, n)

    model = ro.Model()
    X = model.dvar((n, n))
    Z = model.rvar((n, n))
    uset = ((Z-Zv).rootdet() >= 1, Z.abs() <= 10)
    model.maxmin((X*Z).sum() + 0.1*Z.sum(), uset)
    model.st(X == Xv)

    verify = ro.Model()
    Z = verify.dvar((n, n))
    verify.min((Xv*Z).sum() + 0.1*Z.sum())
    verify.st((Z - Zv).rootdet() >= 1, Z.abs() <= 10)
    verify.solve()

    target = verify.get()
    _check_optimal_solution(model, target)
