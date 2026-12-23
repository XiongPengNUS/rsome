from scipy.sparse import coo_matrix
import numpy as np
import pandas as pd
import pytest

from rsome import ro
from rsome.demod import SOCone, IPCone, ExpoCone
import rsome as rso

from tests.check_funs import _check_optimal_solution, _check_expr_values


np.random.seed(0)
gap = 1e-4


def test_model():

    model = ro.Model()
    x = model.dvar(10)
    y = model.dvar()

    another_model = ro.Model()
    u = another_model.dvar(10)
    v = another_model.dvar()

    with pytest.raises(ValueError):
        x + u

    with pytest.raises(ValueError):
        x + y + u

    with pytest.raises(ValueError):
        model.min(u.sum())
    with pytest.raises(ValueError):
        model.min(np.arange(5))
    with pytest.raises(TypeError):
        model.min('obj')
    with pytest.raises(TypeError):
        model.min([1, 2, 3])
    with pytest.raises(TypeError):
        model.min(pd.DataFrame({'this': [0]}))

    with pytest.raises(ValueError):
        model.st(u + v <= 0)
    with pytest.raises(TypeError):
        model.st(np.arange(5))
    with pytest.raises(TypeError):
        model.st(True)
    with pytest.raises(TypeError):
        model.st('constr')
    with pytest.raises(TypeError):
        model.st(range(5))


def test_scalar_variable():

    model = ro.Model()
    x = model.dvar()
    y = model.dvar()

    assert x.size == 1
    assert x.shape == ()
    assert x.T.size == 1
    assert x.T.shape == ()
    assert x.exp().size == 1
    assert x.exp().shape == ()

    assert x.__repr__() == "a variable"
    assert x.T.__repr__() == "an affine expression"
    assert (x + y).__repr__() == "an affine expression"
    assert x.exp().__repr__() == "a convex expression"
    assert x.log().__repr__() == "a concave expression"
    assert x.pexp(y).__repr__() == "a convex expression"
    assert x.plog(y).__repr__() == "a concave expression"
    assert (x >= 0).__repr__() == "1 nonnegative constraint"
    assert (y <= 0).__repr__() == "1 nonpositive constraint"

    with pytest.raises(IndexError):
        x[0]

@pytest.mark.parametrize('shape', [
    1, (5,), (6, 7), (8, 10, 17)
])
def test_scalar_operation(shape):

    model = ro.Model()
    x = model.dvar()
    shape = shape if isinstance(shape, tuple) else (shape,)

    a = np.random.rand(*shape)
    size = a.size

    suffix = 's' if a.size > 1 else ''
    affine_string = f"{'x'.join([str(dim) for dim in a.shape])} affine expression{suffix}"
    convex_string = f"{'x'.join([str(dim) for dim in a.shape])} convex expression{suffix}"
    concave_string = f"{'x'.join([str(dim) for dim in a.shape])} concave expression{suffix}"

    assert (x + a).__repr__() == affine_string
    assert (x * a).__repr__() == affine_string
    assert (x - a).__repr__() == affine_string
    assert (x + a).__repr__() == affine_string
    assert x.pexp(a).__repr__() == convex_string
    assert x.plog(a).__repr__() == concave_string
    assert (x.exp() + a).sum().__repr__() == "a convex expression"
    assert (x + a).sumsqr().__repr__() == "a convex expression"
    assert (x + a).gmean().__repr__() == "a concave expression"

    assert (x + a >= 0).__repr__() == f"{size} linear inequality constraint{suffix}"
    assert (x + a == 0).__repr__() == f"{size} linear equality constraint{suffix}"
    assert (x.exp() + a <= 0).__repr__() == f"{size} convex constraint{suffix}"
    assert (- x.log() + a <= 0).__repr__() == f"{size} convex constraint{suffix}"
    assert (- x.exp() + a >= 0).__repr__() == f"{size} convex constraint{suffix}"


@pytest.mark.parametrize('shape1, shape2', [
    (1, 5),
    (6, 6),
    (5, (2, 5)),
    ((4, 8), 8),
    ((2, 3), (8, 2, 3)),
    (3, (8, 2, 3)),
    ((8, 2, 3), 3),
    ((8, 4, 5), (4, 5)),
    ((1, 4, 5), (2, 3, 4, 5)),
    ((2, 3, 4, 5), (1, 4, 5))
])
def test_array_operation(shape1, shape2):

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar(shape2)
    shape1 = shape1 if isinstance(shape1, tuple) else (shape1,)
    shape3 = shape2 if isinstance(shape2, tuple) else (shape2,)
    a = np.random.rand(*shape3)
    xv = np.random.rand(*shape1)
    yv = np.random.rand(*shape3)
    model.min(x.sum() + y.sum())
    model.st(x.T == xv.T, y == yv)
    target = xv.sum() + yv.sum()
    _check_optimal_solution(model, target)

    shape = np.broadcast_shapes(shape1, shape2)

    expr1 = x*2 + y - np.ones(shape1)
    target1 = xv*2 + yv - np.ones(shape1)
    _check_expr_values(expr1, target1, shape=shape)

    assert expr1.format().linear.shape == (expr1.size, np.prod(shape1) + np.prod(shape2))
    assert (expr1.format().const == - np.ones(expr1.shape)).all()
    assert abs(expr1.get() - target1).max() < gap

    expr2 = 2.6*expr1.exp() - 3.5
    target2 = 2.6*np.exp(target1) - 3.5
    _check_expr_values(expr2, target2, shape=shape, expr_type='convex')
    _check_expr_values(expr2.sum(), target2.sum(), expr_type='convex')

    expr3 = 2.6*(expr1 + 10).log() - 3.5
    target3 = 2.6*np.log(target1 + 10) - 3.5
    _check_expr_values(expr3, target3, shape=shape, expr_type='concave')
    _check_expr_values(expr3.sum(), target3.sum(), expr_type='concave')

    expr4 = a*x - a*y +2.5*a
    target4 = (a*xv) - (a*yv) + 2.5*a
    _check_expr_values(expr4, target4, shape=shape)

    expr5 = a*x.exp() + (a*y).square() - 3
    target5 = a*np.exp(xv) + (a*yv)**2 - 3
    _check_expr_values(expr5, target5, shape=shape, expr_type='convex')

    expr6 = a*x.log() + (a*y).gmean() - 3
    target6 = a*np.log(xv) + np.prod(a*yv) ** (1/(a*yv).size) - 3
    _check_expr_values(expr6, target6, shape=shape, expr_type='concave')

    expr7 = expr4.T
    target7 = target4.T
    _check_expr_values(expr7, target7, shape=shape[::-1], expr_type='affine')


@pytest.mark.parametrize('shape1, shape2', [
    ((2, 3), (8, 2, 3)),
    ((8, 4, 5), (4, 5)),
    ((1, 4, 5), (2, 3, 4, 5)),
    ((2, 3, 4, 5), (1, 4, 5))
])
def test_matrix_operation(shape1, shape2):

    dim1, dim2, dim3 = shape1[-2], shape2[-1], shape1[1]

    model = ro.Model()
    x = model.dvar(dim1)
    y = model.dvar(dim2)
    X = model.dvar((dim1, dim1))
    Y = model.dvar((dim2, dim2))
    u = model.dvar(shape1)
    v = model.dvar(shape2)
    w = model.dvar((dim2, dim3))

    A = np.random.rand(shape1[-2], shape2[-1])
    a = np.random.rand(shape2[-1])
    B = np.random.rand(shape1[-1], shape2[-2])
    b = np.random.rand(shape1[-2])
    C = np.random.rand(*(shape1 + shape2))
    xa = np.random.rand(*(x.shape))
    ya = np.random.rand(*(y.shape))
    XX = np.random.rand(*(X.shape))
    Xa = (XX + XX.T) / 2
    Ya = np.random.rand(*(Y.shape))
    ua = np.random.rand(*(u.shape))
    va = np.random.rand(*(v.shape))
    wa = np.random.rand(*(w.shape))

    assert (X >> 0).__repr__() == f"{dim1}x{dim1} linear matrix inequality constraints"
    assert (Y >> 0).__repr__() == f"{dim2}x{dim2} linear matrix inequality constraints"

    model.min(x.sum() + y.sum() + X.sum() + Y.sum() + u.sum() + v.sum() + w.sum())
    model.st(x == xa, y == ya,
             X == Xa, Y == Ya,
             u == ua, v == va, w == wa)
    target = xa.sum() + ya.sum() + Xa.sum() + Ya.sum() + ua.sum() + va.sum() + wa.sum()
    _check_optimal_solution(model, target)

    expr1 = A@Y + 2.5
    target1 = A@Ya + 2.5
    _check_expr_values(expr1, target1)

    expr2 = B @ v
    target2 = B @ va
    _check_expr_values(expr2, target2)

    expr3 = u @ B
    target3 = ua @ B
    _check_expr_values(expr3, target3)

    expr4 = x @ A
    target4 = xa @ A
    _check_expr_values(expr4, target4)

    expr5 = x @ xa
    target5 = xa @ xa
    _check_expr_values(expr5, target5)

    expr6 = xa @ x
    target6 = xa @ xa
    _check_expr_values(expr6, target6)

    expr7 = A.T @ x
    target7 = A.T @ xa
    _check_expr_values(expr7, target7)

    expr8 = C @ Y
    target8 = C @ Ya
    _check_expr_values(expr8, target8)

    expr9 = w @ C.T
    target9 = wa @ C.T
    _check_expr_values(expr9, target9)

    expr10 = C @ Y[0]
    target10 = C @ Ya[0]
    _check_expr_values(expr10, target10)

    expr11 = w[0] @ C.T
    target11 = wa[0] @ C.T
    _check_expr_values(expr11, target11)

    triu_expr1 = (Xa @ X).triu()
    target_triu1 = np.triu(Xa @ Xa)
    _check_expr_values(triu_expr1, target_triu1)

    triu_expr2 = (Xa @ X).triu(1)
    target_triu2 = np.triu(Xa @ Xa, 1)
    _check_expr_values(triu_expr2, target_triu2)

    triu_expr3 = (Xa @ X).triu(-2)
    target_triu3 = np.triu(Xa @ Xa, -2)
    _check_expr_values(triu_expr3, target_triu3)

    tril_expr1 = (Xa @ X).tril()
    target_tril1 = np.tril(Xa @ Xa)
    _check_expr_values(tril_expr1, target_tril1)

    tril_expr2 = (Xa @ X).tril(1)
    target_tril2 = np.tril(Xa @ Xa, 1)
    _check_expr_values(tril_expr2, target_tril2)

    tril_expr3 = (Xa @ X).tril(-2)
    target_tril3 = np.tril(Xa @ Xa, -2)
    _check_expr_values(tril_expr3, target_tril3)

    diag_expr1 = (Xa @ X).diag()
    target_diag1 = np.diag(Xa @ Xa)
    _check_expr_values(diag_expr1, target_diag1)

    diag_expr2 = (Xa @ X).diag(fill=True)
    target_diag2 = np.diag(np.diag(Xa @ Xa))
    _check_expr_values(diag_expr2, target_diag2)

@pytest.mark.parametrize('row, col, nnz', [
    (100, 60, 25),
    (1000, 300, 65),
    (45, 200, 23),
    (230, 760, 89)
])
def test_sparse_matrix_operation(row, col, nnz):

    i = np.random.randint(row, size=nnz)
    j = np.random.randint(col, size=nnz)
    data = np.random.randn(nnz)
    As = coo_matrix((data, (i, j)), shape=(row, col))
    xv = np.random.randn(row)
    yv = np.random.randn(col)
    Xv = np.random.randn(row, col)

    model = ro.Model()
    x = model.dvar(row)
    model.min(((2*x - 1.5)@As).sum())
    model.st(x == xv)
    target = ((2*xv - 1.5)@As).sum()
    _check_optimal_solution(model, target)

    model = ro.Model()
    y = model.dvar(col)
    model.min((As@(3.2*y - 4.3)).sum())
    model.st(y == yv)
    target = (As@(3.2*yv - 4.3)).sum()
    _check_optimal_solution(model, target)

    model = ro.Model()
    X = model.dvar((row, col))
    model.min(((2*X.T - 1.5)@As).sum())
    model.st(X == Xv)
    target = ((2*Xv.T - 1.5)@As).sum()
    _check_optimal_solution(model, target)

    model = ro.Model()
    X = model.dvar((row, col))
    model.min((As@(2*X.T - 1.5)).sum())
    model.st(X == Xv)
    target = (As@(2*Xv.T - 1.5)).sum()
    _check_optimal_solution(model, target)

@pytest.mark.parametrize('shape1, shape2', [
    ((2, 3), (4, 2, 3)),
    ((8, 5), (4, 5)),
    ((4, 5), (2, 3, 4, 2)),
    ((12, 7), (1, 4, 3))
])
def test_socp(shape1, shape2):

    xv = np.random.randn(*shape1)
    yv = np.random.randn(*shape2)
    b = np.random.randn(*shape1)
    c = np.random.randn(shape1[1])
    d = np.random.randn(*shape2)

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar()
    with pytest.raises(ValueError):
        (SOCone(x[0]*2, y - 1)).format()
    model.min(y)
    model.st(SOCone(x[0], y))
    model.st(x == xv)
    target = (xv[0]**2).sum() ** 0.5
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    xpv = np.random.rand(*shape1)
    t = model.dvar(shape1[0])
    s = model.dvar(shape1[1])
    u = np.random.rand(shape1[0]) * 10
    v = np.random.rand(shape1[1]) * 10
    model.min(t.sum() + s.sum())
    model.st(x == xpv)
    for i in range(shape1[0]):
        model.st(x[i].rsocone(u[i], t[i]))
    for j in range(shape1[1]):
        model.st(x[:, j].rsocone(s[j], v[j]))
    target = ((xpv**2).sum(axis=1)/u).sum() + ((xpv**2).sum(axis=0)/v).sum()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    with pytest.raises(ValueError):
        model.max((x@c - 2.5).norm())
    with pytest.raises(ValueError):
        model.min((-2) * (x@c - 2.5).norm())
    model.min((x@c - 2.5).norm())
    model.st(x == xv)
    target = ((xv@c - 2.5)**2).sum() ** 0.5
    _check_optimal_solution(model, target)
    _check_expr_values((x@c).norm(), ((xv@c)**2).sum()**0.5, expr_type='convex')

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar(shape2)
    with pytest.raises(ValueError):
        (d*y).square() >= 1
    with pytest.raises(ValueError):
        (d*y).square().sum() >= 1
    model.min((x@c - 2.5).norm() + (d*y).square().sum())
    model.st(x == xv, y == yv)
    target = (((xv@c - 2.5))**2).sum()**0.5 + ((d*yv)**2).sum()
    _check_optimal_solution(model, target)
    _check_expr_values((x@c).square(),  (xv@c)**2, expr_type='convex')

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar(shape2)
    z = model.dvar()
    model.min(z + (d*y).sumsqr())
    model.st(z >= (b*x - 2.5).sumsqr(axis=1))
    model.st(x == xv, y == yv)
    target = ((b*xv - 2.5)**2).sum(axis=1).max() + ((d*yv)**2).sum()
    _check_optimal_solution(model, target)
    _check_expr_values((d*y).sumsqr(axis=1),  ((d*yv)**2).sum(axis=1), expr_type='convex')

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar(shape2)
    p = np.random.rand(shape1[0], shape1[0]*20)
    with pytest.raises(ValueError):
        (x@c).quad(p)
    P = p[:, :shape1[0]]
    with pytest.raises(ValueError):
        (x@c).quad(P)
    Q = p @ p.T / shape1[1] / shape1[0]
    with pytest.raises(ValueError):
        x.quad(Q)
    model.min((x@c).quad(Q) + y.sum())
    model.st(x == xv, y == yv)
    target = (xv@c)@Q@(xv@c) + yv.sum()
    _check_optimal_solution(model, target)
    _check_expr_values((x@c).quad(Q),  (xv@c)@Q@(xv@c), expr_type='convex')

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar(shape2)
    p = np.random.rand(shape1[0], shape1[0]*20)
    Q = p @ p.T / shape1[1] / shape1[0]
    model.max((x@c).quad(-Q) + y.sum())
    model.st(x == xv, y == yv)
    target = -(xv@c)@Q@(xv@c) + yv.sum()
    _check_optimal_solution(model, target)
    _check_expr_values((x@c).quad(-Q),  -(xv@c)@Q@(xv@c), expr_type='concave')


@pytest.mark.parametrize('shape1, shape2', [
    ((2, 3), (4, 2, 3)),
    ((8, 5), (4, 5)),
    ((4, 5), (2, 3, 4, 3)),
    ((13, 9), (1, 4, 3))
])
def test_ipc(shape1, shape2):

    xv = np.random.rand(*shape1)
    yv = np.random.rand(*shape2)
    # b = np.random.rand(*shape1)
    c = np.random.rand(shape1[1])
    # d = np.random.randn(*shape2)
    xbeta = np.random.randint(low=1, high=10, size=shape1[1])
    x2beta = xbeta.copy()
    x2beta[-1] = 2**np.ceil(np.log2(xbeta.sum())) - x2beta[:-1].sum()

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar()
    model.min(y)
    model.st(x == xv)
    model.st(IPCone(y, x[0], list(xbeta)))
    target = - np.prod(xv[0]**xbeta) ** (1/xbeta.sum())
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar()
    model.max(y)
    model.st(x == xv)
    model.st(IPCone(y, x[0], list(xbeta)))
    target = np.prod(xv[0]**xbeta) ** (1/xbeta.sum())
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar()
    model.min(y)
    model.st(x == xv)
    model.st(IPCone(y, x[0], list(x2beta)))
    target = - np.prod(xv[0]**x2beta) ** (1/x2beta.sum())
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar()
    model.max(y)
    model.st(x == xv)
    model.st(IPCone(y, x[0], list(x2beta)))
    target = np.prod(xv[0]**x2beta) ** (1/x2beta.sum())
    _check_optimal_solution(model, target)

    model = ro.Model()
    y = model.dvar(shape2)
    model.max(y.gmean(axis=0).sum())
    model.st(y == yv)
    target = (np.prod(yv, axis=0) ** (1/shape2[0])).sum()
    _check_optimal_solution(model, target)
    values = np.prod((2*yv + 0.12), axis=0)**(1/shape2[0])
    values = values.reshape(shape2[1:])
    _check_expr_values((2*y + 0.12).gmean(axis=0), values, expr_type='concave')

    ybeta = np.random.randint(low=1, high=10, size=shape2[0])
    model = ro.Model()
    y = model.dvar(shape2)
    model.max(y.gmean(beta=ybeta, axis=0).sum())
    model.st(y == yv)
    yvv = yv.reshape(shape2[0], -1)
    target = (np.prod(yvv ** ybeta[:, None], axis=0) ** (1/ybeta.sum())).sum()
    _check_optimal_solution(model, target)
    values = np.prod(yvv ** ybeta[:, None], axis=0)**(1/ybeta.sum())
    values = values.reshape(shape2[1:])
    _check_expr_values(y.gmean(beta=ybeta, axis=0), values, expr_type='concave')

    model = ro.Model()
    x = model.dvar(shape1)
    p = 5
    with pytest.raises(ValueError):
        model.max((x@c - 2.5).norm(p))
    with pytest.raises(ValueError):
        model.min((-2) * (x@c - 2.5).norm(p))
    model.min((x@c - 2.5).norm(p))
    model.st(x == xv)
    target = (abs(xv@c - 2.5)**p).sum() ** (1/p)
    _check_optimal_solution(model, target)
    _check_expr_values((x@c).norm(p), ((xv@c)**p).sum()**(1/p), expr_type='convex')

    model = ro.Model()
    x = model.dvar(shape1)
    p = (7, 3)
    degree = p[0] / p[1]
    with pytest.raises(ValueError):
        model.max((x@c - 2.5).norm(p))
    with pytest.raises(ValueError):
        model.min((-2) * (x@c - 2.5).norm(p))
    with pytest.raises(ValueError):
        (x@c - 2.5).norm((2, 3))
    with pytest.raises(TypeError):
        (x@c - 2.5).norm((7.0, 3.0))
    model.min((x@c - 2.5).norm(p))
    model.st(x == xv)
    target = (abs(xv@c - 2.5)**degree).sum() ** (1/degree)
    _check_optimal_solution(model, target)
    _check_expr_values((x@c).norm(p), ((xv@c)**degree).sum()**(1/degree), expr_type='convex')

    model = ro.Model()
    y = model.dvar(shape2)
    p = 4
    with pytest.raises(ValueError):
        model.max((y + 1.5).power(p))
    with pytest.raises(ValueError):
        model.min((-2) * (y + 1.5).norm(p))
    model.min((y + 1.5).power(p).sum())
    model.st(y == yv)
    target = (abs(yv + 1.5)**p).sum()
    _check_optimal_solution(model, target)
    _check_expr_values(y.power(p), yv**p, expr_type='convex')

    model = ro.Model()
    y = model.dvar(shape2)
    p, q = 4, 3
    with pytest.raises(ValueError):
        model.max((y + 1.5).power(p, q))
    with pytest.raises(ValueError):
        model.min((-2) * (y + 1.5).norm(p, q))
    model.min((y + 1.5).power(p, q).sum())
    model.st(y == yv)
    target = (abs(yv + 1.5)**(p/q)).sum()
    _check_optimal_solution(model, target)
    _check_expr_values(y.power(p, q), yv**(p/q), expr_type='convex')

    model = ro.Model()
    y = model.dvar(shape2)
    p, q = 3, 3
    with pytest.raises(ValueError):
        model.max((y + 1.5).power(p, q))
    with pytest.raises(ValueError):
        model.min((-2) * (y + 1.5).norm(p, q))
    model.min((y + 1.5).power(p, q).sum())
    model.st(y == yv)
    target = (abs(yv + 1.5)**(p/q)).sum()
    _check_optimal_solution(model, target)
    _check_expr_values(y.power(p, q), yv**(p/q), expr_type='convex')

    model = ro.Model()
    y = model.dvar(shape2)
    p, q = 3*np.ones(shape2), 2*np.ones(shape2[1:])
    q[0] = 3
    with pytest.raises(ValueError):
        model.max((y + 1.5).power(p, q))
    with pytest.raises(ValueError):
        model.min((-2) * (y + 1.5).norm(p, q))
    model.min((y + 1.5).power(p, q).sum())
    model.st(y == yv)
    target = (abs(yv + 1.5)**(p/q)).sum()
    _check_optimal_solution(model, target)
    _check_expr_values(y.power(p, q), yv**(p/q), expr_type='convex')


@pytest.mark.parametrize('size1, shape2', [
    (3, (4, 2, 3)),
    (8, (4, 5)),
    (4, (2, 3, 4, 3)),
    (13, (1, 4, 3))
])
def test_exc(size1, shape2):

    u = np.random.randn(size1)
    v = np.random.rand(size1) + 2.5
    yv = np.random.rand(*shape2)

    model = ro.Model()
    x = model.dvar((size1, 3))
    model.min(x[:, 1].sum())
    model.st(x[:, 0] == u, x[:, 2] == v)
    for i in range(size1):
        model.st(ExpoCone(x[i]))
    targets = v * np.exp(u/v)
    _check_optimal_solution(model, targets.sum())
    _check_expr_values(x[:, 1], targets, var=True)

    model = ro.Model()
    x = model.dvar((size1, 3))
    model.max(x[:, 0].sum())
    model.st(x[:, 1] == abs(u), x[:, 2] == v)
    for i in range(size1):
        model.st(ExpoCone(x[i]))
    targets = v * np.log(abs(u)/v)
    _check_optimal_solution(model, targets.sum())
    _check_expr_values(x[:, 0], targets, var=True)

    model = ro.Model()
    y = model.dvar(shape2)
    s = np.linspace(3.1, 5, shape2[-1])
    model.min((y + 3).pexp(s).sum())
    model.st(y == yv)
    targets = s * np.exp((3 + yv) / s)
    _check_optimal_solution(model, targets.sum())
    _check_expr_values((y + 3).pexp(s), targets, expr_type='convex')

    model = ro.Model()
    y = model.dvar(shape2)
    s = np.linspace(3.1, 5, shape2[-1])
    model.max(y.plog(s).sum())
    model.st(y == abs(yv))
    targets = s * np.log(abs(yv) / s)
    _check_optimal_solution(model, targets.sum())
    _check_expr_values(y.plog(s), targets, expr_type='concave')

    model = ro.Model()
    x = model.dvar(size1)
    y = model.dvar(shape2)
    pr = np.random.rand(size1)
    p = pr / pr.sum()
    with pytest.raises(ValueError):
        model.min(y.entropy())
    model.max(x.entropy())
    model.st(x == p)
    target = (- p * np.log(p)).sum()
    _check_optimal_solution(model, target)
    _check_expr_values(x.entropy(), target, expr_type='concave')

    model = ro.Model()
    x = model.dvar(size1)
    y = model.dvar(shape2)
    pr = np.random.rand(size1)
    p = pr / pr.sum()
    qr = np.random.rand(size1)
    q = qr / qr.sum()
    with pytest.raises(ValueError):
        model.max(y.kldiv(q))
    model.min(x.kldiv(q))
    model.st(x == p)
    target = (p * np.log(p/q)).sum()
    _check_optimal_solution(model, target)
    _check_expr_values(x.kldiv(q), target, expr_type='convex')

    model = ro.Model()
    y = model.dvar(shape2)
    with pytest.raises(ValueError):
        model.max(y.softplus())
    model.min(y.softplus().sum())
    model.st(y == yv)
    targets = np.log(1 + np.exp(yv))
    _check_optimal_solution(model, targets.sum())
    _check_expr_values(y.softplus(), targets, expr_type='convex')

    for p in [1.2, 4, 4.7]:
        model = ro.Model()
        x = model.dvar(size1)
        with pytest.raises(ValueError):
            model.max((x - 2.5).norm(p, method='exp'))
        with pytest.raises(ValueError):
            model.min((-2) * x.norm(p, method='exp'))
        model.min((x - 2.5).norm(p, method='exp'))
        model.st(x == u)
        target = (abs(u - 2.5)**p).sum() ** (1/p)
        _check_optimal_solution(model, target)
        _check_expr_values(x.norm(p, method='exp'), (abs(u)**p).sum()**(1/p), 
                           expr_type='convex')


@pytest.mark.parametrize('shape1, shape2', [
    ((2, 3), (4, 2, 3)),
    ((8, 5), (4, 5)),
    ((3, 4), (2, 3, 4, 3)),
    ((13, 9), (1, 4, 3)),
    ((1, 3), (2, 1, 5))
])
def test_mixed_cones(shape1, shape2):

    xv = np.random.rand(*shape1)
    yv = np.random.rand(*shape2)

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar(shape2)
    model.min(y.sumsqr() + x.exp().sum() - x[0].gmean() +
              x[-1].norm((5, 3)) + x[-1].norm(4.6, method='exp'))
    model.st(x == xv, y == yv)
    target = (yv**2).sum() + np.exp(xv).sum() - np.prod(xv[0])**(1/shape1[1])
    target += (xv[-1]**(5/3)).sum()**(3/5) + (xv[-1]**4.6).sum()**(1/4.6)
    _check_optimal_solution(model, target)

@pytest.mark.parametrize('size1, shape2', [
    (13, (4, 2, 3)),
    (18, (4, 5)),
    (17, (2, 3, 4, 3)),
    (26, (1, 4, 3))
])
def test_integer_binary(size1, shape2):

    c = np.random.rand(size1)
    d = np.random.rand(*shape2)

    model = ro.Model()
    x = model.dvar(size1, vtype='B')
    model.max(c @ x)
    model.st(x.sum() <= 10)
    cs = np.sort(c)
    target = cs[-10:].sum()
    idx = np.argsort(c)
    _check_optimal_solution(model, target, mip=True)
    _check_expr_values(x[idx[-10:]], np.ones(10), var=True)
    _check_expr_values(x[idx[:-10]], np.zeros(size1-10), var=True)
    
    model = ro.Model()
    y = model.dvar(shape2, vtype='B')
    model.max((d * y).sum())
    model.st(y.sum() <= 10)
    ds = np.sort(d, axis=None)
    target = ds[-10:].sum()
    idx = np.argsort(d, axis=None)
    _check_optimal_solution(model, target, mip=True)
    _check_expr_values(y.reshape(y.size)[idx[-10:]], np.ones(10))
    _check_expr_values(y.reshape(y.size)[idx[:-10]], np.zeros(y.size-10))
    
    model = ro.Model()
    x = model.dvar()
    y = model.dvar(vtype='I')
    model.max(3*x + 4*y)
    model.st(x*2.5 + y <= 20)
    model.st(-5*x - 3*y >= -30)
    model.st(-16 + x + 2*y <= 0)
    model.st(y.abs() <= 2)
    _check_optimal_solution(model, 22.4, mip=True)
    _check_expr_values(x, 4.8, var=True)
    _check_expr_values(y, 2, var=True)


@pytest.mark.parametrize('shape', [
    ((2,5)),
    ((10,12)),
    ((12,25)),
    ((26,39)),
])
def test_det_sumof(shape):

    A = np.random.rand(*shape)
    
    model = ro.Model()
    x = model.dvar(shape)

    with pytest.raises(ValueError):
        rso.sumof([x[0].exp(), x[1].log()])
    
    with pytest.raises(ValueError):
        rso.sumof([1, 2, 3, 4])
    
    with pytest.raises(TypeError):
        rso.sumof(np.arange(5))
    
    obj_items = [A[i, j]*x[i, j] for i in range(shape[0]) for j in range(shape[1])]
    const = np.random.rand(3)
    obj_items.extend(const.tolist())
    obj = rso.sumof(obj_items)
    model.max(obj)
    model.st(rso.sumof([x[i, j].square() 
                        for i in range(shape[0]) for j in range(shape[1])]) <= 1)
    target = (A ** 2).sum() ** 0.5 + const.sum()
    _check_optimal_solution(model, target)


@pytest.mark.parametrize('shape1, shape2, shape3, shape4', [
    ((13,), (4, 2, 3), (2, 3), (3, 2)),
    ((4, 5), (5, 2), (2, 5, 1, 3), (3, 1, 2)),
    ((2, 3, 4, 3), (17,), (4, 3), (9,)),
    ((26, 2), (1, 4, 3), (3, 4), (1, 1, 2, 1))
])
def test_det_fvec(shape1, shape2, shape3, shape4):

    xv = np.random.rand(*shape1)
    yv = np.random.rand(*shape2)
    wv = np.random.rand(*shape3)
    zv = np.random.rand(*shape4)
    cv = np.random.rand()
    
    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar(shape2)
    z = model.dvar(shape4)

    model.min(rso.fvec([x, 2*y, wv, z-1, cv*1.5]).norm())
    model.st(x == xv, y == yv, z == zv)

    vec = np.concatenate([
        xv.flatten(),
        (2*yv).flatten(),
        (wv).flatten(),
        (zv-1).flatten(),
        np.array([cv*1.5])
    ])
    target = np.linalg.norm(vec)

    _check_optimal_solution(model, target)
