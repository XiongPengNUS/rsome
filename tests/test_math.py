import numpy as np
import pandas as pd
import pytest

import rsome as rso
from rsome import ro
from rsome import maxof, minof

from tests.check_funs import _check_optimal_solution, _check_expr_values


np.random.seed(0)
gap = 1e-4


@pytest.mark.parametrize('shape1, shape2', [
    ((2, 3), (8, 2, 3)),
    ((8, 4, 5), (4, 5)),
    ((1, 4, 5), (2, 3, 4, 5)),
    ((2, 3, 4, 5), (1, 4, 5))
])
def test_linear_funs(shape1, shape2):

    xv = np.random.randn(*shape1)
    yv = np.random.randn(*shape2)

    model = ro.Model()

    x = model.dvar(shape1)
    y = model.dvar(shape2)

    term1, terms2 = rso.abs(x).sum(), rso.norm(y.reshape(-1), 1)
    model.min(term1 + terms2)
    model.st(x == xv, y == yv)
    target = abs(xv).sum() + np.linalg.norm(yv.reshape(-1), 1)
    _check_optimal_solution(model, target)
    _check_expr_values(term1, abs(xv).sum(), expr_type='convex')
    _check_expr_values(terms2, abs(yv).sum(), expr_type='convex')


@pytest.mark.parametrize('dim1, dim2', [
    (1, 3),
    (3, 1),
    (8, 13),
    (10, 10)
])
def test_matrix_funs(dim1, dim2):

    xv = np.random.randn(dim1, dim1)
    yv = np.random.randn(dim2, dim2)

    model = ro.Model()

    x = model.dvar((dim1, dim1))
    y = model.dvar((dim2, dim2))

    term1 = rso.tril(x)
    term2 = rso.triu(y)
    term3 = rso.trace(x)
    model.min(rso.sum(term1) + rso.sum(term2) + term3)
    model.st(x == xv, y == yv)
    target = np.tril(xv).sum() + np.triu(yv).sum() + np.trace(xv)
    _check_optimal_solution(model, target)
    _check_expr_values(term1, np.tril(xv))
    _check_expr_values(term2, np.triu(yv))
    _check_expr_values(term3, np.trace(xv))


@pytest.mark.parametrize('shape1, shape2', [
    ((2, 3), (8, 2, 3)),
    ((8, 4, 5), (4, 5)),
    ((1, 4, 5), (2, 3, 4, 5)),
    ((3, 3, 4, 5), (1, 4, 5))
])
def test_socp_funs(shape1, shape2):

    xv = np.random.randn(*shape1)
    yv = np.random.randn(*shape2)

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar(shape2)
    term1 = rso.norm(x.reshape(-1), 2)
    term2 = rso.square(x)
    term3 = rso.power(y, 3)
    term4 = rso.sumsqr(y, axis=0)

    model.min(term1 + term2.sum() + term3.sum())
    model.st(x == xv, y == yv)
    target = (xv**2).sum()**0.5 + (xv**2).sum() + (abs(yv)**3).sum()
    _check_optimal_solution(model, target)
    _check_expr_values(term1, (xv**2).sum()**0.5, expr_type='convex')
    _check_expr_values(term2, (xv**2), expr_type='convex')
    _check_expr_values(term3, (abs(yv)**3), expr_type='convex')
    _check_expr_values(term4, (yv**2).sum(axis=0), expr_type='convex')

    dim1, dim2 = shape1[0], shape2[0]
    model = ro.Model()
    x = model.dvar(dim1)
    y = model.dvar(dim2)
    t = model.dvar()
    xv = np.random.rand(dim1)
    yv = np.random.rand(dim2)
    q = np.random.randn(dim1, dim1)
    term1 = rso.quad(x, q@q.T)
    term2 = rso.quolin(y, t)
    beta = list(range(1, dim2 + 1))
    term3 = rso.gmean(y, beta=beta)
    model.min(term1 + term2 - term3)
    model.st(x == xv, y == yv, t == 1.5)

    target = ((xv.T @ q@q.T @ xv) + (yv**2).sum()/1.5 - 
              np.prod(yv**beta)**(1/sum(beta)))
    _check_optimal_solution(model, target)


@pytest.mark.parametrize('shape1, shape2', [
    ((2, 3), (8, 2, 3)),
    ((8, 4, 5), (4, 5)),
    ((1, 4, 5), (2, 3, 4, 5)),
    ((3, 3, 4, 5), (1, 4, 5))
])
def test_exc_funs(shape1, shape2):

    xv = np.random.randn(*shape1)
    yv = np.random.rand(*shape2) + 5
    
    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar(shape2)
    term1 = rso.exp(x)
    term2 = rso.pexp(x, scale=y)
    term3 = rso.softplus(x)
    model.min(term1.sum() + term2.sum() + term3.sum())
    model.st(x == xv, y == yv)

    target = (np.exp(xv).sum() + (yv*np.exp(xv/yv)).sum() + 
              np.log(1 + np.exp(xv)).sum())
    _check_optimal_solution(model, target)
    _check_expr_values(term1, np.exp(xv), expr_type='convex')
    _check_expr_values(term2, yv*np.exp(xv/yv), expr_type='convex')
    _check_expr_values(term3, np.log(1 + np.exp(xv)), expr_type='convex')

    model = ro.Model()
    x = model.dvar(shape1)
    y = model.dvar(shape2)
    term1 = rso.log(x)
    term2 = rso.plog(x, scale=y)
    term3 = rso.entropy(y.reshape(-1))
    model.max(term1.sum() + term2.sum() + term3)
    model.st(x == abs(xv), y == yv)

    target = (np.log(abs(xv)).sum() + (yv*np.log(abs(xv) / yv)).sum() -
              (yv*np.log(yv)).sum())
    _check_optimal_solution(model, target)


@pytest.mark.parametrize('dim', [
    1, 3, 8, 12
])
def test_rootdet_funs(dim):

    vec = np.random.randn(dim, dim)
    A = vec @ vec.T

    model = ro.Model()
    X = model.dvar((dim, dim))

    obj = rso.rootdet(X)
    model.max(obj)
    model.st(X == A)

    target = np.linalg.det(A) ** (1/dim)
    _check_optimal_solution(model, target)
    _check_expr_values(obj, target, expr_type='concave')

@pytest.mark.parametrize('dim', [
    1, 3, 8, 12
])
def test_cone_funs(dim):

    xv = np.random.rand(dim)
    yv = np.random.rand(1)

    model = ro.Model()
    x = model.dvar(dim)
    y = model.dvar()
    t = model.dvar()
    s = model.dvar()
    v = model.dvar()

    model.min(t + s + v)
    model.st(rso.rsocone(x, y, t), rso.expcone(y, s, 1), rso.expcone(1, v, y+1))
    model.st(x == xv, y == yv)

    target = (xv**2).sum()/yv + np.exp(yv) + (yv+1)*np.exp(1/(yv+1))
    _check_optimal_solution(model, target)



@pytest.mark.parametrize('size1, shape2', [
    (3, (4, 2, 3)),
    (8, (4, 5)),
    (4, (2, 3, 4, 3)),
    (13, (1, 4, 3))
])
def test_agg_funs(size1, shape2):

    xv = np.random.rand(size1)
    yv = np.random.rand(*shape2)

    model = ro.Model()
    x = model.dvar(size1)
    y = model.dvar(shape2)
    u = model.dvar()

    model.min(rso.sum(x) + u)
    model.st(u >= rso.cumsum(y))
    model.st(x == xv, y == yv)
    target = xv.sum() + yv.cumsum().max()
    _check_optimal_solution(model, target)    

    model = ro.Model()
    x = model.dvar(size1)
    y = model.dvar(shape2)
    u = model.dvar()
    model.min(rso.sum(x) + u)
    model.st(u >= rso.cumsum(y, axis=0))
    model.st(x == xv, y == yv)
    target = xv.sum() + yv.cumsum(axis=0).max()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(size1)
    y = model.dvar(shape2)
    u = model.dvar()
    model.min(rso.sum(x) + u)
    model.st(u >= rso.cumsum(y, axis=1))
    model.st(x == xv, y == yv)
    target = xv.sum() + yv.cumsum(axis=1).max()
    _check_optimal_solution(model, target)
