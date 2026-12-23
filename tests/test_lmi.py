import numpy as np
import pytest

from rsome.demod import Model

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
    model = Model()

    x = model.var(n)
    obj = (c@x + d)
    model.min(obj)
    model.st(obj.schur(A@x + b, np.eye(n)))
    
    with pytest.raises(TypeError):
        model.st(obj.schur(A@x + b, 'Cmat'))
    with pytest.raises(TypeError):
        model.st(obj.schur('Bmat', np.eye(n)))
    with pytest.raises(ValueError):
        model.st(obj.schur(A@x + b, np.eye(n+1)))
    
    target = (A@x + b).sumsqr()
    _check_optimal_solution(model, target)

    Bv = np.random.rand(n, m)
    model = Model()
    A = model.var((n, n))
    B = model.var((n, m))
    C = np.eye(m)
    model.min(A.trace())
    model.st(A.schur(B, C))
    model.st(B == Bv)

    with pytest.raises(ValueError):
        model.st(A.schur(A[0], np.eye(n)))

    target = Bv @ Bv.T
    _check_optimal_solution(model, A.trace())
    _check_expr_values(A, target, var=True)

    model = Model()
    A = model.var(n, 'S')
    B = np.eye(n)
    vec = np.random.rand(n, n*m*5)
    C = vec@vec.T / n / m
    model.min(A.trace())
    model.st(A.schur(B, C))
    target = np.eye(n)
    _check_optimal_solution(model, A.trace())
    _check_expr_values(A@C, target)

    model = Model()
    A = model.var()
    B = 2
    C = model.var()
    D = model.var((2, 2))
    model.min(A)
    model.st(A.schur(B, C))
    model.st(C == Bv.sum())
    _check_optimal_solution(model, 4/Bv.sum())
    with pytest.raises(ValueError):
        A.schur(np.ones((2, 2)), D)
    with pytest.raises(ValueError):
        A.schur(2, D)

    
@pytest.mark.parametrize('n', [
    13, 18, 17, 26
])
def test_rootdet(n):

    vec = np.random.rand(n, 10*n)
    A = vec@vec.T

    model = Model()
    X = model.var(n, 'S')

    with pytest.raises(ValueError):
        X.exp().rootdet()

    model.max(X.rootdet())
    model.st(X == A)
    target = np.linalg.det(A)**(1/n)
    _check_optimal_solution(model, target)