from scipy.sparse import coo_matrix
import numpy as np
import pandas as pd
import pytest

from rsome.demod import Model
from rsome.demod import SOCone, IPCone, ExpoCone
from rsome import maxof, minof

from tests.check_funs import _check_optimal_solution, _check_expr_values


np.random.seed(0)
gap = 1e-4


def test_model():

    model = Model()
    x = model.var(10)
    y = model.var()
    z = model.var()
    with pytest.raises(TypeError):
        model.var((2, 3.5))
    with pytest.raises(TypeError):
        model.var(5.3)    

    assert (2 * x <= 1).__repr__() == '10 linear inequality constraints'
    assert (2 * x == 1).__repr__() == '10 linear equality constraints'

    vec = np.random.rand(10, 10)
    A = vec@vec.T

    another_model = Model()
    u = another_model.var(10)
    v = another_model.var()
    with pytest.raises(RuntimeError):
        another_model.solve()
    with pytest.raises(ValueError):
        another_model.min(x.sum())
    with pytest.raises(ValueError):
        another_model.max(x.sum())
    with pytest.raises(TypeError):
        another_model.min(u.sum() >= 0)
    with pytest.raises(TypeError):
        another_model.max(u.sum() >= 0)
    with pytest.raises(TypeError):
        another_model.min(np.array(['A']) >= 0)
    with pytest.raises(TypeError):
        another_model.max(np.array(['A']) >= 0)
    with pytest.raises(RuntimeError):
        another_model.get()

    with pytest.raises(ValueError):
        x + u
    with pytest.raises(ValueError):
        x + y + u
    with pytest.raises(TypeError):
        'A' @ x

    with pytest.raises(ValueError):
        x.exp().abs()
    with pytest.raises(ValueError):
        x.exp().entropy()
    with pytest.raises(ValueError):
        x.exp().exp()
    with pytest.raises(ValueError):
        x.exp().pexp(y)
    with pytest.raises(ValueError):
        x.exp().expcone(y, z)
    with pytest.raises(ValueError):
        x.exp().gmean()
    with pytest.raises(ValueError):
        x.exp().kldiv(np.random.rand(10))
    with pytest.raises(ValueError):
        x.exp().kldiv(np.random.rand(5, 10))
    with pytest.raises(ValueError):
        x.exp().log()
    with pytest.raises(ValueError):
        x.exp().plog(y)
    with pytest.raises(ValueError):
        x.exp().power(3)
    with pytest.raises(TypeError):
        x.power(np.linspace(1, 5, 10))
    with pytest.raises(TypeError):
        x.power(np.arange(10, 20), np.linspace(2, 10, 10))
    with pytest.raises(ValueError):
        x.power(np.arange(5, 15), np.arange(2, 22, 2))
    with pytest.raises(ValueError):
        y.exp().quad(A)
    with pytest.raises(ValueError):
        y.exp().norm()
    with pytest.raises(ValueError):
        y.norm('Euclidean')
    with pytest.raises(ValueError):
        y.norm(method='linear')
    with pytest.raises(ValueError):
        x.exp().rsocone(y, z)
    with pytest.raises(ValueError):
        x.exp().square()
    with pytest.raises(ValueError):
        x.exp().softplus()
    with pytest.raises(ValueError):
        x.exp().sumsqr()
    with pytest.raises(ValueError):
        x.exp().diag(True).rootdet()

    with pytest.raises(ValueError):
        x.trace()
    with pytest.raises(ValueError):
        x.tril()
    with pytest.raises(ValueError):
        x.triu()
    with pytest.raises(ValueError):
        x.diag()
    with pytest.raises(ValueError):
        (x + 2).to_symmat(4)
    with pytest.raises(ValueError):
        x[:9].to_symmat(4)
    with pytest.raises(ValueError):
        y.to_symmat(1)
    with pytest.raises(ValueError):
        x.to_symmat(5)

    with pytest.raises(ValueError):
        x.exp() + x.log()
    with pytest.raises(ValueError):
        np.array([-1, 1, -1]) * x[:3].log()
    with pytest.raises(ValueError):
        x.exp() == 1
    with pytest.raises(ValueError):
        x.log() == 1
    with pytest.raises(ValueError):
        x.reshape((3, 3))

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

    model = Model()
    with pytest.raises(TypeError):
        model.var(0.5)
    with pytest.raises(ValueError):
        model.var((1, 2), 'CB')
    with pytest.raises(ValueError):
        model.var((1, 2), 'BI')

    x = model.var(10)
    with pytest.raises(ValueError):
        model.min(x)
    with pytest.raises(ValueError):
        model.max(x)


@pytest.mark.parametrize('dim', [
    1, 5, 10, 17
])
def test_conic_prog(dim):

    model = Model()
    x = model.var(dim)
    y = model.var(dim)
    Z = model.var(dim, vtype='S')

    model.min(x.sumsqr() + y.exp().sum() + Z.trace())
    model.st(Z.schur(y, 1))
    model.st(y >= x)
    model.st(x == np.random.rand(dim))

    form = model.do_math()
    linear = form.linear
    nc, nb, ni = (form.vtype=='C').sum(), (form.vtype=='B').sum(), (form.vtype=='I').sum()
    nineq, neq = (form.sense==0).sum(), (form.sense==1).sum()
    nnz = linear.nnz
    num_rows, num_cols = linear.shape
    num_qc, num_ec, num_lmi = len(form.qmat), len(form.xmat), len(form.lmi)
    form_string = (
        '=============================================\n'
        f'Number of variables:           {num_cols}\n'
        f'Continuous/binaries/integers:  {nc}/{nb}/{ni}\n'
        '---------------------------------------------\n'
        f'Number of linear constraints:  {num_rows}\n'
        f'Inequalities/equalities:       {nineq}/{neq}\n'
        f'Number of coefficients:        {nnz}\n'
        '---------------------------------------------\n'
        f'Number of SOC constraints:     {num_qc}\n'
        '---------------------------------------------\n'
        f'Number of ExpCone constraints: {num_ec}\n'
        '---------------------------------------------\n'
        f'Number of PSCone constraints:  {num_lmi}\n'
        '=============================================\n'
    )
    assert form.__repr__() == form_string

    form_table = form.show()
    assert (form_table.loc['Obj', 'x1':f'x{num_cols}'].values == form.obj).all()
    assert (form_table.loc['LC1':f'LC{num_rows}', 'x1':f'x{num_cols}'].values
            == form.linear.toarray()).all()
    for i, q in enumerate(form.qmat):
        qline = np.zeros(num_cols)
        qline[q[0]], qline[q[1:]] = -1, 1
        assert (form_table.loc[f'QC{i+1}', 'x1':f'x{num_cols}'].values == qline).all()
    for i, e in enumerate(form.xmat):
        eline = np.zeros(num_cols)
        eline[e] = 1
        assert (form_table.loc[f'EC{i+1}', 'x1':f'x{num_cols}'].values == eline).all()
    for i, c in enumerate(form.lmi):
        cline = c['linear'].toarray()
        assert (form_table.loc[f'PSDC{i+1}', 'x1':f'x{num_cols}'].values == cline).all()
    assert (form_table.loc['UB', 'x1':f'x{num_cols}'].values == form.ub).all()
    assert (form_table.loc['LB', 'x1':f'x{num_cols}'].values == form.lb).all()
    assert (form_table.loc['Type', 'x1':f'x{num_cols}'].values == form.vtype).all()

    senses = np.array(['-'] + ['<=' if s == 0 else '==' for s in form.sense] + 
                      ['-']*(num_qc + num_ec) + 
                      ['>>']*sum([c['dim']**2 for c in form.lmi]) +
                      ['-']*3)
    assert (senses == form_table['Sense'].values).all()
    consts = np.array(['-'] + form.const.tolist() +
                      ['-']*(num_qc + num_ec) + 
                      np.concatenate([c['const'].flatten()
                                      for c in form.lmi]).tolist() + 
                      ['-']*3, dtype='<U32')
    assert (consts == form_table['Constant'].values.astype('<U32')).all()


def test_scalar_variable():

    model = Model()
    x = model.var()
    y = model.var()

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

    model = Model()
    x = model.var()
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
    assert (- (-2 * x).log() + a <= 0).__repr__() == f"{size} convex constraint{suffix}"
    assert (- x.exp() + a >= 0).__repr__() == f"{size} convex constraint{suffix}"


@pytest.mark.parametrize('shape1, shape2', [
    (1, 5),
    (6, 1),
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

    model = Model()
    x = model.var(shape1)
    y = model.var(shape2)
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

    suffix = '' if x.size == 1 else 's'
    assert x.format().__repr__() == f"{'x'.join([str(dim) for dim in shape1])} continuous variable{suffix}"
    suffix = '' if y.size == 1 else 's'
    assert y.format().__repr__() == f"{'x'.join([str(dim) for dim in shape3])} continuous variable{suffix}"

    expr1 = x*2 + y - np.ones(shape1)
    target1 = xv*2 + yv - np.ones(shape1)
    _check_expr_values(expr1, target1)
    assert (expr1 <= 0).format()[0].__repr__() == f"{expr1.size} linear inequality constraints"
    assert (expr1 == 1).format()[0].__repr__() == f"{expr1.size} linear equality constraints"
    assert expr1.format().linear.shape == (expr1.size, np.prod(shape1) + np.prod(shape2))
    assert (expr1.format().const == - np.ones(expr1.shape)).all()
    
    expr2 = 2.6*expr1.exp() - 3.5
    target2 = 2.6*np.exp(target1) - 3.5
    _check_expr_values(expr2, target2, expr_type='convex')
    _check_expr_values(expr2.sum(), target2.sum(), expr_type='convex')

    expr3 = 2.6*(expr1 + 10).log() - 3.5
    target3 = 2.6*np.log(target1 + 10) - 3.5
    _check_expr_values(expr3, target3, expr_type='concave')
    _check_expr_values(expr3.sum(), target3.sum(), expr_type='concave')
    
    expr4 = a*x - a*y +2.5*a
    target4 = (a*xv) - (a*yv) + 2.5*a
    _check_expr_values(expr4, target4)

    expr5 = (-a)*x.exp() - (a*y).square() - 3
    target5 = (-a)*np.exp(xv) - (a*yv)**2 - 3
    _check_expr_values(expr5, target5, expr_type='concave')

    expr6 = a*x.log() + (a*y).gmean() - 3
    target6 = a*np.log(xv) + np.prod(a*yv) ** (1/(a*yv).size) - 3
    _check_expr_values(expr6, target6, expr_type='concave')

    expr7 = expr4.T
    target7 = target4.T
    _check_expr_values(expr7, target7)

    expr8 = x.abs() + x.exp() - x.log()
    target8 = abs(xv) + np.exp(xv) - np.log(xv)
    _check_expr_values(expr8, target8, expr_type='convex')

    right = np.random.rand(x.size)
    expr9 = x.reshape((x.size,)).kldiv(right)
    left = xv.reshape((xv.size,))
    target9 = (left * np.log(left/right)).sum()
    _check_expr_values(expr9, target9, expr_type='convex')

@pytest.mark.parametrize('shape1, shape2', [
    ((2, 3), (8, 2, 3)),
    ((8, 4, 5), (4, 5)),
    ((1, 4, 5), (2, 3, 4, 5)),
    ((2, 3, 4, 5), (1, 4, 5))
])
def test_matrix_operation(shape1, shape2):

    dim1, dim2, dim3 = shape1[-2], shape2[-1], shape1[1]

    model = Model()
    x = model.var(dim1)
    y = model.var(dim2)
    X = model.var((dim1, dim1))
    Y = model.var((dim2, dim2))
    u = model.var(shape1)
    v = model.var(shape2)
    w = model.var((dim2, dim3))

    A = np.random.rand(shape1[-2], shape2[-1])
    B = np.random.rand(shape1[-1], shape2[-2])
    C = np.random.rand(*(shape1 + shape2))
    xa = np.random.rand(*(x.shape))
    ya = np.random.rand(*(y.shape))
    XX = np.random.rand(*(X.shape))
    Xa = (XX + XX.T) / 2
    Ya = np.random.rand(*(Y.shape))
    ua = np.random.rand(*(u.shape))
    va = np.random.rand(*(v.shape))
    wa = np.random.rand(*(w.shape))

    with pytest.raises(ValueError):
        u.log() @ B
    with pytest.raises(ValueError):
        A @ Y.exp()
    with pytest.raises(TypeError):
        u @ 'B'
    with pytest.raises(TypeError):
        'B' @ u
    with pytest.raises(ValueError):
        x.square() == 0
    with pytest.raises(ValueError):
        x.log() == 1
    with pytest.raises(ValueError):
        X.exp() >> 0
    with pytest.raises(ValueError):
        X.rsocone(x[0], y[0])
    with pytest.raises(ValueError):
        x[0].rsocone(X[0], y[0])
    with pytest.raises(ValueError):
        x[0].rsocone(y[0], X[0])

    assert (X >> 0).__repr__() == f"{dim1}x{dim1} linear matrix inequality constraints"
    assert (Y << 0).__repr__() == f"{dim2}x{dim2} linear matrix inequality constraints"

    model.min(x.sum() + y.sum() + X.sum() + Y.sum() +
              u.sum() + v.sum() + w.sum())
    model.st(x == xa, y == ya,
             X == Xa, Y == Ya,
             u == ua, v == va, w == wa)
    target = (xa.sum() + ya.sum() + Xa.sum() + Ya.sum() +
              ua.sum() + va.sum() + wa.sum())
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

    model = Model()
    x = model.var(row)
    model.min(((2*x - 1.5)@As).sum())
    model.st(x == xv)
    target = ((2*xv - 1.5)@As).sum()
    _check_optimal_solution(model, target)

    model = Model()
    y = model.var(col)
    model.min((As@(3.2*y - 4.3)).sum())
    model.st(y == yv)
    target = (As@(3.2*yv - 4.3)).sum()
    _check_optimal_solution(model, target)

    model = Model()
    X = model.var((row, col))
    model.min(((2*X.T - 1.5)@As).sum())
    model.st(X == Xv)
    target = ((2*Xv.T - 1.5)@As).sum()
    _check_optimal_solution(model, target)

    model = Model()
    X = model.var((row, col))
    model.min((As@(2*X.T - 1.5)).sum())
    model.st(X == Xv)
    target = (As@(2*Xv.T - 1.5)).sum()
    _check_optimal_solution(model, target)

@pytest.mark.parametrize('shape1, shape2', [
    ((2, 3), (4, 2, 3)),
    ((8, 5), (4, 5)),
    ((4, 5), (2, 3, 4, 3)),
    ((12, 7), (1, 4, 3))
])
def test_socp(shape1, shape2):

    xv = np.random.randn(*shape1)
    yv = np.random.randn(*shape2)
    b = np.random.randn(*shape1)
    c = np.random.randn(shape1[1])
    d = np.random.randn(*shape2)

    model = Model()
    x = model.var(shape1)
    y = model.var()
    with pytest.raises(ValueError):
        (SOCone(x[0]*2, y - 1)).format()
    model.min(y)
    model.st(SOCone(x[0], y))
    model.st(x == xv)
    target = (xv[0]**2).sum() ** 0.5
    _check_optimal_solution(model, target)

    model = Model()
    x = model.var(shape1)
    xpv = np.random.rand(*shape1)
    t = model.var(shape1[0])
    s = model.var(shape1[1])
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

    model = Model()
    x = model.var(shape1)
    with pytest.raises(ValueError):
        model.max((x@c - 2.5).norm())
    with pytest.raises(ValueError):
        model.min((-2) * (x@c - 2.5).norm())
    model.min((x@c - 2.5).norm())
    model.st(x == xv)
    target = ((xv@c - 2.5)**2).sum() ** 0.5
    _check_optimal_solution(model, target)
    _check_expr_values((x@c).norm(), ((xv@c)**2).sum()**0.5, expr_type='convex')
    
    model = Model()
    x = model.var(shape1)
    y = model.var(shape2)
    with pytest.raises(ValueError):
        (d*y).square() >= 1
    with pytest.raises(ValueError):
        (d*y).square().sum() >= 1
    model.min((x@c - 2.5).norm() + (d*y).square().sum())
    model.st(x == xv, y == yv)
    target = (((xv@c - 2.5))**2).sum()**0.5 + ((d*yv)**2).sum()
    _check_optimal_solution(model, target)
    _check_expr_values((x@c).square(), (xv@c)**2, expr_type='convex')

    model = Model()
    x = model.var(shape1)
    y = model.var(shape2)
    z = model.var()
    model.min(z + (d*y).sumsqr())
    model.st(z >= (b*x - 2.5).sumsqr(axis=1))
    model.st(x == xv, y == yv)
    target = ((b*xv - 2.5)**2).sum(axis=1).max() + ((d*yv)**2).sum()
    _check_optimal_solution(model, target)
    _check_expr_values((d*y).sumsqr(axis=1), ((d*yv)**2).sum(axis=1),
                       expr_type='convex')

    model = Model()
    x = model.var(shape1)
    y = model.var(shape2)
    p = np.random.rand(shape1[0], shape1[0]*20)
    with pytest.raises(ValueError):
        (x@c).quad(p)
    P = p[:, :shape1[0]]
    with pytest.raises(ValueError):
        (x@c).quad(P)
    with pytest.raises(ValueError):
        Pmat = P@P.T
        (x@c).quad(Pmat - np.diag(Pmat.diagonal()))
    Q = p @ p.T / shape1[1] / shape1[0]
    with pytest.raises(ValueError):
        x.quad(Q)
    model.min((x@c).quad(Q) + y.sum())
    model.st(x == xv, y == yv)
    target = (xv@c)@Q@(xv@c) + yv.sum()
    _check_optimal_solution(model, target)
    _check_expr_values((x@c).quad(Q), (xv@c)@Q@(xv@c), expr_type='convex')

    model = Model()
    x = model.var(shape1)
    y = model.var(shape2)
    p = np.random.rand(shape1[0], shape1[0]*20)
    Q = p @ p.T / shape1[1] / shape1[0]
    model.max((x@c).quad(-Q) + y.sum())
    model.st(x == xv, y == yv)
    target = -(xv@c)@Q@(xv@c) + yv.sum()
    _check_optimal_solution(model, target)
    _check_expr_values((x@c).quad(-Q), -(xv@c)@Q@(xv@c), expr_type='concave')


@pytest.mark.parametrize('shape1, shape2', [
    ((2, 3), (3, 2, 3)),
    ((8, 5), (4, 5)),
    ((4, 5), (2, 3, 4, 3)),
    ((13, 9), (1, 4, 3))
])
def test_ipc(shape1, shape2):

    xv = np.random.rand(*shape1)
    yv = np.random.rand(*shape2)
    b = np.random.rand(*shape1)
    c = np.random.rand(shape1[1])
    d = np.random.randn(*shape2)
    xbeta = np.random.randint(low=1, high=10, size=shape1[1])
    x2beta = xbeta.copy()
    x2beta[-1] = 2**np.ceil(np.log2(xbeta.sum())) - x2beta[:-1].sum()

    model = Model()
    x = model.var(shape1)
    y = model.var()
    model.min(y)
    model.st(x == xv)
    model.st(IPCone(y, x[0], list(xbeta)))
    target = - np.prod(xv[0]**xbeta) ** (1/xbeta.sum())
    _check_optimal_solution(model, target)

    model = Model()
    x = model.var(shape1)
    y = model.var()
    model.max(y)
    model.st(x == xv)
    model.st(IPCone(y, x[0], list(xbeta)))
    target = np.prod(xv[0]**xbeta) ** (1/xbeta.sum())
    _check_optimal_solution(model, target)

    model = Model()
    x = model.var(shape1)
    y = model.var()
    model.min(y)
    model.st(x == xv)
    model.st(IPCone(y, x[0], list(x2beta)))
    target = - np.prod(xv[0]**x2beta) ** (1/x2beta.sum())
    _check_optimal_solution(model, target)

    model = Model()
    x = model.var(shape1)
    y = model.var()
    model.max(y)
    model.st(x == xv)
    model.st(IPCone(y, x[0], list(x2beta)))
    target = np.prod(xv[0]**x2beta) ** (1/x2beta.sum())
    _check_optimal_solution(model, target)

    model = Model()
    y = model.var(shape2)
    model.max(y.gmean(axis=0).sum())
    model.st(y == yv)
    target = (np.prod(yv, axis=0) ** (1/shape2[0])).sum()
    _check_optimal_solution(model, target)
    targets = np.prod((2*yv + 0.12), axis=0)**(1/shape2[0])
    targets = targets.reshape(shape2[1:])
    _check_expr_values((2*y + 0.12).gmean(axis=0), targets,
                       expr_type='concave')

    ybeta = np.random.randint(low=1, high=10, size=shape2[0])
    model = Model()
    y = model.var(shape2)
    model.max(y.gmean(beta=ybeta, axis=0).sum())
    model.st(y == yv)
    yvv = yv.reshape(shape2[0], -1)
    target = (np.prod(yvv ** ybeta[:, None], axis=0) ** (1/ybeta.sum())).sum()
    _check_optimal_solution(model, target)
    targets = np.prod(yvv ** ybeta[:, None], axis=0)**(1/ybeta.sum())
    targets = targets.reshape(shape2[1:])
    _check_expr_values(y.gmean(beta=ybeta, axis=0), targets,
                       expr_type='concave')

    model = Model()
    x = model.var(shape1)
    p = 5
    with pytest.raises(ValueError):
        model.max((x@c - 2.5).norm(p))
    with pytest.raises(ValueError):
        model.min((-2) * (x@c - 2.5).norm(p))
    model.min((x@c - 2.5).norm(p))
    model.st(x == xv)
    target = (abs(xv@c - 2.5)**p).sum() ** (1/p)
    _check_optimal_solution(model, target)
    _check_expr_values((x@c).norm(p), ((xv@c)**p).sum()**(1/p),
                       expr_type='convex')

    model = Model()
    x = model.var(shape1)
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
    _check_expr_values((x@c).norm(p), ((xv@c)**degree).sum()**(1/degree),
                       expr_type='convex')

    model = Model()
    y = model.var(shape2)
    p = 4
    with pytest.raises(ValueError):
        model.max((y + 1.5).power(p))
    with pytest.raises(ValueError):
        model.min((-2) * (y + 1.5).norm(p))
    model.min((y + 1.5).power(p).sum())
    model.st(y == yv)
    target = (abs(yv + 1.5)**p).sum()
    _check_optimal_solution(model, target)
    _check_expr_values((y.power(p)), (yv**p), expr_type='convex')

    model = Model()
    y = model.var(shape2)
    p, q = 4, 3
    with pytest.raises(ValueError):
        model.max((y + 1.5).power(p, q))
    with pytest.raises(ValueError):
        model.min((-2) * (y + 1.5).norm(p, q))
    model.min((y + 1.5).power(p, q).sum())
    model.st(y == yv)
    target = (abs(yv + 1.5)**(p/q)).sum()
    _check_optimal_solution(model, target)
    _check_expr_values((y.power(p, q)), (yv**(p/q)), expr_type='convex')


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

    model = Model()
    x = model.var((size1, 3))
    model.min(x[:, 1].sum())
    model.st(x[:, 0] == u, x[:, 2] == v)
    for i in range(size1):
        model.st(ExpoCone(x[i]))
    targets = v * np.exp(u/v)
    _check_optimal_solution(model, targets.sum())
    _check_expr_values(x[:, 1], targets, var=True)

    model = Model()
    x = model.var((size1, 3))
    model.max(x[:, 0].sum())
    model.st(x[:, 1] == abs(u), x[:, 2] == v)
    for i in range(size1):
        model.st(ExpoCone(x[i]))
    targets = v * np.log(abs(u)/v)
    _check_optimal_solution(model, targets.sum())
    _check_expr_values(x[:, 0], targets, var=True)

    model = Model()
    y = model.var(shape2)
    s = np.linspace(3.1, 5, shape2[-1])
    model.min((y + 3).pexp(s).sum())
    model.st(y == yv)
    targets = s * np.exp((3 + yv) / s)
    _check_optimal_solution(model, targets.sum())
    _check_expr_values((y + 3).pexp(s), targets, expr_type='convex')

    model = Model()
    y = model.var(shape2)
    s = np.linspace(3.1, 5, shape2[-1])
    model.max(y.plog(s).sum())
    model.st(y == abs(yv))
    targets = s * np.log(abs(yv) / s)
    _check_optimal_solution(model, targets.sum())
    _check_expr_values(y.plog(s), targets, expr_type='concave')

    model = Model()
    x = model.var(size1)
    y = model.var(shape2)
    pr = np.random.rand(size1)
    p = pr / pr.sum()
    with pytest.raises(ValueError):
        model.min(y.entropy())
    model.max(x.entropy())
    model.st(x == p)
    target = (- p * np.log(p)).sum()
    _check_optimal_solution(model, target)
    _check_expr_values(x.entropy(), target, expr_type='concave')

    model = Model()
    x = model.var(size1)
    y = model.var(shape2)
    pr = np.random.rand(size1)
    p = pr / pr.sum()
    qr = np.random.rand(size1)
    q = qr / qr.sum()
    with pytest.raises(ValueError):
        x.kldiv(q.reshape((q.size, 1)))
    with pytest.raises(ValueError):
        model.max(y.kldiv(q))
    model.min(x.kldiv(q))
    model.st(x == p)
    target = (p * np.log(p/q)).sum()
    _check_optimal_solution(model, target)
    _check_expr_values(x.kldiv(q), target, expr_type='convex')

    model = Model()
    y = model.var(shape2)
    with pytest.raises(ValueError):
        model.max(y.softplus())
    model.min(y.softplus().sum())
    model.st(y == yv)
    targets = np.log(1 + np.exp(yv))
    _check_optimal_solution(model, targets.sum())
    _check_expr_values(y.softplus(), targets, expr_type='convex')

    for p in [1.2, 4, 4.7]:
        model = Model()
        x = model.var(size1)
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
    ((4, 5), (2, 3, 4, 3)),
    ((13, 9), (1, 4, 3)),
    ((1, 3), (2, 1, 5))
])
def test_mixed_cones(shape1, shape2):

    np.random.seed(0)

    xv = np.random.rand(*shape1)
    yv = np.random.rand(*shape2)

    model = Model()
    x = model.var(shape1)
    y = model.var(shape2)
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

    model = Model()
    x = model.var(size1, vtype='B')
    model.max(c @ x)
    model.st(x.sum() <= 10)

    cs = np.sort(c)
    target = cs[-10:].sum()
    idx = np.argsort(c)
    _check_optimal_solution(model, target, mip=True)
    _check_expr_values(x[idx[-10:]], np.ones(10), var=True)
    _check_expr_values(x[idx[:-10]], np.zeros(size1-10), var=True)

    model = Model()
    y = model.var(shape2, vtype='B')
    model.max((d * y).sum())
    model.st(y.sum() <= 10)
    ds = np.sort(d, axis=None)
    target = ds[-10:].sum()
    idx = np.argsort(d, axis=None)
    _check_optimal_solution(model, target, mip=True)
    _check_expr_values(y.reshape(y.size)[idx[-10:]], np.ones(10))
    _check_expr_values(y.reshape(y.size)[idx[:-10]], np.zeros(y.size-10))

    model = Model()
    x = model.var()
    y = model.var(vtype='I')
    z = model.var(2)
    model.max(3*x + 4*y)
    model.st(x*2.5 + y <= 20)
    model.st(-5*x - 3*y >= -30)
    model.st(-16 + x + 2*y <= 0)
    model.st(y.abs() <= 2)
    _check_optimal_solution(model, 22.4, mip=True)
    _check_expr_values(x, 4.8, var=True)
    _check_expr_values(y, 2, var=True)


@pytest.mark.parametrize('p, shape', [
    (1, (3, 4)), 
    (2, (3, 4)), 
    (4, (1, 5)),
    (10, (1, ))
])
def test_maxof(p, shape):

    a = np.random.rand(p, *shape)
    b = np.random.rand(p)
    xv = np.random.rand(*shape)
    
    model = Model()
    x = model.var(shape)
    t = model.var()

    with pytest.raises(ValueError):
        maxof(x.abs(), x[0].square(), x.sum(), 0)
    
    with pytest.raises(ValueError):
        y = Model().var()
        maxof(x.sum(), y)
    
    with pytest.raises(TypeError):
        maxof(x.sum(), 'abc')
    
    with pytest.raises(ValueError):
        maxof(1, 2, 3, 3.5, 4.2)

    obj = maxof(*[(a[i]*x).sum() + b[i] for i in range(p)])
    model.min(t)
    model.st(-t + obj <= 0, x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, targets.max())

    model = Model()
    x = model.var(shape)
    t = model.var()
    obj = minof(*[(a[i]*x).sum() + b[i] for i in range(p)])
    model.max(t)
    model.st(t - obj <= 0, x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, targets.min())


@pytest.mark.parametrize('size1, shape2', [
    (3, (4, 2, 3)),
    (8, (4, 5)),
    (4, (2, 3, 4, 3)),
    (13, (1, 4, 3))
])
def test_agg(size1, shape2):

    xv = np.random.rand(size1)
    yv = np.random.rand(*shape2)

    model = Model()
    x = model.var(size1)
    y = model.var(shape2)
    u = model.var()
    model.min(x.sum() + u)
    model.st(u >= y.cumsum())
    model.st(x == xv, y == yv)
    target = xv.sum() + yv.cumsum().max()
    _check_optimal_solution(model, target)    

    model = Model()
    x = model.var(size1)
    y = model.var(shape2)
    u = model.var()
    model.min(x.sum() + u)
    model.st(u >= y.cumsum(axis=0))
    model.st(x == xv, y == yv)
    target = xv.sum() + yv.cumsum(axis=0).max()
    _check_optimal_solution(model, target)

    model = Model()
    x = model.var(size1)
    y = model.var(shape2)
    u = model.var()
    model.min(x.sum() + u)
    model.st(u >= y.cumsum(axis=1))
    model.st(x == xv, y == yv)
    target = xv.sum() + yv.cumsum(axis=1).max()
    _check_optimal_solution(model, target)
