from scipy.sparse import coo_matrix
import numpy as np
import pytest

from rsome import ro
from rsome import maxof, minof
import rsome as rso

from tests.check_funs import _check_optimal_solution


np.random.seed(0)
gap = 1e-4

def test_scalar_operation():

    c = np.random.randn()

    model = ro.Model()
    x = model.dvar()
    z = model.rvar()
    obj = (2.3*x-3.4)*z
    model.minmax(obj, forall=(z.abs() <= 1.5))
    model.st(x == c)
    target = abs(2.3*c-3.4)*1.5
    _check_optimal_solution(model, target)
    assert obj.__repr__() == 'a biaffine expression'
    assert (obj <= 0).__repr__() == '1 robust constraint'
    assert (2*x <= 1).__repr__() == '1 linear inequality constraint'

    model = ro.Model()
    x = model.dvar()
    z = model.rvar()
    obj = (2.3*x-3.4)*z
    model.maxmin(obj, forall=(z.abs() <= 1.5))
    model.st(x == c)
    target = - abs(2.3*c-3.4)*1.5
    _check_optimal_solution(model, target)
    assert obj.__repr__() == 'a biaffine expression'
    assert (obj <= 0).__repr__() == '1 robust constraint'
    assert (2*x <= 1).__repr__() == '1 linear inequality constraint'

    m = 5
    c = np.random.randn(m)
    d = np.random.randn(m)

    model = ro.Model()
    x = model.dvar(m)
    a = model.dvar(m)
    z = model.rvar()
    model.min(a.sum())
    for i in range(m):
        model.st(a[i] >= (2.3*x[i]-3.4)*z, forall=(z==d[i]))
    model.st(x == c)
    target = ((2.3*c-3.4)*d).sum()
    _check_optimal_solution(model, target)

    m = 5
    c = np.random.randn()
    d = np.random.randn(m)

    model = ro.Model()
    x = model.dvar()
    a = model.dvar(m)
    z = model.rvar(m)
    model.max(a.sum())
    for i in range(m):
        model.st(a[i] <= (2.3*x-3.4)*z[i], forall=(z[i]==d[i]))
    model.st(x == c)
    target = ((2.3*c-3.4)*d).sum()
    _check_optimal_solution(model, target)


@pytest.mark.parametrize('dim', [
    (1,), (6,), (12,), (100,)
])
def test_1darray_operation(dim):

    xv = np.random.randn(*dim)
    zv = np.random.randn(*dim)

    model = ro.Model()
    x = model.dvar(dim)
    z = model.rvar(dim)
    obj = (2.1*x - 0.5)@z
    model.st(x == xv)
    with pytest.raises(RuntimeError):
        model.min(obj)
    with pytest.raises(RuntimeError):
        model.max(obj)
    with pytest.raises(RuntimeError):
        (obj >= 0).forall(z == 0).forall(z == 1)
    with pytest.raises(TypeError):
        (obj >= 0).forall('z == 0')
    with pytest.raises(TypeError):
        obj * 'abc'

    model = ro.Model()
    x = model.dvar(dim)
    z = model.rvar(dim)
    with pytest.raises(ValueError):
        (obj >= 0).forall(z == 0)
    model.min(x.sum())
    model.st(2.5 * (z + x) == xv)
    with pytest.raises(RuntimeError):
        model.solve()

    model = ro.Model()
    x = model.dvar(dim)
    z = model.rvar(dim)
    obj = (2.1*x - 0.5)@z
    model.minmax(obj, forall=(1 >= (z-zv).norm(1)))
    model.st(x == xv)
    target = (2.1*xv - 0.5)@zv + np.linalg.norm(2.1*xv - 0.5, np.inf)
    _check_optimal_solution(model, target)
    assert obj.__repr__() == 'a biaffine expression'

    model = ro.Model()
    x = model.dvar(dim)
    z = model.rvar(dim)
    obj = (2.1*x - 0.5)@z
    model.minmax(obj, forall=(1 >= (z-zv).norm('inf')))
    model.st(x == xv)
    target = (2.1*xv - 0.5)@zv + np.linalg.norm(2.1*xv - 0.5, 1)
    _check_optimal_solution(model, target)
    assert obj.__repr__() == 'a biaffine expression'
    
    model = ro.Model()
    x = model.dvar(dim)
    z = model.rvar(dim)
    obj = (2.1*x - 0.5)@z
    model.minmax(obj, forall=(1 >= (z-zv).norm()))
    model.st(x == xv)
    target = (2.1*xv - 0.5)@zv + np.linalg.norm(2.1*xv - 0.5)
    _check_optimal_solution(model, target)
    assert obj.__repr__() == 'a biaffine expression'

    model = ro.Model()
    x = model.dvar(dim)
    z = model.rvar(dim)
    obj = z@(2.1*x - 0.5)
    model.minmax(obj, forall=((z-zv).norm() <= 1))
    model.st(x == xv)
    target = (2.1*xv - 0.5)@zv + np.linalg.norm(2.1*xv - 0.5)
    _check_optimal_solution(model, target)
    assert obj.__repr__() == 'a biaffine expression'

    model = ro.Model()
    x = model.dvar(dim)
    z = model.rvar(dim)
    obj = (z*(2.1*x - 0.5)).sum()
    model.minmax(obj, forall=((z-zv).norm() <= 1))
    model.st(x == xv)
    target = (2.1*xv - 0.5)@zv + np.linalg.norm(2.1*xv - 0.5)
    _check_optimal_solution(model, target)
    assert obj.__repr__() == 'a biaffine expression'

    model = ro.Model()
    x = model.dvar(dim[0])
    a = model.dvar(dim[0])
    z = model.rvar(dim[0])
    model.min(a.sum())
    model.st(x == xv)
    for i in range(dim[0]):
        model.st((a[i] >= (2.1*x[i] - 0.5)*z[i]).forall((z[i] - zv[i]).abs() <= 0.02))
    target = (2.1*xv - 0.5)@zv + abs(2.1*xv - 0.5).sum()*0.02
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(dim[0])
    a = model.dvar(dim[0])
    z = model.rvar(dim[0])
    model.min(a.sum())
    model.st(x == xv)
    for i in range(dim[0]):
        model.st((a[i] >= ((2.1*x - 0.5)*z[i]).sum()).forall((z[i] - zv[i]).abs() <= 0.02))
    target = ((2.1*xv - 0.5).sum() * zv).sum() + abs((2.1*xv - 0.5).sum())*0.02*dim[0]
    _check_optimal_solution(model, target)


@pytest.mark.parametrize('shape1, shape2', [
    ((4, 5), (5, 4)),
    ((10, 3), (3, 10)),
    ((9, 6), (6, 9)),
    ((12, 1), (1, 12)),
    ((1, 15), (15, 1)),
    ((1, 1), (1, 1))
])
def test_2darray_operation(shape1, shape2):

    xv = np.random.randn(*shape1)
    zv = np.random.randn(*shape2)

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)

    suffix = "" if x.size == 1 else "s"
    target_string = f'{"x".join([str(dim) for dim in shape1])} biaffine expression{suffix}'
    assert (x*z.T).__repr__() == target_string
    model.minmax((x*z.T).sum(), forall=((z - zv).abs() <= 0.01))
    model.st(x == xv)
    target = (xv*zv.T).sum() + abs(xv).sum()*0.01
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    a = model.dvar(shape1[0])
    z = model.rvar(shape2[0])
    model.min(a.sum())
    model.st(x == xv)
    for i in range(shape1[0]):
        model.st(a[i] >= (x + z).sum(), forall=(z == zv[:, i]))
    target = sum([(xv + zv[:, i]).sum() for i in range(shape1[0])])
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.minmax((x*z.T + 2*z.T).sum(), forall=((z - zv).abs() <= 0.01))
    model.st(x == xv)
    target = ((xv + 2)*zv.T).sum() + abs(xv + 2).sum()*0.01
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.minmax((x@z - 1).sum(), forall=((z - zv).abs() <= 0.01))
    model.st(x == xv)
    
    verify = ro.Model()
    z = verify.dvar(shape2)
    verify.max((xv@z - 1).sum())
    verify.st((z - zv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.minmax((z@x - 1).sum(), forall=((z - zv).abs() <= 0.01))
    model.st(x == xv)

    verify = ro.Model()
    z = verify.dvar(shape2)
    verify.max((z@xv - 1).sum())
    verify.st((z - zv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    a = model.dvar(shape2[1])
    z = model.rvar(shape2)
    model.min(a.sum())
    model.st(x == xv)
    expr = x@z
    for i in range(shape2[1]):
        model.st(a[i] >= expr[:, i].sum(), forall=(z[:, i].norm() <= 0.1))
    target = 0.1 * sum([np.linalg.norm(xv.sum(axis=0))
                        for i in range(shape2[1])])
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    a = model.dvar(shape2[1])
    z = model.rvar(shape2)
    model.min(a.sum())
    model.st(x == xv)
    expr = x@z
    for i in range(shape2[1]):
        model.st(a[i] >= expr[:, i].sum(),
                 forall=((z[:, i] - zv[:, i]).norm() <= 0.1))
    target = 0.1 * sum([np.linalg.norm(xv.sum(axis=0))
                        for i in range(shape2[1])]) + (xv@zv).sum()
    _check_optimal_solution(model, target)

    nnz = shape1[0]
    i = np.random.randint(shape1[0]*10, size=nnz)
    j = np.random.randint(shape1[0], size=nnz)
    data = np.random.randn(nnz)
    As = coo_matrix((data, (i, j)), shape=(shape1[0]*10, shape1[0]))

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.minmax((As.toarray() @ (x@z)).sum(), forall=((z - zv).abs() <= 0.01))
    model.st(x == xv)

    verify = ro.Model()
    z = verify.dvar(shape2)
    verify.max((As @ (xv@z)).sum())
    verify.st((z - zv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.minmax((As @ (x@z)).sum(), forall=((z - zv).abs() <= 0.01))
    model.st(x == xv)
    _check_optimal_solution(model, target)

    nnz = shape2[1]
    i = np.random.randint(shape2[1], size=nnz)
    j = np.random.randint(shape2[1]*10, size=nnz)
    data = np.random.randn(nnz)
    Bs = coo_matrix((data, (i, j)), shape=(shape2[1], shape2[1]*10))

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.minmax(((x@z) @ Bs.toarray()).sum(), forall=((z - zv).abs() <= 0.01))
    model.st(x == xv)

    verify = ro.Model()
    z = verify.dvar(shape2)
    verify.max(((xv@z) @ Bs).sum())
    verify.st((z - zv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.minmax(((x@z) @ Bs).sum(), forall=((z - zv).abs() <= 0.01))
    model.st(x == xv)
    _check_optimal_solution(model, target)

    Cs = np.random.randn(shape1[0], shape2[1])

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.minmax(((x@z) * Cs).sum(), forall=((z - zv).abs() <= 0.01))
    model.st(x == xv)

    verify = ro.Model()
    z = verify.dvar(shape2)
    verify.max(((xv@z) * Cs).sum())
    verify.st((z - zv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    Xs = np.random.randn(*shape1)
    model = ro.Model()
    x = model.dvar(shape1)
    a = model.dvar((shape1[0], shape2[1]))
    z = model.rvar(shape2)
    model.minmax(a.sum(), forall=((z - zv).abs() <= 0.01))
    model.st(a == x@z - Xs@z)
    _check_optimal_solution(model, 0)
    assert abs(x.get() - Xs).max() < gap


@pytest.mark.parametrize('shape1, shape2', [
    ((1, 4, 5), (5, 4)),
    ((2, 10, 3), (3, 10)),
    ((3, 1, 9, 6), (6, 9)),
    ((2, 4, 12, 1), (1, 12)),
    ((1, 1, 15), (15, 1)),
    ((3, 1, 1), (1, 1))
])
def test_nd2d_operation(shape1, shape2):

    xv = np.random.randn(*shape1)
    zv = np.random.randn(*shape2)
    cs = np.random.randn(shape2[-1])
    ds = np.random.randn(shape1[-2])

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.maxmin(((x@z)@cs).sum(), forall=((z-zv).abs() <= 0.01))
    model.st(x == xv)

    verify = ro.Model()
    z = verify.dvar(shape2)
    verify.min(((xv@z)@cs).sum())
    verify.st((z - zv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.maxmin((ds@(x@z)).sum(), forall=((z-zv).abs() <= 0.01))
    model.st(x == xv)

    verify = ro.Model()
    z = verify.dvar(shape2)
    verify.min((ds@(xv@z)).sum())
    verify.st((z - zv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.maxmin(((x@z)*cs).sum(), forall=((z-zv).abs() <= 0.01))
    model.st(x == xv)

    verify = ro.Model()
    z = verify.dvar(shape2)
    verify.min(((xv@z)*cs).sum())
    verify.st((z - zv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.maxmin((ds[:, None]*(x@z)).sum(), forall=((z-zv).abs() <= 0.01))
    model.st(x == xv)

    verify = ro.Model()
    z = verify.dvar(shape2)
    verify.min((ds[:, None]*(xv@z)).sum())
    verify.st((z - zv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.rvar(shape1)
    z = model.dvar(shape2)
    model.maxmin(((x@z)@cs).sum(), forall=((x-xv).abs() <= 0.01))
    model.st(z == zv)

    verify = ro.Model()
    x = verify.dvar(shape1)
    verify.min(((x@zv)@cs).sum())
    verify.st((x - xv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.rvar(shape1)
    z = model.dvar(shape2)
    model.maxmin((ds@(x@z)).sum(), forall=((x-xv).abs() <= 0.01))
    model.st(z == zv)

    verify = ro.Model()
    x = verify.dvar(shape1)
    verify.min((ds@(x@zv)).sum())
    verify.st((x - xv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)


@pytest.mark.parametrize('shape1, shape2', [
    ((1, 4, 5), (3, 6)),
    ((2, 9, 3), (2, 5)),
    ((3, 1, 2, 5), (4, 3)),
    ((2, 4, 8, 1), (1, 2)),
    ((1, 1, 8), (7, 1)),
    ((2, 1, 1), (1, 1)),
    ((1, 1, 1), (1, 1))
])
def test_adapt(shape1, shape2):

    zv = np.random.randn(*shape2)
    comb_shape = shape1 + shape2
    xv = np.random.randn(*comb_shape)

    model = ro.Model()
    y = model.dvar(shape1)
    a = model.dvar(shape1)
    z = model.rvar(shape2)
    u = model.rvar()
    v = model.rvar(shape1[-1])
    w = model.rvar(shape1[0])

    with pytest.raises(TypeError):
        y + u + y.square()
    with pytest.raises(ValueError):
        u + y.square()
    y.adapt(u)
    with pytest.raises(ValueError):
        y + u.square()
    with pytest.raises(ValueError):
        y.adapt(2.3*z + 2)
    with pytest.raises(ValueError):
        y.adapt(ro.Model().rvar())
    with pytest.raises(ValueError):
        model.st(y <= 1, forall=(a == 1))
    with pytest.raises(AttributeError):
        model.st(y <= 1, forall=(0))
    with pytest.raises(AttributeError):
        model.st(y <= 1, forall=('z <= 10'))
    with pytest.raises(ValueError):
        y * u
    with pytest.raises(ValueError):
        y @ v
    with pytest.raises(ValueError):
        w @ y

    model = ro.Model()
    y = model.dvar(shape1)
    a = model.dvar(shape1)
    z = model.rvar(shape2)
    y.adapt(z)

    model.minmax(a.sum(), (z-zv).abs() <= 1)
    axis = tuple(range(len(comb_shape)))[-2:]
    model.st(a == y - (xv*z).sum(axis=axis))
    model.st(0 >= 1 + (-a))
    model.solve()

    assert abs(y.get() - 1).max() < gap
    assert abs(y.get(z) - xv).max() < gap

    with pytest.raises(RuntimeError):
        model.st(a >= 0)


@pytest.mark.parametrize('shape1, shape2', [
    ((7, 5), (5, 7)),
    ((9, 3), (3, 9)),
    ((6, 5), (5, 6)),
    ((8, 2), (2, 8))
])
def test_item_adapt(shape1, shape2):

    zv = np.random.randn(*shape2)
    c = np.random.randn(shape1[0])

    model = ro.Model()
    y = model.dvar(shape1)
    z = model.rvar(shape2)
    for i in range(shape1[0]):
        y[i].adapt(z[:, i])

    model.minmax(0, (z-zv).abs() <= 1)
    for i in range(shape1[0]):
        model.st(y[i] == c[i]*z[:, i])
    model.solve()

    with pytest.raises(ValueError):
        y.get(y[0])
    with pytest.raises(ValueError):
        y.get(1.5)
    with pytest.raises(ValueError):
        y.get('z')
    with pytest.raises(ValueError):
        y.get(z * 2.4 - 5)

    for i in range(shape1[0]):
        target = np.diag(np.ones(shape1[1])*c[i])
        assert abs(y[i].get(z)[:, :, i] - target).max() < gap


@pytest.mark.parametrize('shape', [
    (2, 5),
    (4, 3),
    (6, 4),
    (10, 10),
])
def test_biaffine_operations(shape):

    xv = np.random.randn(*shape)
    zv = np.random.randn(*shape)
    size = np.prod(shape, dtype=np.int64)

    model = ro.Model()
    x = model.dvar(shape)
    a = model.dvar(2)
    z = model.rvar(shape)

    model.minmax(a.sum(), forall=(z == zv))
    model.st(x == xv)
    expr = (x*z).reshape((2, size//2)).sum(axis=1)
    model.st(a >= expr)
    target = (xv*zv).reshape((2, size//2)).sum()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape)
    a = model.dvar(2)
    z = model.rvar(shape)
    model.maxmin(a.sum(), forall=(z == zv))
    model.st(x == xv)
    expr = (x*z).reshape((2, size//2)).sum(axis=1)
    model.st(a <= expr)
    target = (xv*zv).reshape((2, size//2)).sum()
    _check_optimal_solution(model, target)


@pytest.mark.parametrize('dim', [
    3, 5, 10, 16
])
def test_ro_diag_tri(dim):

    xv = np.random.randn(dim, dim)
    zv = np.random.randn(dim, dim)

    model = ro.Model()
    x = model.dvar((dim, dim))
    z = model.rvar((dim, dim))
    expr = x * z
    model.maxmin(expr.sum() + expr.diag(True).sum(), forall=(z == zv))
    model.st(x == xv)
    expr_value = xv * zv
    target = expr_value.sum() + np.diag(expr_value).sum()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar((dim, dim))
    z = model.rvar((dim, dim))
    expr = x * z
    model.maxmin(expr.sum() + expr.triu().sum() + expr.tril().sum(), forall=(z == zv))
    model.st(x == xv)
    expr_value = xv * zv
    target = expr_value.sum() + np.triu(expr_value).sum() + np.tril(expr_value).sum()
    _check_optimal_solution(model, target)


@pytest.mark.parametrize('shape', [
    (2, 5),
    (4, 3),
    (2, 1, 5),
    (2, 2),
    (3, 1),
    (3, 2, 1),
    (2, 1, 3, 2)
])
def test_mixed_cone_uncertainty(shape):

    xv = np.random.randn(*shape)
    yv = np.random.randn(*shape)
    zv = np.random.randn(shape[-1])
    uv = np.random.randn(shape[-1])

    model = ro.Model()
    x = model.dvar(shape)
    y = model.dvar(shape)
    z = model.rvar(shape[-1])
    u = model.rvar(shape[-1])
    uset = ((z-zv).norm(3) <= 0.1, (u-uv).norm(2.3, method='exp') <= 0.1)
    model.minmax((x@z).sum() + (y@u).sum(), forall=uset)
    model.st(x == xv, y == yv)

    verify = ro.Model()
    z = verify.dvar(shape[-1])
    u = verify.dvar(shape[-1])
    verify.max((xv@z).sum() + (yv@u).sum())
    verify.st((z-zv).norm(3) <= 0.1,
              (u-uv).norm(2.3, method='exp') <= 0.1)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)


@pytest.mark.parametrize('size', [
    20, 120, 300, 2400,
])
def test_ro_sumof(size):

    c = np.random.rand(size)
    
    model = ro.Model()
    x = model.dvar(size)
    z = model.rvar(size)

    with pytest.raises(ValueError):
        rso.sumof([x[0]*z[0], x[1].log()])

    obj_items = [x[i]*z[i] for i in range(size)]
    const = np.random.rand(3)
    obj_items.extend(const.tolist())
    obj = rso.sumof(obj_items)
    model.maxmin(obj, forall=(z.norm(1) <= 1))
    model.st(x == c)

    target = -abs(c).max() + const.sum()
    _check_optimal_solution(model, target)
    assert abs(obj.get() - const.sum()).max() <= gap
    assert abs(obj.get(z) - c).max() <= gap

    
    b = np.random.rand(size)
    model = ro.Model()
    y = model.dvar(size)
    z = model.rvar(size)

    with pytest.raises(ValueError):
        rso.sumof([z[0], y[0], y[1].log()])
    
    with pytest.raises(ValueError):
        rso.sumof([x[0], y[1]])
    
    with pytest.raises(ValueError):
        rso.sumof([z[0], x[1]])
    
    with pytest.raises(ValueError):
        rso.sumof([z[0].square(), x[1]])
    
    with pytest.raises(ValueError):
        rso.sumof([z[0], x[1].log()])
    
    obj_items = [1.5*z[i] for i in range(size)] + [2*y[i] for i in range(size)] + b.tolist()
    obj = rso.sumof(obj_items)
    model.maxmin(obj, forall=(z == c))
    model.st(y == b)
    target = (1.5*c).sum() + (2*b).sum() + b.sum()
    _check_optimal_solution(model, target)


@pytest.mark.parametrize('p, shape', [
    (1, (3, 4)), 
    (2, (3, 4)), 
    (4, (1, 5)),
    (10, (1, ))
])
def test_ro_maxof(p, shape):

    a = np.random.rand(p, *shape)
    b = np.random.rand(p)
    xv = np.random.rand(*shape)
    
    model = ro.Model()
    x = model.dvar(shape)

    with pytest.raises(ValueError):
        maxof(x.abs(), x[0].square(), x.sum(), 0)
    
    with pytest.raises(ValueError):
        y = ro.Model().dvar()
        maxof(x.sum(), y)
    
    with pytest.raises(TypeError):
        maxof(x.sum(), 'abc')
    
    with pytest.raises(ValueError):
        maxof(1, 2, 3, 3.5, 4.2)
    
    with pytest.raises(TypeError):
        maxof(x.sum(), 2*x.sum() - 1) + maxof(x.sum(), 3*x.sum() - 2)
    
    with pytest.raises(TypeError):
        maxof(x.sum(), 2*x.sum() - 1) + minof(x.sum(), 3*x.sum() - 2)
    
    with pytest.raises(ValueError):
        maxof(x.sum(), 2*x.sum() - 1) + x.sumsqr()
    
    with pytest.raises(ValueError):
        maxof(x.sum(), 2*x.sum() - 1) * np.ones((p,) + shape)
    
    with pytest.raises(ValueError):
        np.ones((p,) + shape) * maxof(x.sum(), 2*x.sum() - 1)
    
    with pytest.raises(TypeError):
        x * maxof(x.sum(), 2*x.sum() - 1)
    
    with pytest.raises(TypeError):
        maxof(x.sum(), 2*x.sum() - 1) * x
        
    with pytest.raises(TypeError):
        maxof(x.sum(), 2*x.sum() - 1) @ x
    
    with pytest.raises(TypeError):
        x @ maxof(x.sum(), 2*x.sum() - 1)
    
    with pytest.raises(TypeError):
        maxof(x.sum(), 2*x.sum() - 1) == 0
    
    with pytest.raises(TypeError):
        minof(x.sum(), 2*x.sum() - 1) == 0
    
    with pytest.raises(ValueError):
        maxof(x.sum(), 2*x.sum() - 1) >= 0
    
    with pytest.raises(ValueError):
        minof(x.sum(), 2*x.sum() - 1) <= 0
    
    with pytest.raises(ValueError):
        - maxof(x.sum(), 2*x.sum() - 1) <= 0
    
    with pytest.raises(ValueError):
        - minof(x.sum(), 2*x.sum() - 1) >= 0

    obj = maxof(*[(a[i]*x).sum() + b[i] for i in range(p)])
    obj_string = (
        f"the maximum of {p} piecewise affine expression"
        f"{'' if p == 1 else 's'}"
    )
    assert obj.__repr__() == obj_string
    model.min(obj)
    model.st(x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, targets.max())

    model = ro.Model()
    x = model.dvar(shape)
    obj = maxof(*[(a[i]*x).sum() + b[i] for i in range(p)])
    vec = x.reshape(-1)
    zero_term = maxof(*(vec[i] for i in range(x.size))) *0
    model.min(obj + zero_term)
    model.st(x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, targets.max())

    model = ro.Model()
    x = model.dvar(shape)
    obj = minof(*[(a[i]*x).sum() + b[i] for i in range(p)])
    obj_string = (
        f"the minimum of {p} piecewise affine expression"
        f"{'' if p == 1 else 's'}"
    )
    assert obj.__repr__() == obj_string
    model.max(obj)
    model.st(x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, targets.min())

    model = ro.Model()
    x = model.dvar(shape)
    z = model.rvar(p)
    obj = maxof(*[(a[i]*x).sum() + z[i] for i in range(p)])
    obj_string = (
        f"the maximum of {p} piecewise biaffine expression"
        f"{'' if p == 1 else 's'}"
    )
    assert obj.__repr__() == obj_string
    model.minmax(obj, forall=(z == b))
    model.st(x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, targets.max())

    model = ro.Model()
    x = model.dvar(shape)
    z = model.rvar(p)
    obj = minof(*[(a[i]*x).sum() + z[i] for i in range(p)])
    obj_string = (
        f"the minimum of {p} piecewise biaffine expression"
        f"{'' if p == 1 else 's'}"
    )
    assert obj.__repr__() == obj_string
    model.minmax(-obj, forall=(z == b))
    model.st(x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, -targets.min())

    model = ro.Model()
    x = model.dvar(shape)
    z = model.rvar(a.shape)
    obj = maxof(*[(z[i]*x).sum() + b[i] for i in range(p)])
    obj_string = (
        f"the maximum of {p} piecewise biaffine expression"
        f"{'' if p == 1 else 's'}"
    )
    assert obj.__repr__() == obj_string
    model.minmax(obj, forall=(z == a))
    model.st(x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, targets.max())

    model = ro.Model()
    x = model.dvar(shape)
    z = model.rvar(a.shape)
    obj = minof(*[(z[i]*x).sum() + b[i] for i in range(p)])
    obj_string = (
        f"the minimum of {p} piecewise biaffine expression"
        f"{'' if p == 1 else 's'}"
    )
    assert obj.__repr__() == obj_string
    model.minmax(-obj, forall=(z == a))
    model.st(x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, -targets.min())


@pytest.mark.parametrize('shape', [
    (3, 4), 
    (2, 3, 4), 
    (4, 1, 5, 2),
    (10, 1)
])
def test_ro_cumsum(shape):

    xv = np.random.rand(*shape)
    zv = np.random.rand(*shape)

    model = ro.Model()
    x = model.dvar(shape)
    z = model.rvar(shape)
    obj = (x.reshape(-1) * z.cumsum()).sum()
    model.minmax(obj, forall=(z == zv))
    model.st(x == xv)
    target = (xv.flatten()*zv.cumsum()).sum()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape)
    z = model.rvar(shape)
    obj = (x * z.cumsum(axis=0)).sum()
    model.minmax(obj, forall=(z == zv))
    model.st(x == xv)
    target = (xv * zv.cumsum(axis=0)).sum()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape)
    z = model.rvar(shape)
    obj = (x * z.cumsum(axis=1)).sum()
    model.minmax(obj, forall=(z == zv))
    model.st(x == xv)
    target = (xv * zv.cumsum(axis=1)).sum()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape)
    z = model.rvar(shape)
    obj = (x * z.cumsum(axis=-1)).sum()
    model.minmax(obj, forall=(z == zv))
    model.st(x == xv)
    target = (xv * zv.cumsum(axis=-1)).sum()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape)
    z = model.rvar(shape)
    obj = (x * z).cumsum().sum()
    model.minmax(obj, forall=(z == zv))
    model.st(x == xv)
    target = (xv * zv).cumsum().sum()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape)
    z = model.rvar(shape)
    obj = (x * z).cumsum(axis=0).sum()
    model.minmax(obj, forall=(z == zv))
    model.st(x == xv)
    target = (xv * zv).cumsum(axis=0).sum()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape)
    z = model.rvar(shape)
    obj = (x * z).cumsum(axis=1).sum()
    model.minmax(obj, forall=(z == zv))
    model.st(x == xv)
    target = (xv * zv).cumsum(axis=1).sum()
    _check_optimal_solution(model, target)

    model = ro.Model()
    x = model.dvar(shape)
    z = model.rvar(shape)
    obj = (x * z).cumsum(axis=-1).sum()
    model.minmax(obj, forall=(z == zv))
    model.st(x == xv)
    target = (xv * zv).cumsum(axis=-1).sum()
    _check_optimal_solution(model, target)



@pytest.mark.parametrize('shape', [
    (3, 4), 
    (2, 3, 4), 
    (4, 1, 5, 2),
    (10, 1),
    (1, 2, 3)
])
def test_ro_ldr_analysis(shape):

    zv = np.random.rand(*shape)
    uv = np.random.rand(shape[0])
    av = np.random.rand(*(shape + shape))
    bv = np.random.rand(*(shape + (shape[0],)))
    cv = np.random.rand(*shape)

    model = ro.Model()
    x = model.dvar(shape)
    y = model.dvar(shape, vtype='I')
    z = model.rvar(shape)
    u = model.rvar(shape[0])
    x.adapt(z, u)

    with pytest.raises(ValueError):
        y.adapt(z)

    model.minmax(0, forall=((z - zv).abs() <= 0.05, (u - uv).abs() <= 0.05))
    axis = len(shape) + np.arange(len(shape), dtype=np.intp)
    model.st(x == (av * z).sum(axis=tuple(axis)) + (bv * u).sum(axis=-1) + cv)

    model.solve()

    with pytest.raises(RuntimeError):
        x(z <= zv+0.05, u == uv)
    with pytest.raises(RuntimeError):
        x(z >= zv-0.05, u == uv)
    with pytest.raises(RuntimeError):
        x(2*z - 0.05 >= zv, u == uv)
    with pytest.raises(RuntimeError):
        x(2*z + 0.05 <= zv, u == uv)
    with pytest.raises(RuntimeError):
        x(2*z + 0.05 == zv, u == uv)
    with pytest.raises(ValueError):
        x(z == zv[None, :], u == uv)
    with pytest.raises(RuntimeError):
        x(z == zv)
    with pytest.raises(RuntimeError):
        x(z >= 0)
    with pytest.raises(RuntimeError):
        x(z <= 0)
    with pytest.raises(RuntimeError):
        x(x == 0)

    max_target = (
        (av * (zv+0.05)).sum(axis=tuple(axis)) +
        (bv * uv).sum(axis=-1) +
        cv
    )
    assert abs(x(z==zv+0.05, u==uv) - max_target).max() <= gap

    min_target = (
        (av * (zv-0.05)).sum(axis=tuple(axis)) +
        (bv * uv).sum(axis=-1) +
        cv
    )
    assert abs(x(z==zv-0.05, u==uv) - min_target).max() <= gap

    nominal_target = (
        (av * zv).sum(axis=tuple(axis)) +
        (bv * uv).sum(axis=-1) +
        cv
    )
    assert abs(x(z==zv, u==uv) - nominal_target).max() <= gap

    assert abs(x.get() - cv).max() <= gap
    assert abs(x.get(z) - av).max() <= gap
    assert abs(x.get(u) - bv).max() <= gap
