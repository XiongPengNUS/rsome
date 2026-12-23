from scipy.sparse import coo_matrix
import numpy as np
import pandas as pd
import pytest

from rsome import dro
from rsome import E, maxof, minof

from tests.check_funs import _check_optimal_solution


np.random.seed(0)
gap = 1e-4


@pytest.mark.parametrize('ns', [
    1, 10, 25
])
def test_model(ns):

    model = dro.Model(ns)

    x = model.dvar(5)
    z = model.rvar(5)

    with pytest.raises(RuntimeError):
        model.min(x@z)
    
    with pytest.raises(RuntimeError):
        model.max(x@z)
    
    with pytest.raises(TypeError):
        model.st(x@z, s='1')
    
    with pytest.raises(RuntimeError):
        model.st(E(x@z) <= x.sum(), s=(0, 1))
    
    with pytest.raises(RuntimeError):
        model.st(E(x@z) <= x.sum())
    
    with pytest.raises(RuntimeError):
        model.st(x@z <= x.sum())
    
    with pytest.raises(TypeError):
        model.st(x@z <= x.sum(), forall=(x == 0))
    
    if ns == 1:
        pr = model.p
        fset = (0 <= z, z <= 1, E(z) == 0.5, pr == 1)
    else:
        fset = model.ambiguity()

        with pytest.raises(TypeError):
            fset.suppset(E(z + x))
        with pytest.raises(TypeError):
            fset.suppset(z + x <= 0)
        with pytest.raises(TypeError):
            fset.suppset(E(z + x) <= 0)
        with pytest.raises(AttributeError):
            fset.exptset('z <= 0')
        with pytest.raises(AttributeError):
            fset.probset('p >= 0')
        with pytest.raises(AttributeError):
            fset.exptset(E(z + x) <= 0)
        with pytest.raises(AttributeError):
            fset.probset(E(z + x) <= 0)
        with pytest.raises(ValueError):
            fset.suppset(0 <= E(z), z <= 1)
        with pytest.raises(ValueError):
            fset.exptset(0 <= z, E(z) <= 1)
        with pytest.raises(ValueError):
            fset.probset(0 <= z, E(z) == 1)

        assert fset.__repr__() == f"ambiguity set with {ns} scenarios"
        assert fset[0].__repr__() == "1 scenario" 
        assert fset[1:5].__repr__() == "4 scenarios"
        for s in range(ns):
            fset[s].suppset(0 <= z, z <= 1 + 0.1*s)
            fset[s:].exptset(E(z) == 0.5 + 0.1*s)
        pr = model.p
        fset.probset((pr - 1/ns).norm() <= 0.1/ns)

        with pytest.raises(RuntimeError):
            fset.suppset(z == 0)
        with pytest.raises(RuntimeError):
            fset.exptset(E(z) == 0)

    model.minsup(E(x@z), fset)
    if ns == 1:
        model.st(x == 1)
    else:
        for s in range(ns):
            model.st(x == 1 + 0.1*s, s=s)
    
    with pytest.raises(RuntimeError):
        model.st(x@z <= 1, forall=model.ambiguity())
        model.do_math()
    
    ambset = model.all_constrs[0].ambset
    suffix = '' if ns == 1 else 's'
    assert ambset.__repr__() == f"ambiguity set with {ns} scenario{suffix}"
    assert ambset[0].__repr__() == "1 scenario"

    event_data = {('Support', ''): ['Defined'] * ns}
    for i in range(ns):
        event_data[('Expectation', f'Event {i}')] = np.arange(ns) >= i
    event_table = pd.DataFrame(event_data)
    assert (event_table.values == ambset.showevents().values).all()

    #model.do_math()
    with pytest.raises(ValueError):
        (x + 2).adapt(z)
    with pytest.raises(ValueError):
        (x + 2).adapt(0)
    with pytest.raises(ValueError):
        (x + z).adapt(z)
    with pytest.raises(ValueError):
        (x + z).adapt(0)
    with pytest.raises(TypeError):
        x.adapt(0, 2.5)
    with pytest.raises(ValueError):
        x.adapt(0, ns)
    if ns > 1:
        with pytest.raises(ValueError):
            x.adapt((0, 1), (5, 1))
        with pytest.raises(ValueError):
            x.adapt((0, 1), (ns, 2))
    
    with pytest.raises(ValueError):
        x + (x@z).E()
    with pytest.raises(RuntimeError):
        E(2*(x@z).E() + 1)
    with pytest.raises(ValueError):
        E(x @ z) == 1
    with pytest.raises(ValueError):
        E(x @ z) + (x + z)
    with pytest.raises(ValueError):
        E(x) * z
    with pytest.raises(ValueError):
        E(x) @ z
    with pytest.raises(ValueError):
        z @ E(x)
    with pytest.raises(ValueError):
        E(x).square()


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

    model = dro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.maxinf(((x@z)@cs).sum(), forall=((z-zv).abs() <= 0.01))
    model.st(x == xv)

    verify = dro.Model()
    z = verify.dvar(shape2)
    verify.min(((xv@z)@cs).sum())
    verify.st((z - zv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = dro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.maxinf((ds@(x@z)).sum(), forall=((z-zv).abs() <= 0.01))
    model.st(x == xv)

    verify = dro.Model()
    z = verify.dvar(shape2)
    verify.min((ds@(xv@z)).sum())
    verify.st((z - zv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = dro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.maxinf(((x@z)*cs).sum(), forall=((z-zv).abs() <= 0.01))
    model.st(x == xv)

    verify = dro.Model()
    z = verify.dvar(shape2)
    verify.min(((xv@z)*cs).sum())
    verify.st((z - zv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = dro.Model()
    x = model.dvar(shape1)
    z = model.rvar(shape2)
    model.maxinf((ds[:, None]*(x@z)).sum(), forall=((z-zv).abs() <= 0.01))
    model.st(x == xv)

    verify = dro.Model()
    z = verify.dvar(shape2)
    verify.min((ds[:, None]*(xv@z)).sum())
    verify.st((z - zv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = dro.Model()
    x = model.rvar(shape1)
    z = model.dvar(shape2)
    model.maxinf(((x@z)@cs).sum(), forall=((x-xv).abs() <= 0.01))
    model.st(z == zv)

    verify = dro.Model()
    x = verify.dvar(shape1)
    verify.min(((x@zv)@cs).sum())
    verify.st((x - xv).abs() <= 0.01)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

    model = dro.Model()
    x = model.rvar(shape1)
    z = model.dvar(shape2)
    model.maxinf((ds@(x@z)).sum(), forall=((x-xv).abs() <= 0.01))
    model.st(z == zv)

    verify = dro.Model()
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

    model = dro.Model()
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
        y.adapt(dro.Model().rvar())
    with pytest.raises(TypeError):
        model.st(y <= 1, forall=(a == 1))
    with pytest.raises(TypeError):
        model.st(y <= 1, forall=(0))
    with pytest.raises(AttributeError):
        model.st(y <= 1, forall=('z <= 10'))
    with pytest.raises(ValueError):
        y * u
    with pytest.raises(ValueError):
        y @ v
    with pytest.raises(ValueError):
        w @ y

    model = dro.Model()
    y = model.dvar(shape1)
    a = model.dvar(shape1)
    z = model.rvar(shape2)
    y.adapt(z)

    model.minsup(a.sum(), forall=(z-zv).abs() <= 1)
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

    model = dro.Model()
    y = model.dvar(shape1)
    z = model.rvar(shape2)
    for i in range(shape1[0]):
        y[i].adapt(z[:, i])

    model.minsup(0, (z-zv).abs() <= 1)
    for i in range(shape1[0]):
        model.st(y[i] == c[i]*z[:, i])
    model.solve()

    with pytest.raises(TypeError):
        y.get(y[0])
    with pytest.raises(TypeError):
        y.get(1.5)
    with pytest.raises(TypeError):
        y.get('z')
    with pytest.raises(TypeError):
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

    model = dro.Model()
    x = model.dvar(shape)
    a = model.dvar(2)
    z = model.rvar(shape)

    model.minsup(a.sum(), forall=(z == zv))
    model.st(x == xv)
    expr = (x*z).reshape((2, size//2)).sum(axis=1)
    model.st(a >= expr)
    target = (xv*zv).reshape((2, size//2)).sum()
    _check_optimal_solution(model, target)

    model = dro.Model()
    x = model.dvar(shape)
    a = model.dvar(2)
    z = model.rvar(shape)
    model.maxinf(a.sum(), forall=(z == zv))
    model.st(x == xv)
    expr = (x*z).reshape((2, size//2)).sum(axis=1)
    model.st(a <= expr)
    target = (xv*zv).reshape((2, size//2)).sum()
    _check_optimal_solution(model, target)

@pytest.mark.parametrize('shape', [
    (2, 5),
    (2, 1, 5),
    (3, 1),
    (3, 2, 1),
    (2, 1, 3, 2)
])
def test_mixed_cone_uncertainty(shape):

    xv = np.random.randn(*shape)
    yv = np.random.randn(*shape)
    zv = np.random.randn(shape[-1])
    uv = np.random.randn(shape[-1])

    model = dro.Model()
    x = model.dvar(shape)
    y = model.dvar(shape)
    z = model.rvar(shape[-1])
    u = model.rvar(shape[-1])
    uset = ((z-zv).norm(3) <= 0.1, (u-uv).norm(2.3, method='exp') <= 0.1)
    model.minsup((x@z).sum() + (y@u).sum(), forall=uset)
    model.st(x == xv, y == yv)

    verify = dro.Model()
    z = verify.dvar(shape[-1])
    u = verify.dvar(shape[-1])
    verify.max((xv@z).sum() + (yv@u).sum())
    verify.st((z-zv).norm(3) <= 0.1,
              (u-uv).norm(2.3, method='exp') <= 0.1)
    verify.solve()
    target = verify.get()
    _check_optimal_solution(model, target)

@pytest.mark.parametrize('ns, shape', [
    (3, (2, 5)),
    (4, (2, 1, 5)),
    (1, (3, 1)),
    (5, (3, 2, 1)),
    (3, (2, 1, 3, 2))
])
def test_expected_conic(ns, shape):

    xv = np.random.randn(*((ns,) + shape))
    yv = np.random.randn(*((ns,) + shape))

    model = dro.Model(ns)
    x = model.dvar(shape)
    y = model.dvar(shape)
    x.adapt(*range(ns))
    y.adapt(*range(ns))
    
    fset = model.ambiguity()
    pr = model.p
    fset.probset(pr == 1/ns)

    model.minsup(E(x.square() + y.exp()).sum(), forall=fset)
    for s in range(ns):
        model.st(x == xv[s], y == yv[s], s=s)

    axis = tuple(range(1, len(shape)+1))
    targets = (xv ** 2 + np.exp(yv)).sum(axis=axis)
    target = targets.mean()
    _check_optimal_solution(model, target)

    model = dro.Model(ns)
    x = model.dvar(shape)
    y = model.dvar(shape)
    x.adapt(*range(ns))

    z = model.rvar(shape)
    fset = model.ambiguity()
    for s in range(ns):
        fset[s].suppset(z == xv[s])
    pr = model.p
    fset.probset(pr == 1/ns)

    model.minsup(E(x.square()).sum() + y.exp().sum(), forall=fset)
    model.st(x == z)
    model.st(y == yv[0])

    axis = tuple(range(1, len(shape)+1))
    targets = (xv ** 2 + np.exp(yv[0])).sum(axis=axis)
    target = targets.mean()
    _check_optimal_solution(model, target)

    model = dro.Model(ns)
    x = model.dvar(shape)
    y = model.dvar(shape)
    x.adapt(*range(ns))
    y.adapt(*range(ns))
    
    fset = model.ambiguity()
    pr = model.p
    fset.probset((pr - 1/ns).norm() <= 0.05)

    model.minsup(E(x.square() + y.exp()).sum(), forall=fset)
    for s in range(ns):
        model.st(x == xv[s], y == yv[s], s=s)

    axis = tuple(range(1, len(shape)+1))
    targets = (xv ** 2 + np.exp(yv)).sum(axis=axis)
    
    verify = dro.Model()
    pr = verify.dvar(ns)
    verify.max(pr @ targets)
    verify.st((pr - 1/ns).norm() <= 0.05, pr.sum() == 1, pr >= 0)
    verify.solve()
    target = verify.get()

    _check_optimal_solution(model, target)

@pytest.mark.parametrize('ns, shape', [
    (3, (2, 5)),
    (4, (2, 1, 5)),
    (1, (3, 1)),
    (5, (3, 2, 1)),
    (3, (2, 1, 3, 2))
])
def test_expectation_ambiguity(ns, shape):

    xv = np.random.randn(*((ns,) + shape))
    yv = np.random.randn(*((ns,) + shape))
    zv = np.random.rand(ns, shape[0])

    model = dro.Model(ns)
    x = model.dvar(shape)
    x.adapt(*range(ns))

    z = model.rvar(shape[0])
    fset = model.ambiguity()
    fset.suppset(0 <= z, z <= 1)
    for s in range(ns):
        fset[s].exptset(E(z) == zv[s])
    pr = model.p
    fset.probset((pr - 1/ns).norm() <= 0.05)

    model.minsup(E(x.sum() + z.sum()), forall=fset)
    for s in range(ns):
        model.st(x == xv[s], s=s)

    axis = tuple(range(1, len(shape)+1))
    targets = xv.sum(axis=axis) + zv.sum(axis=axis[0])

    verify = dro.Model()
    pr = verify.dvar(ns)
    verify.max(pr @ targets)
    verify.st((pr - 1/ns).norm() <= 0.05, pr.sum() == 1, pr >= 0)
    verify.solve()
    target = verify.get()

    _check_optimal_solution(model, target)


@pytest.mark.parametrize('p, shape', [
    (1, (3, 4)), 
    (2, (3, 4)), 
    (4, (1, 5)),
    (10, (1, ))
])
def test_dro_maxof(p, shape):

    a = np.random.rand(p, *shape)
    b = np.random.rand(p)
    xv = np.random.rand(*shape)
    
    model = dro.Model()
    x = model.dvar(shape)

    with pytest.raises(ValueError):
        maxof(x.abs(), x[0].square(), x.sum(), 0)

    with pytest.raises(ValueError):
        maxof(x.sum(), np.ones((5,) + shape))
    
    with pytest.raises(ValueError):
        maxof(x.sum(), np.ones((5,) + shape)*x)
    
    with pytest.raises(ValueError):
        y = dro.Model().dvar()
        maxof(x.sum(), y)
    
    with pytest.raises(TypeError):
        maxof(x.sum(), 'abc')
    
    with pytest.raises(ValueError):
        maxof(1, 2, 3, 3.5, 4.2)
    
    with pytest.raises(ValueError):
        maxof(x.sum(), E(x.reshape(-1)[0]))
    
    with pytest.raises(ValueError):
        maxof(x.sum(), 2*x.sum() - 1) + E(x.sum())
    
    with pytest.raises(RuntimeError):
        maxof(x.sum(), 2*x.sum() - 1).E().E()

    obj = maxof(*[(a[i]*x).sum() + b[i] for i in range(p)])
    model.min(obj)
    model.st(x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, targets.max())

    model = dro.Model()
    x = model.dvar(shape)
    obj = minof(*[(a[i]*x).sum() + b[i] for i in range(p)])
    model.max(obj)
    model.st(x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, targets.min())

    model = dro.Model()
    x = model.dvar(shape)
    z = model.rvar(p)
    obj = maxof(*[(a[i]*x).sum() + z[i] for i in range(p)])
    model.minsup(obj, forall=(z == b))
    model.st(x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, targets.max())

    model = dro.Model()
    x = model.dvar(shape)
    z = model.rvar(p)
    obj = minof(*[(a[i]*x).sum() + z[i] for i in range(p)])
    model.minsup(-obj, forall=(z == b))
    model.st(x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, -targets.min())

    model = dro.Model()
    x = model.dvar(shape)
    z = model.rvar(a.shape)
    obj = maxof(*[(z[i]*x).sum() + b[i] for i in range(p)])
    model.minsup(obj, forall=(z == a))
    model.st(x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, targets.max())

    model = dro.Model()
    x = model.dvar(shape)
    z = model.rvar(a.shape)
    obj = minof(*[(z[i]*x).sum() + b[i] for i in range(p)])
    model.minsup(-obj, forall=(z == a))
    model.st(x == xv)
    axis = tuple(range(1, len(shape)+1))
    targets = (a*xv).sum(axis=axis) + b
    _check_optimal_solution(model, -targets.min())
