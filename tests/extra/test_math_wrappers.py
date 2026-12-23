"""Coverage for public mathematical helper wrappers."""

import numpy as np
import pytest

from rsome.demod import Model, SchurConstr
from rsome.math import diag, fvec, kldiv, schur


def test_diag_wrapper_supports_vector_and_diagonal_matrix_forms():
    model = Model()
    x = model.var((2, 2))

    assert diag(x).shape == (2,)
    assert diag(x, fill=True).shape == (2, 2)


def test_kldiv_wrapper_returns_an_expression():
    model = Model()
    probability = model.var(2)

    divergence = kldiv(probability, np.array([0.5, 0.5]))
    assert divergence.shape == ()


def test_schur_wrapper_returns_a_matrix_constraint():
    model = Model()
    a = model.var((1, 1))
    b = model.var(1)
    c = model.var()

    constraint = schur(a, b, c)
    assert isinstance(constraint, SchurConstr)


def test_fvec_concatenates_scalars_arrays_and_expressions():
    model = Model()
    x = model.var(2)

    vector = fvec([1.0, np.array([2.0, 3.0]), x])
    assert vector.shape == (5,)

    class UnsupportedSizedItem:
        size = 1

    with pytest.raises(TypeError, match="Unsupported data type"):
        fvec([UnsupportedSizedItem()])
