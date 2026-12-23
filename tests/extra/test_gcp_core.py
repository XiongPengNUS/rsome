"""Coverage for core conic-program model validation and affine operations."""

import numpy as np
import pytest

from rsome.gcp import Bounds, Model


def test_model_validation_for_variable_types_and_missing_components():
    model = Model()
    with pytest.raises(ValueError, match="Variable type"):
        model.var(vtype="X")
    with pytest.raises(RuntimeError, match="No variable"):
        model.get_primal()

    model.var()
    with pytest.raises(RuntimeError, match="objective function is undefined"):
        model.get_primal()


def test_bounds_and_constraint_type_validation():
    model = Model()
    x = model.var(3)

    assert isinstance(x <= 0, Bounds)
    assert isinstance(x >= 0, Bounds)
    model.st(x >= 0, x <= 1)
    with pytest.raises(TypeError, match="Unknown constraint type"):
        model.st("not a constraint")


def test_affine_transpose_broadcast_and_cumulative_sum_shapes():
    model = Model()
    x = model.var((2, 3))

    assert (x + np.ones((2, 3))).shape == (2, 3)
    assert x.T.shape == (3, 2)
    assert x.cumsum(axis=0).shape == (2, 3)
    assert x.sum(axis=1).shape == (2,)


def test_linear_matrix_inequality_requires_square_matrix():
    model = Model()
    vector = model.var(3)
    with pytest.raises(ValueError, match="Only two-dimensional arrays"):
        _ = vector >> 0

    nonsquare = model.var((2, 3))
    with pytest.raises(ValueError, match="Only squared matrix"):
        _ = nonsquare >> 0
