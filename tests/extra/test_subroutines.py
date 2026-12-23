"""Coverage for sparse-array and shape utilities used by RSOME models."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix, coo_matrix

from rsome.subroutines import (
    agg_shape,
    check_numeric,
    comb_events,
    is_speye,
    is_sqmat,
    matmul_shape,
    scen_dict,
    sparse_matmul_coef,
    sparse_rmatmul_coef,
)


def test_check_numeric_accepts_dense_and_sparse_numeric_inputs():
    dense = np.array([[1.0, 2.0]])
    sparse = csr_matrix(dense)

    np.testing.assert_array_equal(check_numeric(dense), dense)
    np.testing.assert_array_equal(check_numeric(sparse, toarray=True), dense)

    with pytest.raises(TypeError, match="Incorrect data type"):
        check_numeric(np.array(["not numeric"]))


def test_sparse_matmul_helpers_reject_more_than_two_dimensions():
    matrix = coo_matrix(np.eye(2))

    with pytest.raises(ValueError, match="vectors and matrices"):
        sparse_matmul_coef((2, 2, 2), matrix)
    with pytest.raises(ValueError, match="vectors and matrices"):
        sparse_rmatmul_coef((2, 2, 2), matrix)


def test_aggregation_and_matmul_shape_validation():
    assert agg_shape((2, 3, 4), axis=(0, 1)) == (4,)
    assert agg_shape((2, 3, 4), axis=-1) == (2, 3)

    with pytest.raises(ValueError, match="Incorrect axes"):
        agg_shape((2, 3, 4), axis=(0, 3))
    with pytest.raises(ValueError, match="at least one dimension"):
        matmul_shape((), (2,))
    with pytest.raises(ValueError, match="mismatched core dimensions"):
        matmul_shape((2, 3), (4, 2))


def test_square_matrix_and_sparse_identity_checks():
    with pytest.raises(ValueError, match="must be 2-D"):
        is_sqmat(np.zeros(3))
    with pytest.raises(ValueError, match="must be a square"):
        is_sqmat(np.zeros((2, 3)))

    identity = csr_matrix(np.eye(3))
    assert is_speye(identity, nnz=3)
    assert not is_speye(identity, nnz=2)
    assert not is_speye(csr_matrix((0, 0)), nnz=0)


def test_scenario_event_partition_helpers():
    events = [{0, 1}, {2, 3}]
    assert scen_dict(events) == {0: 0, 1: 0, 2: 1, 3: 1}

    combined = comb_events(events, [{0, 2}, {1, 3}])
    assert {frozenset(group) for group in combined} == {
        frozenset({0}), frozenset({1}), frozenset({2}), frozenset({3})
    }
