import numpy as np
import scipy.sparse as sp

from scipy.sparse import csr_matrix, coo_matrix
from numba import jit


convex_methods = ['abs',
                  'norm', 'square', 'sumsqr', 'quolin', 'power',
                  'gmean', 'rootdet',
                  'pexp', 'plog', 'entropy', 'softplus']

def check_numeric(array, toarray=False):

    if toarray:
        array = np.array(array.todense()) if sp.issparse(array) else array
    array = np.array(array)

    if isinstance(array, np.ndarray):
        if not np.issubdtype(array.dtype, np.number):
            raise TypeError("Incorrect data type of arrays.")

    return array


def mul_coef(expr_shape, other):

    expr_size = np.prod(np.array(expr_shape), dtype=np.int64)

    other_ones = np.ones(other.shape, np.int64)
    expr_ind = np.arange(0, expr_size, 1, np.int64).reshape(expr_shape)
    expr_ones = np.ones(expr_shape, np.int64)

    index = (other_ones * expr_ind).flatten().astype(int)
    data = (other * expr_ones).flatten().astype(float)

    return csr_matrix((data, (np.arange(index.size), index)),
                      (index.size, expr_size))


def sparse_matmul_coef(expr_shape, other):

    if len(expr_shape) == 1:
        return other.T
    elif len(expr_shape) == 2:
        rep = expr_shape[0]
        nrow, ncol = other.shape
        size = np.prod(expr_shape, dtype=np.int64)
        i = (other.col + ncol*np.arange(rep)[:, None]).flatten()
        j = (other.row + nrow*np.arange(rep)[:, None]).flatten()
        data = np.tile(other.data, rep)
        return coo_matrix((data, (i, j)), shape=(rep*ncol, size))
    else:
        err = (
            "Sparse matrix multiplication can only be applied to vectors and "
            "matrices."
        )
        raise ValueError(err)


def matmul_coef(expr_shape, other, out_shape):

    out_size = int(np.prod(np.array(out_shape)))
    expr_size = int(np.prod(np.array(expr_shape)))

    if out_size == 1:
        return csr_matrix(other.flatten())

    if len(expr_shape) > 1 and len(other.shape) > 1:
        row, col = out_shape[-2], out_shape[-1]
    else:
        if len(expr_shape) == 1:
            expr_shape = (1, expr_shape[0])
            row, col = 1, out_shape[-1]
        else:
            other = other[:, None]
            row, col = out_shape[-1], 1

    expr_ind = np.arange(expr_size).reshape(expr_shape)

    inner = expr_shape[-1]
    dim = len(other.shape)
    index = np.tile(expr_ind, col).flatten().astype(int)
    index_rep = out_size // (len(index)//inner)
    if index_rep > 1:
        index = np.tile(index, index_rep)
    axes = list(range(dim-2)) + [dim-1, dim-2]
    data = np.transpose(np.tile(other, row), axes=axes).flatten().astype(float)
    data_rep = out_size // (len(data)//inner)
    if data_rep > 1:
        data = np.tile(data, data_rep)

    indptr = [inner*i for i in range(out_size+1)]

    return csr_matrix((data, index, indptr), shape=[out_size, expr_size])


def sparse_rmatmul_coef(expr_shape, other):

    if len(expr_shape) == 1:
        return other
    elif len(expr_shape) == 2:
        rep = expr_shape[1]
        nrow = other.shape[0]
        size = np.prod(expr_shape, dtype=np.int64)
        i = (other.row[:, None]*rep + np.arange(rep)).flatten()
        j = (other.col[:, None]*rep + np.arange(rep)).flatten()
        data = (other.data[:, None] * np.ones(rep)).flatten()
        return coo_matrix((data, (i, j)), shape=(rep*nrow, size))
    else:
        err = (
            "Sparse matrix multiplication can only be applied to vectors and "
            "matrices."
        )
        raise ValueError(err)

def rmatmul_coef(expr_shape, other, out_shape):

    out_size = int(np.prod(np.array(out_shape), dtype=np.int64))
    expr_size = int(np.prod(np.array(expr_shape, dtype=np.int64)))

    if out_size == 1:
        return csr_matrix(other.flatten())

    if len(expr_shape) > 1 and len(other.shape) > 1:
        row, col = out_shape[-2], out_shape[-1]
    else:
        if len(expr_shape) == 1:
            expr_shape = (expr_shape[0], 1)
            row, col = out_shape[-1], 1
        else:
            other = other[None, :]
            row, col = 1, out_shape[-1]

    expr_ind = np.arange(expr_size).reshape(expr_shape)

    inner = other.shape[-1]
    dim = len(expr_shape)
    axes = list(range(dim-2)) + [dim-1, dim-2]
    index = np.transpose(np.tile(expr_ind, row),
                         axes=axes).flatten().astype(int)
    index_rep = out_size // (len(index)//inner)
    if index_rep > 1:
        index = np.tile(index, index_rep)
    data = np.tile(other, col).flatten().astype(float)
    data_rep = out_size // (len(data)//inner)
    if data_rep > 1:
        data = np.tile(data, data_rep)

    indptr = [inner*i for i in range(out_size+1)]

    return csr_matrix((data, index, indptr), shape=[out_size, expr_size])


def tp_coef(expr_shape):

    expr_size = int(np.prod(np.array(expr_shape), dtype=np.int64))

    index = np.arange(expr_size).reshape(expr_shape).T.flatten().astype(int)
    indptr = np.arange(expr_size + 1)
    data = np.ones(expr_size, dtype=float)

    return csr_matrix((data, index, indptr), shape=[expr_size, expr_size])


def sum_coef(expr_shape, axis):

    expr_shape = np.array(expr_shape)
    expr_size = np.prod(expr_shape, dtype=np.int64)
    expr_dim = len(expr_shape)

    expr_index = np.arange(expr_size).reshape(expr_shape)

    if axis is None:
        axis = range(expr_dim)
    elif isinstance(axis, int):
        axis = axis,
    new_axes = list(range(expr_dim))
    for a in axis:
        if a < 0:
            a += expr_dim
        new_axes.remove(a)
    new_axes += axis

    if new_axes == tuple(range(expr_dim)):
        rows = 1
        index = np.arange(expr_size, dtype=np.intp)
    else:
        dim = np.prod(expr_shape[list(axis)], dtype=np.int64)
        ind_mat = np.transpose(expr_index, new_axes).reshape(-1, dim)
        rows, cols = ind_mat.shape
        index = ind_mat.flatten().astype(int)
    #indptr = [col*i for i in range(rows+1)]
    indptr = np.arange(rows + 1, dtype=np.intp) * cols
    data = np.ones(expr_size, dtype=float)

    return csr_matrix((data, index, indptr), shape=[rows, expr_size])


def cumsum_coef(expr_shape, axis):

    if axis is None:
        expr_size = np.prod(np.array(expr_shape), dtype=np.int64)
        ones = np.ones((expr_size, expr_size))
        return csr_matrix(np.tril(ones))
    else:
        if axis < 0:
            axis += len(expr_shape)
        expr_shape = np.array(expr_shape)
        expr_size = np.prod(expr_shape, dtype=np.int64)
        expr_dim = len(expr_shape)

        expr_index = np.arange(expr_size).reshape(expr_shape)

        new_axes = [axis] + [a for a in range(expr_dim) if a!=axis]
        iters = expr_shape[axis]
        idx_mat = np.transpose(expr_index, new_axes).reshape(iters, -1)
        
        all_col_idx = []
        all_row_idx = []
        for i in range(iters):
            mat = idx_mat[:i+1, :]
            all_col_idx.append(mat.flatten())
            all_row_idx.append(np.tile(mat[-1, :], i+1))

        col_idx = np.concatenate(all_col_idx)
        row_idx = np.concatenate(all_row_idx)

        return csr_matrix((np.ones(len(col_idx)), (row_idx, col_idx)),
                          shape=(expr_size, expr_size))


def agg_shape(expr_shape, axis):

    if axis is None:
        shape = ()
    else:
        if isinstance(axis, int):
            axis = axis,
        ndim = len(expr_shape)
        shape = tuple(dim for i, dim in enumerate(expr_shape)
                      if i not in axis and i - ndim not in axis)

        if len(axis) + len(shape) != ndim:
            raise ValueError('Incorrect axes for the aggregation operation.')

    return shape


def matmul_shape(left_shape, right_shape):

    mismatch_err = "matmul: Input operands have mismatched core dimensions."
    dim_err = "matmul: Input operands must have at least one dimension."
    if len(left_shape) == 0:
        raise ValueError(dim_err)

    left_shape = list(left_shape)
    left_inner = left_shape.pop()
    if len(right_shape) == 0:
        raise ValueError(dim_err)
    elif len(right_shape) == 1:
        if left_inner != right_shape[0]:
            raise ValueError(mismatch_err)
        shape = tuple(left_shape)
    else:
        right_shape = list(right_shape)
        if left_inner != right_shape[-2]:
            raise ValueError(mismatch_err)
        # right_shape[-2] = left_shape[-1] if len(left_shape) > 0 else 1
        if len(left_shape) > 0:
            right_shape[-2] = left_shape[-1]
        else:
            right_shape.pop(-2)
        shape = np.broadcast_shapes(left_shape + right_shape[-1:], right_shape)

    return shape


@jit(nopython=True)
def row_to_zero(values, indices, indptr, keep):

    out_values = []
    out_indices = []
    out_indptr = [0]
    nnz = 0
    for i, is_keep in enumerate(keep):
        if is_keep > 0:
            out_values.extend(values[indptr[i]:indptr[i+1]])
            out_indices.extend(indices[indptr[i]:indptr[i+1]])
            nnz += indptr[i+1] - indptr[i]
        out_indptr.append(nnz)

    return out_values, out_indices, out_indptr


@jit(nopython=True)
def schur_index(n, m):

    idx = np.zeros((n+m, n+m), dtype=np.int64)
    idx[:n, :n] = np.arange(n*n).reshape((n, n))
    idx_nm = np.arange(n*m).reshape((n, m))
    idx[:n, n:] = n*n + idx_nm
    idx[n:, :n] = n*n + idx_nm.T
    idx[n:, n:] = n*(n+m) + np.arange(m*m).reshape((m, m))

    return idx


def is_sqmat(array):

    if array.ndim != 2:
        raise ValueError("The array must be 2-D.")
    if array.shape[0] != array.shape[1]:
        raise ValueError("The array must be a square matrix.")


def is_speye(mat, nnz):

    if mat.shape[0] == 0:
        return False

    cond1 = (mat.indptr[1:] - mat.indptr[:-1] <= 1).all()
    cond2 = (mat.data == 1).all()
    cond3 = nnz == len(set(mat.indices))

    return cond1 and cond2 and cond3


def scen_dict(events):

    scens = {}
    for event_idx, event in enumerate(events):
        for s in event:
            scens[s] = event_idx

    return scens

def comb_events(events1, events2):

    event1_dict = scen_dict(events1)

    combined = []
    for event in events2:
        groups = {}
        for s in event:
            event_idx = event1_dict[s]
            if event_idx not in groups:
                groups[event_idx] = {s}
            else:
                groups[event_idx].add(s)
        combined.extend(groups.values())
    
    return combined
