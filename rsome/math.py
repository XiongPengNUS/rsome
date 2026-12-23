import numpy as np
from collections.abc import Iterable
from numbers import Real

from .demod import Expr
from .ro import ROExpr
from .dro import DROExpr, Piecewise
from .subroutines import *


def check_items(items, affine_only=False, check_events=True):
    """
    Check whether a collection of expressions or numeric values can be combined
    in operations like sumof, maxof, and minof. If True, return the attributes
    of the piecewise function, in terms of their common model, expression type,
    if there are biaffine terms or worst-case expected terms, as well as their
    convexity and scenario events if applicable.

    Parameters
    ----------
    items : list or tuple
        The expressions or numeric values to be summed up or to be combined in
        a piecewise affine function.
    affine_only : bool, optional
        If True, require all expressions to be affine. Default is False.
    check_events : bool, optional
        If True, combine scenario events of DRO expressions. Default is True.

    Returns
    -------
    outputs : tuple
        Attributes of the input expressions, in terms of their common model,
        expression type, if there are biaffine terms or worst-case expected
        terms, as well as their convexity and scenario events if applicable.
    """

    if not isinstance(items, (list, tuple)):
        raise TypeError("The input should be a list or tuple of expressions"
                        "or values.")

    model = None
    item_type, is_biaffine, cvx  = 'Det', False, 0
    is_expected, events = None, None
    for item in items:
        if isinstance(item, Expr):
            if model is None:
                model = item.model
            if affine_only:
                if item.cvx != 0:
                    raise ValueError(
                        "This operation do not support convex or concave "
                        "expressions."
                    )
            else:
                if item.cvx * cvx < 0:
                    raise ValueError(
                        "This operation do not support a mixture of convex "
                        "and concave expressions."
                    )
                cvx = np.sign(cvx + item.cvx)
            if item.model is not model:
                top = item.model.top
                if top is not None:
                    if top.uncertain is model or top.decision is model:
                        model = top.decision
                        is_biaffine = True
                    else:
                        err = "Expressions are defined for different models."
                        raise ValueError(err)
                else:
                    err = "Expressions are defined for different models."
                    raise ValueError(err)

            if isinstance(item, ROExpr):
                item_type = 'RO'
                is_biaffine = is_biaffine or item.is_biaffine
                if isinstance(item, DROExpr):
                    item_type = 'DRO'
                    if not is_expected:
                        is_expected = item.is_expected
                    if check_events:
                        if events is None:
                            events = item.events
                        elif item.events is not None:
                            events = comb_events(events, item.events)
            
            if cvx != 0 and is_biaffine:
                raise ValueError(
                    "Unsupported operation between biaffine and "
                    "convex expressions."
                )

        elif not isinstance(item, (Real, np.ndarray)):
            raise TypeError(f'Unsupported data type: {type(item)}.')

    outputs = model, item_type, is_biaffine, is_expected
    if not affine_only:
        outputs += (cvx,)
    if check_events:
        outputs += (events,)
    
    return outputs


def sumof(items):
    """
    Return the sum of a collection of expressions or numeric values.

    Parameters
    ----------
    items : list or tuple
        The expressions or values to be summed.

    Returns
    -------
    rsome.demod.Expr or rsome.ro.ROExpr or rsome.dro.DROExpr
        The summation of expressions.
    
    Notes
    -----
    The sumof function is much more efficient than summing items in a list
    using the built-in sum function, in terms of computational time and memory
    requirement.
    """

    (
        model, item_type,
        is_biaffine, is_expected, cvx,
        events
    ) = check_items(items)

    if model is None:
        raise ValueError("No decision variable is in the expression")

    if item_type == 'Det':
        return model.det_sumof(items, cvx)
    else:
        roexpr = model.top.ro_sumof(items, is_biaffine)
        if item_type == 'RO':
            return roexpr
        else:
            return DROExpr(roexpr, events, len(events)>1, is_expected)


def maxof(*args):
    """
    Return the piecewise maximum of scalar affine expressions.

    Parameters
    ----------
    *args : scalar expressions or numeric values
        The affine expressions or values of the piecewise maximum function.

    Returns
    -------
    rsome.dro.Piecewise
        A piecewise affine expression representing the maximum value of
        the input expressions or values.
    """

    for arg in args:
        if isinstance(arg, (np.ndarray, Expr)):
            if arg.size != 1:
                raise ValueError(
                    "Picewise affine function can only apply to scalar "
                    "expressions."
                )

    outputs = check_items(args, affine_only=True, check_events=False)
    model, item_type, is_biaffine, is_expected = outputs

    if model is None:
        raise ValueError("No decision variable is in the expression")
    
    if item_type == 'Det':
        return Piecewise(model, args)
    elif item_type == 'RO':
        return Piecewise(model, args, is_biaffine=is_biaffine)
    else:
        if is_expected:
            raise ValueError(
                "The picewise affine function cannot be applied to "
                "worst-case expected expressions.")
        return Piecewise(model, args, is_biaffine=is_biaffine, is_expected=False)


def minof(*args):
    """
    Return the piecewise minimum of scalar affine expressions.

    Parameters
    ----------
    *args : scalar expressions or numeric values
        The affine expressions or values of the piecewise minimum function.

    Returns
    -------
    rsome.dro.Piecewise
        A piecewise affine expression representing the minimum value of
        the input expressions or values.
    """

    return - maxof(*[-arg for arg in args])


def rosum(expr, axis=None):
    """
    Return the sum of an expression along the specified axis.

    Parameters
    ----------
    expr : expression
        The array expression to be summed.
    axis : int or tuple, optional
        The axis or axes along which to sum. If None, sum all elements.

    Returns
    -------
    expression
        The expression returned by the summation operation.
    """

    return expr.sum(axis=axis)


def cumsum(expr, axis=None):
    """
    Return the cumulative sum of an expression along the specified axis.

    Parameters
    ----------
    expr : expression
        The array expression to take the cumulative sum.
    axis : int or tuple, optional
        The axis or axes along which to take the cumulative sum. The default
        (None) is to compute the cumsum over the flattened array.

    Returns
    -------
    expression
        The expression returned by the cumulative sum operation.
    """

    return expr.sum(axis=axis)


def tril(expr, k=0):
    """
    Return the lower triangular part of a matrix expression, with the
    specified diagonal offset.

    Parameters
    ----------
    expr : expression
        The matrix expression (2-D array).
    k : int, optional
        The diagonal offset. Default is 0.

    Returns
    -------
    expression
        The expression returned by the lower triangular operation.
    """

    return expr.tril(k=k)


def triu(expr, k=0):
    """
    Return the upper triangular part of a matrix expression, with the
    specified diagonal offset.

    Parameters
    ----------
    expr : expression
        The matrix expression (2-D array).
    k : int, optional
        The diagonal offset. Default is 0.

    Returns
    -------
    expression
        The expression returned by the upper triangular operation.
    """

    return expr.triu(k=k)


def diag(expr, fill=False):
    """
    Return the diagonal elements of a matrix expression.

    Parameters
    ----------
    expr : expression
        The matrix expression (2-D array) to be transformed.
    fill : bool, optional
        If True, it returns a square matrix with the diagonal elements of the
        input matrix and zeros elsewhere. If False, it returns a 1-D array
        containing the diagonal elements. The default value is False.
    Returns
    -------
    expression
        The expression returned by the diagonal operation.
    """

    return expr.diag(fill=fill)


def trace(expr):
    """
    Return the trace of a matrix expression.

    Parameters
    ----------
    expr : expression
        The matrix expression (2-D array).

    Returns
    -------
    expression
        The expression returned by the trace operation.
    """

    return expr.trace()


def abs(expr):
    """
    Return the elementwise absolute value of an expression.

    Parameters
    ----------
    expr : expression
        The input array of expressions.

    Returns
    -------
    expression
        The expression returned by the elementwise absolute value operation.
    """

    return expr.abs()


def rsocone(vec, t, s):
    """
    Return a rotated second-order cone constraint, in the format of

        ||vec||_2^2 <= t * s, with t >= 0 and s >= 0.

    where vec is a 1-D array of affine expressions and t, s are scalar affine
    expressions.

    Parameters
    ----------
    vec : expression
        The 1-D array of affine expressions in the cone constraint.
    t : expression or numeric value
        The first scalar expression in the cone constraint.
    s : expression or numeric value
        The second scalar expression in the cone constraint.

    Returns
    -------
    expression
        The expression returned by the corresponding method.
    """

    return vec.rsocone(t, s)


def square(expr):
    """
    Return the elementwise square of an expression.

    Parameters
    ----------
    expr : expression
        The input expression.

    Returns
    -------
    expression
        The expression returned by the elementwise square operation.
    """

    return expr.square()


def sumsqr(expr, axis=None):
    """
    Return the sum of squares of an array of expressions.

    Parameters
    ----------
    expr : expression
        The input array of expressions.
    axis : int or tuple, optional
        The axis or axes along which to sum squared elements.

    Returns
    -------
    expression
        The expression returned by the sum of squares operation.
    """

    return expr.sumsqr(axis=axis)


def quolin(expr, t):
    """
    Return a quadratic-over-linear expression of the form:
            
        ||expr||^2 / t
    
    where expr is the input 1-D array of affine expressions, and t is a scalar
    expression or a constant.

    Parameters
    ----------
    expr : expression
        The 1-D array of affine expressions used in the quadratic term as the
        numerator.
    t : expression or numeric value
        The affine term used as the denominator.

    Returns
    -------
    expression
        The expression returned by the quadratic-over-linear operation.
    """

    return expr.quolin(t)


def quad(expr, Q):
    """
    Return a quadratic expression of the form:
            
        expr.T * Q * expr
    
    where expr is the input 1-D array of affine expressions, and Q is a
    constant symmetric positive semidefinite matrix.

    Parameters
    ----------
    expr : expression
        The 1-D array of affine expressions.
    Q : array-like
        The constant numeric matrix defining the quadratic form. It must be
        symmetric and positive semidefinite.

    Returns
    -------
    expression
        The expression returned by the corresponding method.
    """

    return expr.quad(Q)


def norm(expr, degree=2, method='soc'):
    """
    Return the p-norm of a 1-D array of affine expressions.

    Parameters
    ----------
    expr : expression
        The input 1-D array of affine expressions.
    degree : int, float, tuple, or str, optional
        The degree of the p-norm. If degree is specified as a tuple (p, q), the
        degree is calculated as p/q. The default value of degree is 2, and it
        must be no smaller than 1. If the degree is specified as 'inf' or
        np.inf, it indicates the infinity norm.
    method : 'soc' or 'exp', optional
        The method used to compute the p-norm. If method is 'soc', the p-norm
        is computed using the second-order cone representation. If method is
        'exp' and the degree is specified as a floating point number, the
        p-norm is computed using the exponential cone representation. The
        default value of method is 'soc'.
        
    Returns
    -------
    expression
        The expression returend as the p-norm of the input affine expression.
    """

    return expr.norm(degree=degree, method=method)


def gmean(expr, beta=None, axis=None):
    """
    Return the weighted geometric mean of along the specified axis in the form
    of:

        (prod(expr_i^beta_i))^(1/sum(beta_i))

    where expr is the input affine expression, and beta is a vector of
    weights. If beta is not provided, it is assumed to be a vector of ones.

    Parameters
    ----------
    expr : expression
        An array of expressions to conduct the weighted geometric mean
        operation.
    beta : list, array-like, or None, optional
        An constant weights for the geometric mean. If None, it is 
        assumed to be a vector of ones. The default value is None.
    axis : int, or None, optional
        The axis along which to compute the geometric mean. If None, the
        geometric mean is computed over the entire array. The default 
        value is None.

    Returns
    -------
    expression
        A concave expression representing the weighted geometric mean of the
        input affine expression along the specified axis.
    """

    return expr.gmean(beta=beta, axis=axis)


def power(expr, p, q=1):
    """
    Return an elementwise power expression.

    Parameters
    ----------
    expr : expression
        The input expression.
    p : Real or array-like
        The numerator of the power exponent.
    q : Real or array-like, or optional
        The denominator of the power exponent. Default is 1.

    Returns
    -------
    expression
        The expression returned by the corresponding method.
    
    Notes
    -----
    The value of p/q must be no smaller than one, otherwise the convexity of
    the function changes and there will be a ValueError.
    """

    return expr.power(p, q=q)


def rootdet(expr):
    """
    Return the n-th root of the determinant of a square matrix expression,
    where n is the dimension of the square matrix.
    
    Returns
    -------
    rsome.demod.Convex
                

    Parameters
    ----------
    expr : expression
        The square matrix expression (2-D array).

    Returns
    -------
    expression
        A concave expression representing the n-th root of the determinant of
        the square matrix expression.
    """

    return expr.rootdet()


def expcone(inner, outer, scale):
    """
    Return elementwise exponential cone constraints of the form:
            
        scale_i * exp(inner_i / scale_i) <= outer_i
    
    where inner is an input array of affine expressions, scale and outer are
    the scaling and right-hand-side arrays of the constraints.
    
    Parameters
    ----------
    inner expression, array-like, or Real:
        An input array of affine expressions on the left-hand-side of the
        exponential cone constraints.
    outer : expression, array-like, or Real
        An array of affine expressions or constants on the right-hand side of
        the exponential cone constraints.
    scale : expression, array-like, or Real
        An array of affine expressions or positive constants for scaling on the
        left-hand-side of the exponential cone constraints.

    Returns
    -------
    constraint
        A collection of exponential cone constraints.
    """

    if isinstance(inner, (Real, np.ndarray)):
        return inner <= outer.plog(scale)
    else:
        return inner.pexp(scale) <= outer


def pexp(expr, scale):
    """
    Return elementwise perspective exponential operations in the form of:
                    
        scale_i * exp(inner_i / scale_i)
            
    where inner is an input array of affine expressions, and scale is an array
    of positive values or expressions for scaling.
    
    Parameters
    ----------
    scale : expression, array-lie, or Real
        An array of affine expressions or positive constants for scaling in the
        perspective exponential function.
    
    Returns
    -------
    expression
        A convex expression representing the elementwise perspective
        exponential function of the input array.
    """

    return expr.pexp(scale)


def exp(expr):
    """
    Return the elementwise exponential of an expression.

    Parameters
    ----------
    expr : expression
        The input array of expressions.

    Returns
    -------
    expression
        The expression returned by the elementwise exponential operations.
    """

    return expr.pexp(1)


def plog(expr, scale):
    """
    Return elementwise perspective logarithm operations of the form:
            
        scale_i * log(inner_i / scale_i)
    
    where inner is an input array of affine expressions, and scale is an
    array of positive values or expressions for scaling.
    
    Parameters
    ----------
    scale : expression, array-lie, or Real
        An array of affine expressions or positive constants for scaling in the
        perspective logarithm function.
            
    Returns
    -------
    expression
        A concave expression representing the elementwise perspective logarithm
        function of the input array.
    """

    return expr.plog(scale)


def log(expr):
    """
    Return the elementwise natural logarithm of an expression.

    Parameters
    ----------
    expr : expression
        The input array of expressions.

    Returns
    -------
    expression
        The expression returned by the elementwise natural logarithm
        operations.
    """

    return expr.plog(1)


def entropy(expr):
    """
    Return the elementwise entropy function of the input affine expression in
    the form of:
            
        - sum(inner_i * log(inner_i))
    
    where inner is a 1-D array of affine expressions.

    Parameters
    ----------
    expr : expression
        The input 1-D array of affine expressions.
    
    Returns
    -------
    expression
        A concave expression returned by the entropy function of the input
        array of affine expressions.
    """

    return expr.entropy()


def softplus(expr):
    """
    Return the elementwise softplus function of the input affine expression
    in the form of:
            
        log(1 + exp(inner))
    
    where inner is the input affine expression.

    Parameters
    ----------
    expr : expression
        The input array of affine expressions.
    
    Returns
    -------
    expression
        A convex expression returned by the elementwise softplus function of
        the input array.
    """

    return expr.softplus()


def kldiv(expr, p):
    """
    Return the Kullback-Leibler divergence from ``expr`` to ``p``:

        D_KL(expr || p) = sum(expr_i * log(expr_i / p_i))

    where ``expr`` and ``p`` are one-dimensional probability vectors. The
    reference vector ``p`` must be positive wherever ``expr`` is positive.
    The result is convex in ``expr`` when ``p`` is fixed.

    Parameters
    ----------
    expr : expression or array-like
        The first probability vector.
    p : expression or array-like
        The reference probability vector.

    Returns
    -------
    expression
        A convex expression for the Kullback-Leibler divergence.
    """

    return expr.kldiv(p)

def schur(Amat, Bmat, Cmat):
    """
    Return a Schur complement constraint of the form:
    
        [ A    B ]
        [ B.T  C ] >> 0
            
    Parameters
    ----------
    Amat : expression
        The matrix A in the Schur complement constraint. It must be a square
        2-D array that has the same number of rows as B.
    Bmat : expression, array-lie, or Real
        The matrix B in the Schur complement constraint. It must be 2-D  array
        that has the same number of rows as A, or a 1-D array with the length
        to be the same as the number of rows of A.
    Cmat : expression, array-lie, or Real
        The matrix C in the Schur complement constraint. It must be a square
        2-D array that has the same number of rows as B, or a scalar if the
        column number of B is 1.

    Returns
    -------
    constraint
        A Schur complement constraint of the form [A, B; B.T, C] >> 0.
    """

    return Amat.schur(Bmat, Cmat)


def fvec(items):
    """
    Return a new vector expression that represents the concatenation of a
    collection of flattened expressions or values.

    Parameters
    ----------
    items : list or tuple
        The expressions or values to be flattened and concatenated.

    Returns
    -------
    expression
        A new expression representing the concatenation of the flattened input
        expressions or values. This new expression is a vector (1-D array).
    
    Notes
    -----
    The fconcat function is much more efficient than concatenating items in a
    list using the built-in np.concatenate function, in terms of computational
    time and memory requirement.
    """

    terms = []
    size = sum([1 if isinstance(item, Real) else item.size for item in items])

    first = 0

    for item in items:
        if isinstance(item, Real):
            item = np.array([item])

        size_increase = item.size
        if isinstance(item, np.ndarray):
            term = np.zeros(size)
            term[first:first+size_increase] = item.flatten()
        elif isinstance(item, Expr):
            i = np.arange(first, first+size_increase, dtype=int)
            j = np.arange(size_increase, dtype=int)
            coef = csr_matrix((np.ones(size_increase), (i, j)),
                              shape=(size, size_increase))
            term = coef @ item.flatten()
        else:
            raise TypeError(f"Unsupported data type: {type(item)}.")

        terms.append(term)
        first += size_increase

    return sumof(terms)