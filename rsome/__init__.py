from . import ro
from . import dro
from .math import rosum as sum
from .math import *
from .solvers import *


def E(expr):
    """
    Return the expectation of a random variable or the worst-case expectation
    of a DRO expression.

    Parameters
    ----------
    expr : expression
        The input array of expressions.

    Return
    ------
    expression
        If the input is an array of random variables, return the mean of the
        random variables for defining the ambiguity set.
        If the input is an array of DRO expression, return the worst-case
        expectation over an ambiguity set for defining DRO cosntraints.
    """

    return expr.E()
