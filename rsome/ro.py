import numpy as np
from scipy.sparse import coo_matrix
from collections.abc import Iterable
from numbers import Real

from .gcp import GCProg
from .demod import Model as DetModel
from .demod import Expr, Convex
from .demod import Constr, PWConstr, LinMatConstr, SchurConstr
from .demod import Orthant, SOCone, RSOCone, IPCone, ExpoCone
from .subroutines import *


class Model:
    """
    A class representing a robust optimization model.
    """

    def __init__(self, top=None):
        """
        Create a robust optimization model.

        Parameters
        ----------
        top : Model, optional
            The top-level model that contains this robust optimization model.
            If None, this model is considered the top-level model.
        """

        self.top = top
        self.decision = DetModel(top=self)
        self.dvar_exprs = []
        
        self.uncertain = DetModel(top=self)
        self.random = []
        self.adjustable = []
        self.rdim = 0
        self.adim = 0

        self.obj = None
        self.objvar = None
        self.support = None
        self.sign = None
        self.ro_constrs = []

        self.primal = None
        self.dual = None
        self.solution = None

    def to_roexpr(self, expr, is_biaffine=False):
        """
        Convert a deterministic expression to an affine or biaffine expression
        of decision variables in the robust optimization model.

        Parameters
        ----------
        expr : Expr
            The deterministic expression to be converted.
        is_biaffine : bool, optional
            Whether the expression is biaffine in random variables.
            Default is False.
        """

        if expr.method == 'var':
            method = 'dvar'
            inputs = [expr]
            params = {'adapt': []}
        else:
            method = expr.method
            inputs = expr.inputs
            params = expr.params

        return ROExpr(self, expr.model, expr.shape, method,
                      inputs, expr.cvx, params, is_biaffine)

    def dvar(self, shape=(), vtype='C', name=None):
        """
        Return a decision variable defined for the robust optimization model.

        Parameters
        ----------
        shape : tuple, optional
            The shape of the decision variable. Default is () (scalar).
        vtype : str, optional
            The type of the decision variable. 'C' for continuous, 'I' for 
            general integer, and 'B' for binary. Default is 'C'.
        name : str, optional
            The name of the decision variable. Default is None.
        
        Returns
        -------
        var_expr : rsome.ro.ROExpr
            An array of the decision variable in the robust optimization model.
        
        Notes
        -----
        All decision variables are initially defined to be non-adaptive. To
        make a decision variable adaptive, use the `adapt` method of the
        `ROExpr` class.
        """

        var_expr = self.to_roexpr(self.decision.var(shape, vtype, name))
        var_expr.params['adapt_mat'] = None
        self.dvar_exprs.append(var_expr)

        return var_expr

    def rvar(self, shape=(), name=None):
        """
        Return a random variable defined for the robust optimization model.

        Parameters
        ----------
        shape : tuple, optional
            The shape of the random variable. Default is () (scalar).
        name : str, optional
            The name of the random variable. Default is None.
        
        Returns
        -------
        var_expr : rsome.demod.Expr
            An array of the random variable in the robust optimization model.
        """

        var_expr = self.uncertain.var(shape, 'C', name)
        self.random.append(var_expr)
        self.rdim += var_expr.size

        return var_expr
    
    def coef(self, shape=(), name=None):
        """
        Return an array of adjustable coefficient variables defined for the
        robust optimization model.

        Parameters
        ----------
        shape : tuple, optional
            The shape of the adjustable coefficient variable. Default is ()
            (scalar).
        name : str, optional
            The name of the adjustable coefficient variable. Default is None.
        
        Returns
        -------
        var_expr : rsome.demod.Expr
            An array of the adjustable coefficient variable in the robust
            optimization model. They may appear in the linear coefficients or
            constant terms in the affine expressions of decision variables.
        """

        var_expr = self.uncertain.var(shape, 'C', name)
        var_expr.disable_cvx = True
        var_expr.simple_expr = True
        self.adjustable.append(var_expr)
        self.adim += var_expr.size

        return var_expr
    
    def def_obj(self, obj, sign, forall=None):
        """
        Define the objective function for the robust optimization model.

        Parameters
        ----------
        obj : rsome.ro.ROExpr or numeric scalar
            The objective function expression to be minimized or maximized.
        sign : int
            The sign of the objective function. 1 for minimizing the 
            objective, and -1 for maximizing the objective.
        forall : tuple or constraints of random variables, optional
            Constraints used to specify an uncertainty set for the biaffine
            objective function, or the entire robust optimization model. If
            None, the uncertainty set is unbounded.
        
        Notes
        -----
        The objective must be a scalar (a variable, an expression or array
        with size one, or a real number). It must be affine, biaffine, or
        convex for minimization and concave for maximization.
        """

        adjust = False
        if forall is None and not hasattr(obj, 'pieces'):
            if isinstance(obj, ROExpr):
                if obj.is_biaffine:
                    self.supp_program(())
                    biaffine_expr = obj.to_biaffine()
                    if not biaffine_expr.adjustable_affine:
                        raise RuntimeError('Uncertainty set is undefined')
                    adjust = True

            if sign == 1:
                self.minmax(obj) if adjust else self.decision.min(obj)
            else:
                self.maxmin(obj) if adjust else self.decision.max(obj)
        else:
            if forall is not None:
                self.support = self.supp_program(forall)
            if self.objvar is None:
                self.objvar = self.decision.var()        
            
            if sign == 1:
                self.decision.min(self.objvar)
                obj_constr = self.objvar >= obj
            else:
                self.decision.max(self.objvar)
                obj_constr = self.objvar <= obj
            self.st(obj_constr)

    def min(self, obj):
        """
        Define the objective function for minimization in the robust
        optimization model.

        Parameters
        ----------
        obj : rsome.ro.ROExpr or numeric scalar
            The objective function expression to be minimized.
        
        Notes
        -----
        The objective must be a scalar (a variable, an expression or array
        with size one, or a real number). The objective function must be convex
        (or affine).
        """

        self.def_obj(obj, 1)

    def max(self, obj):
        """
        Define the objective function for maximization in the robust
        optimization model.

        Parameters
        ----------
        obj : rsome.ro.ROExpr or numeric scalar
            The objective function expression to be maximized.
        
        Notes
        -----
        The objective must be a scalar (a variable, an expression or array
        with size one, or a real number). The objective function must be
        concave (or affine).
        """

        self.def_obj(obj, -1)

    def supp_program(self, uset, rdim=None, variables=None, reduce=True):
        """
        Convert the uncertainty set defined by a collection of constraints
        into an `rsome.gcp.GCProg` object that represents the dual of the
        uncertainty set.

        Parameters
        ----------
        uset : Iterable of constraints or a single constraint
            The constraints that define the uncertainty set.
        rdim : int, optional
            The dimension of the random variables. If None, it will be set to
            the current dimension of the random variables in the model.
        variables : list, optional
            The list of random variables in the uncertainty set. If None, it 
            will be set to the current adjustable and random variables in the
            model.
        reduce : bool, optional
            Whether to reduce the number of auxiliary variables and constraints
            in the dual of the uncertainty set, using the self-dual property
            of the second-order cone constraints. Default is True.
        
        Returns
        -------
        support : rsome.gcp.GCProg
            The dual of the uncertainty set represented as a `GCProg` object.
        """

        if variables is None:
            variables = self.adjustable + self.random
        if rdim is not None:
            self.rdim = rdim
        
        self.uncertain.reset(variables)
        self.uncertain.max(0)

        constrs = []
        if isinstance(uset, Iterable):
            constrs.extend(uset)
        else:
            constrs.append(uset)
        for constr in constrs:
            if isinstance(constr, SchurConstr):
                simple_expr = all([item.simple_expr 
                                   for item in [constr.A, constr.B, constr.C]
                                   if isinstance(item, Expr)])
            elif not isinstance(constr, (SOCone, ExpoCone, Orthant)):
                simple_expr = constr.expr.simple_expr
            else:
                simple_expr = False
            if simple_expr:
                err = "The uncertainty set is not properly defined."
                raise ValueError(err)
            
        self.uncertain.st(*constrs)

        return self.uncertain.do_math(primal=False, reduce=reduce)

    def minmax(self, obj, forall=()):
        """
        Minimize the objective function under the worst-case realization over
        the uncertainty set defined by the constraints in `forall`.

        Parameters
        ----------
        obj : rsome.ro.ROExpr or numeric scalar
            The objective function expression to be minimized.
        forall : tuple or constraints of random variables
            Constraints used to specify an uncertainty set for the biaffine
            objective function, or the entire robust optimization model. The
            default is an empty tuple, which indicates that the uncertainty set
            is the entire real space of the random variables.
        """

        self.def_obj(obj, 1, forall)

    def maxmin(self, obj, forall=()):
        """
        Maximize the objective function under the worst-case realization over
        the uncertainty set defined by the constraints in `forall`.

        Parameters
        ----------
        obj : rsome.ro.ROExpr or numeric scalar
            The objective function expression to be maximized.
        forall : tuple or constraints of random variables
            Constraints used to specify an uncertainty set for the biaffine
            objective function, or the entire robust optimization model. The
            default is an empty tuple, which indicates that the uncertainty set
            is the entire real space of the random variables.
        """

        self.def_obj(obj, -1, forall)

    def st(self, *args, forall=None):
        """
        Add constraints to the robust optimization model.

        Parameters
        ----------
        *args : constraints
            The constraints to be added to the robust optimization model.
        forall : tuple or constraints of random variables, optional
            Constraints used to specify an uncertainty set for the added
            biaffine constraints. If None, the uncertainty set is unbounded.
        
        Notes
        -----
        For the added biaffine constraints, the uncertainty set defined by the
        `forall` parameter overwrites the uncertainty set defined by the
        `def_obj()`, `minmax()`, and `maxmin()` functions.
        """

        if self.primal is not None:
            raise RuntimeError(
                "Cannot add more constraints to a solved or "
                "formulated model."
            )

        support = None if forall is None else self.supp_program(forall)

        all_args = []
        for arg in args:
            if isinstance(arg, PWConstr):
                all_args.extend([expr <= 0 for expr in arg.expr.pieces])
            else:
                all_args.append(arg)

        for arg in all_args:
            if isinstance(arg, Iterable) and not isinstance(arg, str):
                self.st(*arg, forall=forall)
                continue
            if isinstance(arg, ROConstr):
                if arg.expr.is_biaffine:
                    if arg.support is None:
                        arg.support = support
                    self.ro_constrs.append(arg)
                    continue
            self.decision.st(arg)

    def do_math(self, primal=True):
        """
        Return a convex conic optimization program that represents the
        counterpart of the robust optimization model.

        Parameters
        ----------
        primal : bool, optional
            Whether to return the primal or dual model. Default is True.

        Returns
        -------
        model : rsome.gcp.GCProg
            A convex conic optimization model that represents the robust
            optimization model.
        """

        if not self.primal:
            for constr in self.ro_constrs:
                constr.rc_constrs = constr.to_rc()
                self.decision.st(*constr.rc_constrs)
            self.primal = self.decision.do_math()
        
        if primal:
            return self.primal
        else:
            self.dual = self.decision.do_math(primal=False)
            return self.dual

    def solve(self, solver=None, display=True, log=False, params={}):
        """
        Solve the robust optimization model, and update the solution of the
        decision variables and the solution results.

        Parameters
        ----------
        solver : str, optional
            The solver to be used for solving the robust optimization model. If
            unspecified, a default solver will be selected based on the model's
            properties.
        display : bool, optional
            If True, the solution status and time will be displayed.
        log : bool, optional
            If True, the solver log will be displayed.
        params : dict, optional
            The parameters to be passed to the solver. The keys of the 
            dictionary should be the names of the parameters, and the values 
            should be the values of the parameters.
        """

        formula = self.do_math().copy()
        adim = self.adim

        if adim > 0:
            coef_list = self.adjustable
            coef_array = np.zeros(self.adim)
            if self.ro_constrs:
                for coef in coef_list:
                    if coef.value is None:
                        raise RuntimeError('Coefficient values are not set.')
                    coef_format = coef.format()
                    cvec = coef.value.flatten()
                    coef_array[coef_format.first:coef_format.last] = cvec
            for constr in self.ro_constrs:
                support = constr.support
                zcol, zrow = constr.expr.size, formula.linear.shape[1]
                if not constr.expr.disable_cvx:
                    delta_linear = csr_matrix(np.zeros((zcol, zrow)))
                    delta_const = np.zeros(zcol)
                else:
                    biaffine = constr.expr.to_biaffine()
                    delta_affine = (
                        biaffine.rand_affine[..., :adim] @
                        (coef_array - 1)
                    )
                    if isinstance(delta_affine, Expr):
                        delta_affine = delta_affine.format()
                        delta_linear = delta_affine.linear
                        delta_const = delta_affine.const
                    else:
                        delta_linear = csr_matrix(np.zeros((zcol, zrow)))
                        delta_const = delta_affine

                if constr.rc_dual is not None:
                    linear_sparse = support.linear[:adim]
                    if linear_sparse.nnz > 0:
                        delta_obj = (
                            (coef_array - 1) @ 
                            linear_sparse.toarray() @ 
                            constr.rc_dual
                        ).format()
                        delta_linear += delta_obj.linear
             
                target_constr = constr.rc_constrs[0].gcp[0]
                last = target_constr.last
                size = target_constr.linear.shape[0]
            
                if delta_linear.nnz > 0:
                    new_linear = formula.linear.tolil()
                    new_linear[last-size:last, :] += delta_linear.tolil()
                    formula.linear = new_linear.tocsr()
                if (delta_const != 0).any():
                    formula.const[last-size:last] -= delta_const.flatten()

        self.solution = formula.solve(solver, display, log, params)
        self.decision.solution = self.solution
        self.decision.fmodel.solution = self.solution

    def get(self):
        """
        Return the objective value of the model.

        Returns
        -------
        objval : float
            The objective value of the model.
        """

        return self.decision.get()

    def ro_sumof(self, items, is_biaffine=False, sumnum=False):
        """
        Return a ROExpr object that represents the sum of the input expressions
        stored in an iterable data structure.

        Parameters
        ----------
        items : Iterable of expressions
            The expressions to be summed, stored in an iterable data structure.
        is_biaffine : bool, optional
            If True, the input expressions are biaffine. Default is False.
        sumnum : bool, optional
            Whether to return a scalar if the input expressions are all numeric
            values. Default is False.

        Returns
        -------
        sumexpr : rsome.ro.ROExpr
            An object that represents the sum of the input expressions.   
        """

        shape = np.broadcast_shapes(*(item.shape for item in items
                                      if not isinstance(item, Real)))
        items_copy = list(items)
        for i, item in enumerate(items):
            if isinstance(item, Expr):
                if self.uncertain is item.model:
                    dvar = self.dvar_exprs[0].reshape(-1)
                    items_copy[i] = item + 0*dvar[0]

        if sumnum:
            if all(isinstance(item, (Real, np.ndarray)) for item in items):
                return sum(items)

        return ROExpr(
            self, self.decision, shape,
            method='sumof', inputs=items_copy, cvx=0, is_biaffine=is_biaffine
        )
    
    def add_roconstr(self, roconstr, supp_constr,
                     rdim, randvars,
                     reduce=False):
        """
        Add a robust optimization constraint to the model.

        Parameters
        ----------
        roconstr : rsome.ro.ROConstr
            The robust optimization constraint to be added.
        supp_constr : tuple or constraints of random variables
            Constraints used to specify an uncertainty set for the added robust
            optimization constraint.
        rdim : int
            The dimension of the random variables.
        randvars : tuple or random variables
            The random variables to be used in defining the uncertainty set of 
            robust optimization constraint.
        reduce : bool, optional
            If True, the dual form of the model will be reformulated to reduce
            auxiliary variables and linear constraints related to second-order
            cones.

        Returns
        -------
        roconstr : rsome.ro.ROConstr
            The constraints added to the robust optimization model.
        """

        if supp_constr is not None:
            roconstr.support = self.supp_program(supp_constr,
                                                 rdim=rdim, variables=randvars,
                                                 reduce=reduce)
            roconstr.rdim = rdim
        
        return roconstr


class ROExpr(Expr):
    """
    A class representing an affine/convex/concave expression of decision
    variables, or a biaffine expression of decision and random variables in a
    robust optimization model.
    """

    def __init__(self, top, model, shape, method,
                 inputs=[], cvx=0, params={}, is_biaffine=False):
        """
        Create an affine/convex/concave expression of decision variables, or a
        biaffine expression of decision and random variables in a robust
        optimization model.

        Parameters
        ----------
        top : Model
            The robust optimization model that contains this expression.
        model : rsome.demod.Model
            The deterministic model that contains the decision variables in
            this expression.
        shape : tuple
            The shape of the expression.
        method : str
            The method used to construct the expression. It can be 'dvar' for
            decision variables, 'sumof' for summation of expressions, or any
            other method defined in the `Expr` class.
        inputs : list, optional
            The input expressions used to construct this expression. Default is
            an empty list.
        cvx : int, optional
            The convexity of the expression. 1 for convex, -1 for concave, and
            0 for affine. Default is 0.
        params : dict, optional
            The parameters used to construct the expression. Default is an
            empty dictionary.
        is_biaffine : bool, optional
            Whether the expression is biaffine in random variables. Default is
            False.
        """

        super().__init__(model, shape, method, inputs, cvx, params)

        self.top = top
        self.pair = top.uncertain
        self.is_biaffine = is_biaffine
        self.biaffine = None

    def __repr__(self):

        if self.is_biaffine:
            if self.shape == ():
                expr_dim = 'a'
            else:
                expr_dim = 'x'.join([str(dim) for dim in self.shape])
            suffix = 's' if self.size > 1 else ''
            return f"{expr_dim} biaffine expression{suffix}"
        elif self.method == 'dvar':
            return self.inputs[0].__repr__()
        else:
            return super().__repr__()
    
    def format(self, to_affine=False):
        """
        Return the affine or conic expression of decision variables in the
        robust optimization model.

        Parameters
        ----------
        to_affine : bool, optional
            If True, return the affine expression of decision variables. If
            False, return the decision variable itself. It has no effect when
            the expression is not a decision variable. Default is False.
        """

        if self.fmt is not None:
            return self.fmt.to_affine() if to_affine else self.fmt
        
        if self.method == 'dvar':
            self.fmt = self.inputs[0].format()
            return self.fmt.to_affine() if to_affine else self.fmt
        else:
            return super().format(to_affine)
    
    def to_biaffine(self, advar=True):
        """
        Return the biaffine expression of decision and random variables, as the
        result of different operations and transformations.

        Parameters
        ----------
        advar : bool, optional
            If True, the biaffine expression is adjustable with respect to the
            coefficient variables. If False, the affine expression is not
            adjustable. Default is True.
        """

        if self.biaffine is not None:
            return self.biaffine

        if not self.is_biaffine:
            self.biaffine =  Biaffine(self.model,
                                      np.zeros(self.shape + (1,)), self,
                                      True)
        else:
            if self.method == 'dvar':
                if advar:
                    top = self.model.top
                    adim = top.adim
                    zdim = top.rdim + adim
                    affine = self.inputs[0]
                    adapt_vec = self.adapt_mat().flatten()
                    idx = np.where(adapt_vec)[0]
                    dim, nc = len(adapt_vec), len(idx)
                    tmat = coo_matrix((np.ones(nc), (idx, np.arange(nc))),
                                      shape=(dim, nc))
                    coef = top.decision.var(nc)
                    self.params['coef'] = coef
                    rand_affine = (tmat @ coef).reshape(self.shape + (zdim,))
                    affine = self.inputs[0]
                else:
                    rand_affine = np.zeros(self.shape + (1,))
                    affine = self.inputs[0]
                self.biaffine = Biaffine(self.model, rand_affine, affine)
            elif self.method == 'sumof':
                rand_affine_items = []
                affine_items = []
                adjustable_affine = False
                for item in self.inputs:
                    if isinstance(item, ROExpr):
                        biaffine_item = item.to_biaffine(advar)
                        rand_affine_items.append(biaffine_item.rand_affine)
                        affine_items.append(biaffine_item.affine)
                        adjustable_affine = (
                            adjustable_affine or
                            biaffine_item.adjustable_affine
                        )
                    else:
                        affine_items.append(item)
                top = self.model.top
                self.biaffine = Biaffine(
                    self.model,
                    top.ro_sumof(rand_affine_items, sumnum=True),
                    top.ro_sumof(affine_items, sumnum=True),
                    adjustable_affine
                )
            elif self.method == 'ro__add__':
                self.biaffine = (
                    self.inputs[0].to_biaffine(advar) +
                    self.inputs[1]
                )
            elif self.method[:2] == 'ro':
                rdim, adim = self.model.top.rdim, self.model.top.adim
                zdim = rdim + adim
                decexpr = self.inputs[0]
                randexpr = self.inputs[1].format(True)
                adjustable_affine = False
                if adim > 0:
                    ro_linear = randexpr.linear[:, adim:]
                    if not (ro_linear.data != 0).any():
                        adjustable_affine = True
                if self.method == 'ro__mul__':
                    ndr_linear = randexpr.linear[:, :zdim].toarray()
                    rand_linear = ndr_linear.reshape(randexpr.shape + (-1,))
                    ndd_expr = decexpr.reshape(decexpr.shape + (1,))
                    rand_affine = ndd_expr * rand_linear
                    affine = randexpr.const * decexpr                    
                    return Biaffine(self.model,
                                    rand_affine, affine,
                                    adjustable_affine)
                elif self.method == 'ro__matmul__':
                    if len(randexpr.shape) == 1:
                        right_shape = randexpr.shape + (1, zdim)
                        num_axis = 2
                    else:
                        right_shape = randexpr.shape + (zdim,)
                        num_axis = 1
                    ndr_linear = randexpr.linear[:, :zdim].toarray()
                    right = ndr_linear.reshape(right_shape)
                    left = decexpr.reshape(decexpr.shape + (1, 1))
                    multiple = left * right
                    ndim = len(multiple.shape)
                    sum_axis = tuple(range(ndim)[-3:-3+num_axis])
                    rand_affine = multiple.sum(axis=sum_axis)
                    affine = decexpr @ randexpr.const
                    self.biaffine = Biaffine(self.model,
                                             rand_affine, affine,
                                             adjustable_affine)
                elif self.method == 'ro__rmatmul__':
                    if len(decexpr.shape) == 1:
                        right_shape = decexpr.shape + (1, 1)
                        num_axis = 2
                    else:
                        right_shape = decexpr.shape + (1,)
                        num_axis = 1
                    ndr_linear = randexpr.linear[:, :zdim].toarray()
                    left = ndr_linear.reshape(randexpr.shape + (1, zdim))
                    right = decexpr.reshape(right_shape)
                    multiple = left * right
                    ndim = len(multiple.shape)
                    sum_axis = tuple(range(ndim)[-3:-3+num_axis])
                    rand_affine = multiple.sum(axis=sum_axis)
                    affine = randexpr.const @ decexpr
                    self.biaffine = Biaffine(self.model,
                                             rand_affine, affine,
                                             adjustable_affine)
            elif self.method == '__getitem__':
                roexpr = self.inputs[0].to_biaffine(advar)
                item = self.params['item']
                if not isinstance(item, tuple):
                    item = (item,)
                affine = roexpr.affine[item]
                full_items = item + (slice(None, None, None),)
                rand_affine = roexpr.rand_affine[full_items]
                self.biaffine = Biaffine(self.model,
                                         rand_affine, affine,
                                         roexpr.adjustable_affine)
            elif self.method == 'sum':
                roexpr = self.inputs[0].to_biaffine(advar)
                affine = roexpr.affine.sum(axis=self.params['axis'])
                if self.params['axis'] is None:
                    axis = tuple(range(roexpr.rand_affine.ndim - 1))
                    rand_affine = roexpr.rand_affine.sum(axis=axis)[None, :]
                else:
                    axis = self.params['axis']
                    if isinstance(axis, int):
                        axis = (axis,)
                    axis = tuple(ax if ax >= 0 else ax + self.ndim
                                 for ax in axis)
                    rand_affine = roexpr.rand_affine.sum(axis=axis)
                self.biaffine = Biaffine(self.model,
                                         rand_affine, affine,
                                         roexpr.adjustable_affine)
            elif self.method == 'cumsum':
                roexpr = self.inputs[0].to_biaffine(advar)
                affine = roexpr.affine.cumsum(axis=self.params['axis'])
                if self.params['axis'] is None:
                    rdim = roexpr.rand_affine.shape[-1]
                    shape = (-1, rdim)
                    reshaped_rand_affine = roexpr.rand_affine.reshape(shape)
                    rand_affine = reshaped_rand_affine.cumsum(axis=0)
                else:
                    axis = self.params['axis']
                    if axis < 0:
                        axis += self.ndim   
                    rand_affine = roexpr.rand_affine.cumsum(axis=axis)
                
                self.biaffine = Biaffine(self.model,
                                         rand_affine, affine,
                                         roexpr.adjustable_affine)
            elif self.method == 'reshape':
                zdim = self.model.top.rdim + self.model.top.adim
                new_shape = self.params['shape']
                roexpr = self.inputs[0].to_biaffine(advar)
                affine = roexpr.affine.reshape(new_shape)
                rand_affine = roexpr.rand_affine.reshape(new_shape + (zdim,))
                self.biaffine = Biaffine(self.model,
                                         rand_affine, affine,
                                         roexpr.adjustable_affine)
            elif self.method == 'diag':
                roexpr = self.inputs[0].to_biaffine(advar)
                affine = roexpr.affine.diag(True)
                multiplier = np.zeros(self.shape)
                dim = min(self.shape)
                multiplier[range(dim), range(dim)] = 1
                rand_affine = roexpr.rand_affine * multiplier[:, :, None]
                self.biaffine = Biaffine(self.model,
                                         rand_affine, affine,
                                         roexpr.adjustable_affine)
            elif self.method in ['tril', 'triu']:
                k = self.params['k']
                func = getattr(np, self.method)
                roexpr = self.inputs[0].to_biaffine(advar)
                affine = getattr(roexpr.affine, self.method)(k)
                tri = func(np.ones(self.shape), k=k)
                multiplier = tri.reshape(self.shape + (1,))
                rand_affine = roexpr.rand_affine * multiplier
                self.biaffine = Biaffine(self.model,
                                         rand_affine, affine,
                                         roexpr.adjustable_affine)
            else:
                term0 = self.inputs[0].to_biaffine(advar)
                term1 = self.inputs[1]
                term1 = (
                    term1.to_biaffine(advar)
                    if isinstance(term1, ROExpr)
                    else term1
                )
                self.biaffine = getattr(term0, self.method)(term1)
            
        return self.biaffine
    
    def adapt_mat(self):
        """
        Return a boolean matrix indicating the affine dependence between
        decision and random variables.

        Returns
        -------
        adapt_mat : numpy.ndarray
            A boolean matrix indicating the affine dependence between
            decision and random variables. The rows correspond to decision
            variables and the columns correspond to random variables. The 
            corresponding entry is True if the decision variable is affinely
            dependent on the random variable, otherwise False.
        """

        if self.params['adapt_mat'] is None:
            zdim = self.model.top.rdim + self.model.top.adim
            mat = np.zeros((self.size, zdim), dtype=bool)
            for randvar, (i, j), _ in self.params['adapt']:
                mat[i, randvar.format().first + j] = True
            self.params['adapt_mat'] = mat
        
        return self.params['adapt_mat']

    def adapt_vec(self):

        if 'adapt_mat' in self.params:
            if self.params['adapt_mat'] is None:
                return np.zeros(self.model.top.rdim, dtype=bool)
            else:
                return self.params['adapt_mat'].any(axis=0)
        else:
            dvec = np.zeros(self.model.top.rdim, dtype=bool)
            for expr in self.inputs:
                if isinstance(expr, ROExpr):
                    dvec |= expr.adapt_vec()
            return dvec

    def get(self, rvar=None):
        """
        Return the optimal solution of the decision variables or coefficients
        of the affine recourse decision variables in the robust optimization
        model.
        
        Parameters
        ----------
        rvar : ROExpr, optional
            The random variable to get the optimal coefficients of the affine
            recourse decision variables. Default is None.

        Returns
        -------
        values : numpy.ndarray
            If the decision variable is static and non-adaptive, then the 
            returned value is the optimal solution of the decision variables.
            If the decision variable is an affine recourse decision variable,
            return the optimal linear coefficients of the random variable
            `rvar` in the affine recourse decision variables. The shape of the
            coefficient array is a tuple that concatenates the decision shape
            and random variable shape. If `rvar` is None, the returned value
            the constant term of the affine recourse decision variables.
        """

        if self.is_biaffine:
            if self.biaffine is not None:
                biaffine = self.biaffine
            else:
                biaffine = self.to_biaffine()

            if rvar is None:
                return biaffine.affine.get()
            else:
                if not self.match_pair(rvar):
                    raise ValueError('The input can only be random variables.')
                if rvar.method != 'var':
                    raise ValueError('The input can only be random variables.')
                rfmt = rvar.fmt
                indices = list(range(rfmt.first, rfmt.first + rfmt.size))
                rand_affine = biaffine.rand_affine
                rand_affine_shape = (biaffine.size, rand_affine.shape[-1])
                rand_affine = rand_affine.reshape(rand_affine_shape)
                values = rand_affine[:, indices].get()
                return values.reshape(biaffine.shape + rvar.shape)
        elif self.method == 'dvar':
            return self.inputs[0].get()   
        else:
            return super().get()

    def __call__(self, *args):
        """
        Return the value of the expression under the specified random variable
        realizations.

        Parameters
        ----------
        *args : rsome.ro.ROConstr
            The equality constraints that specify the realized values of the
            random variables.
        
        Returns
        -------
        output : numpy.ndarray
            The value of the expression under the specified random variable
            realizations. The shape of the output is the same as the shape of
            the expression.
        
        Notes
        -----
        The specified random variable values must be given by equalities of
        random variables, and the all random variables that the expression
        depends on must be specified. Otherwise, a runtime error is raised.
        """

        rand_idx = []
        output = self.get()
        for arg in args:
            if isinstance(arg, Orthant):
                err = "Random variable values must be specified by equalities."
                raise RuntimeError(err)
            if arg.sense != 1:
                err = "Random variable values must be specified by equalities."
                raise RuntimeError(err)
            if not self.match_pair(arg.expr):
                err = "Unknown random variable for the adaptation."
                raise RuntimeError(err)
            rvar, ridx = arg.expr.inputs[0].var_item()
            if rvar is None:
                err = (
                    "Unsupported expression for specifying random variable "
                    "values."
                )
                raise RuntimeError(err)
            values = - arg.expr.inputs[1] * np.ones(arg.expr.shape)
            if values.shape != arg.expr.inputs[0].shape:
                err = "The shapes of variables and values do not match."
                raise ValueError(err)
            rvalue = np.zeros(rvar.size)
            rvalue[ridx] = values.flatten()
            output += self.get(rvar).reshape(self.shape + (-1,)) @ rvalue

            first = rvar.fmt.first
            idx = first + np.arange(rvar.size)[ridx]
            rand_idx.extend(idx)

        adapt_vec = self.adapt_vec()
        if sum(adapt_vec) - sum(adapt_vec[rand_idx]) > 0:
            err = "Not all dependent random variable values are specified."
            raise RuntimeError(err)

        return output

    def match_pair(self, other):
        """
        Check if the expression and the other expression are affine expressions
        of decision variables and random variables defined for the same model.

        Parameters
        ----------
        other : Expr
            The other expression to check if it is defined for the same model.
        
        Returns
        -------
        bool
            True if the expression and the other expression are affine
            expressions of decision variables and random variables defined for
            the same model, otherwise False.
        """

        if isinstance(other, Expr):
            if self.pair is other.model:
                if self.cvx != 0 or other.cvx != 0:
                    raise ValueError('Expression not supported.')
                return True

        return False
    
    def adapt(self, *args):
        """
        Add an adaptive relationship between the decision variable and the
        random variable.

        Parameters
        ----------
        args:
            The random variables that the decision variable is affinely
            dependent on.
        """

        if self.method == '__getitem__':
            decvar = self.inputs[0]
            decitem = self.params['item']
            idx = np.arange(decvar.size).reshape(decvar.shape)
            decidx = idx[decitem].flatten()
        else:
            decvar = self
            decitem = None
            decidx = np.arange(decvar.size)

        if decvar.method not in ['dvar', 'ewra']:
            err = "Adaptation can only be applied to decision variables."
            raise ValueError(err)
        if (np.array(decvar.inputs[0].params['vtype']) != 'C').any():
            err = "Adaptation cannot be applied to integer variables."
            raise ValueError(err)

        for randexpr in args:    
            if randexpr.disable_cvx:
                err = "Adaptation must be based on random variables."
                raise ValueError(err)

            if randexpr.method == '__getitem__':
                randvar = randexpr.inputs[0]
                randitem = randexpr.params['item']
                idx = np.arange(randvar.size).reshape(randvar.shape)
                randidx = idx[randitem].flatten()
            else:
                randvar = randexpr
                randitem = None
                randidx = np.arange(randvar.size)
            if randvar.method != 'var':
                err = "Adaptation must be based on random variables."
                raise ValueError(err)
            if decvar.pair is not randvar.model:
                err = "Decision and random variables do not match."
                raise ValueError(err)

            decvar.is_biaffine = True
            i = np.tile(decidx[:, None], (1, randidx.size)).flatten()
            j = np.tile(randidx, (decidx.size, 1)).flatten()

            adapt_item = (randvar, (i, j), (decitem, randitem))
            decvar.params['adapt'].append(adapt_item)

    @property
    def T(self):
        """
        Return the transpose of the expression.

        Returns
        -------
        rsome.ro.ROExpr
            The transpose of the expression.
        """

        return self.top.to_roexpr(super().T, self.is_biaffine)

    def __add__(self, other):

        if self.match_pair(other):
            shape = np.broadcast_shapes(self.shape, other.shape)
            model = self.model
            return ROExpr(model.top, model, shape, 'ro__add__',
                          inputs=[self, other], is_biaffine=True)

        is_biaffine = self.is_biaffine
        if is_biaffine and isinstance(other, Convex):
            err = (
                "Unsupported operation between biaffine expression and convex"
                "function."
            )
            raise TypeError(err)
        if isinstance(other, ROExpr):
            is_biaffine = is_biaffine or other.is_biaffine
        return self.top.to_roexpr(super().__add__(other), is_biaffine)

    def __radd__(self, other):

        return self + other

    def __mul__(self, other):

        if self.match_pair(other):
            shape = np.broadcast_shapes(self.shape, other.shape)
            model = self.model
            if self.is_biaffine:
                err = "The expression is bilinear in random variables."
                raise ValueError(err)
            return ROExpr(model.top, model, shape, 'ro__mul__',
                          inputs=[self, other], is_biaffine=True)
        is_biaffine = self.is_biaffine
        return self.top.to_roexpr(super().__mul__(other), is_biaffine)

    def __rmul__(self, other):

        return self * other

    def __matmul__(self, other):

        if self.match_pair(other):
            if self.is_biaffine:
                err = "The expression is bilinear in random variables."
                raise ValueError(err)
            shape = matmul_shape(self.shape, other.shape)
            model = self.model
            return ROExpr(model.top, model, shape, 'ro__matmul__',
                          inputs=[self, other], is_biaffine=True)
        is_biaffine = self.is_biaffine
        return self.top.to_roexpr(super().__matmul__(other), is_biaffine)

    def __rmatmul__(self, other):

        if self.match_pair(other):
            if self.is_biaffine:
                err = "The expression is bilinear in random variables."
                raise ValueError(err)
            shape = matmul_shape(other.shape, self.shape)
            model = self.model
            return ROExpr(model.top, model, shape, 'ro__rmatmul__',
                          inputs=[self, other], is_biaffine=True)
        is_biaffine = self.is_biaffine
        return self.top.to_roexpr(super().__rmatmul__(other), is_biaffine)

    def __le__(self, other):

        if self.is_biaffine:
            constr = Constr(super().__sub__(other), 0)
            return ROConstr(constr)
        else:
            constr = super().__le__(other)
            return constr

    def __ge__(self, other):

        if self.is_biaffine:
            constr = Constr(super().__rsub__(other), 0)
            return ROConstr(constr)
        else:
            constr = super().__ge__(other)
            return constr

    def __eq__(self, other):

        if self.is_biaffine:
            constr = Constr(super().__rsub__(other), 1)
            return ROConstr(constr)
        else:
            constr = super().__eq__(other)
            return constr

    def reshape(self, shape):
        """
        Reshape the expression.

        Parameters
        ----------
        shape : tuple
            The new shape of the expression.
        
        Returns
        -------
        rsome.ro.ROExpr
            The reshaped expression.
        """

        return self.top.to_roexpr(super().reshape(shape), self.is_biaffine)
    
    def diag(self, fill=False):
        """
        Return the diagonal elements of a matrix expression.
        
        Parameters
        ----------
        fill : bool, optional
            If True, it returns a square matrix with the diagonal elements 
            of the input matrix and zeros elsewhere. If False, it returns a 
            1-D array containing the diagonal elements. The default value is 
            False.
        
        Returns
        -------
        rsome.ro.ROExpr
            The diagonal elements of the matrix expression, either as a 1-D 
            array or as a square matrix with zeros non-diagonal elements, 
            depending on the value of the fill parameter
        """

        return self.top.to_roexpr(super().diag(fill), self.is_biaffine)
    
    def tril(self, k=0):
        """
        Return the lower triangular part of a matrix expression, with the
        specified diagonal offset.
        
        Parameters
        ----------
        k : int, optional
            The diagonal offset. If k = 0, it returns the lower triangular part
            of the matrix. If k > 0, it returns the lower triangular part above
            the k-th diagonal. If k < 0, it returns the lower triangular part
            below the k-th diagonal. The default value is 0.
        
        Returns
        -------
        rsome.ro.ROExpr
            The lower triangular part of the matrix expression, with the
            specified diagonal offset.
        """

        return self.top.to_roexpr(super().tril(k), self.is_biaffine)
    
    def triu(self, k=0):
        """
        Return the upper triangular part of a matrix expression, with the
        specified diagonal offset.
        
        Parameters
        ----------
        k : int, optional
            The diagonal offset. If k = 0, it returns the upper triangular part
            of the matrix. If k > 0, it returns the upper triangular part above
            the k-th diagonal. If k < 0, it returns the upper triangular part
            below the k-th diagonal. The default value is 0.
        
        Returns
        -------
        rsome.ro.ROExpr
            The upper triangular part of the matrix expression, with the
            specified diagonal offset.
        """

        return self.top.to_roexpr(super().triu(k), self.is_biaffine)

    def __getitem__(self, item):

        expr = super().__getitem__(item)
        is_biaffine = self.is_biaffine
        if self.method in ['dvar', 'ewar'] and is_biaffine:
            adapt_idx = []
            for _, (di, _), _ in self.params['adapt']:
                adapt_idx.extend(di)
            idx = set(np.arange(self.size).reshape(self.shape)[item].flatten())
            if len(idx.intersection(adapt_idx)) == 0:
                is_biaffine = False
        
        return self.top.to_roexpr(expr, is_biaffine)
    
    def sum(self, axis=None):
        """
        Return the sum of the expression along the specified axis.

        Parameters
        ----------
        axis : int or None, optional
            The axis along which to compute the sum. If None, the sum is
            computed over all elements. The default value is None.
        
        Returns
        -------
        rsome.ro.ROExpr
            An expression representing the sum of the input expression along
            the specified axis.
        """

        return self.top.to_roexpr(super().sum(axis), self.is_biaffine)

    def cumsum(self, axis=None):
        """
        Return the cumulative sum of the expression along the specified axis.

        Parameters
        ----------
        axis : int or None, optional
            The axis along which to compute the cumulative sum. The default
            (None) is to compute the cumsum over the flattened array.
        
        Returns
        -------
        rsome.ro.ROExpr
            An expression representing the cumulative sum of the input
            expression along the specified axis.
        """

        return self.top.to_roexpr(super().cumsum(axis), self.is_biaffine)


class ROConstr(Constr):
    """
    A class for representing robust constraints with biaffine expressions.
    """

    def __init__(self, constr, support=None):
        """
        Create a robust constraint that involves a biaffine expression.

        Parameters
        ----------
        constr : Constr
            The constraint to be converted into a robust constraint.
        support : rsome.gcp.GCProg
            The uncertainty set of the robust constraint, formatted as a convex
            conic optimization program.
        
        Returns
        -------
        ROConstr
            The robust constraint that involves a biaffine expression.
        """

        super().__init__(constr.expr, constr.sense)
        self.support = support
        self.rc_constrs = None
        self.rc_dual = None
        self.rdim = None

    def __repr__(self):

        if self.expr.is_biaffine:
            dim = self.expr.size
            suffix = 's' if self.expr.size > 1 else ''
            return f'{dim} robust constraint{suffix}'
        else:
            return super().__repr__()

    def forall(self, *args):
        """
        Define the support of random variables of the robust constraint.

        Parameters
        ----------
        *args : tuple
            Constraints of the random variables, used to define the uncertainty
            set of the robust constraint.
        
        Returns
        -------
        ROConstr
            The robust constraint with updated uncertainty set.
        """

        if self.support is not None:
            raise RuntimeError('Uncertainty set cannot be repeatedly defined.')

        for arg in args:
            if not isinstance(arg, (Constr, PWConstr, Orthant,
                                    LinMatConstr, SchurConstr,
                                    SOCone, RSOCone, IPCone, ExpoCone)):
                raise TypeError(
                    f"Unsupported data type ({type(arg).__name__}) for at "
                    "least one of the support set constraints."
                )
            if self.expr.pair is not arg.model:
                err = (
                    "The constraints are not defined for this model or for "
                    "this uncertainty set."
                )
                raise ValueError(err)

        self.support = self.expr.model.top.supp_program(args)

        return self
    
    def to_rc(self):
        """
        Convert the robust constraint to its deterministic equivalent form,
        which is a set of convex conic constraints.

        Returns
        -------
        rc_constrs : list of Constr
            A list of convex conic constraints that are equivalent to the
            robust constraint.
        """

        top = self.model.top
        decision = top.decision
        if self.support is None:
            self.support = top.support
        support = self.support

        if top.top is not None:
            top.rdim = self.rdim if self.rdim is not None else top.top.rdim

        if support is None:
            top.supp_program(())
        biaffine_expr = self.expr.to_biaffine()

        adim, rdim = top.adim, top.rdim
        if adim > 0:
            rand_affine = biaffine_expr.rand_affine[..., adim:]
            affine = (
                biaffine_expr.affine + 
                biaffine_expr.rand_affine[..., :adim].sum(axis=-1)
            )

            if biaffine_expr.adjustable_affine:
                if self.sense == 1:
                    return [affine == 0]
                else:
                    return [affine <= 0]

            biaffine_expr = Biaffine(affine.model, rand_affine, affine)
            adjust_obj = np.asarray(support.linear[:adim].sum(axis=0))
            
            support = GCProg(support.linear[adim:], support.const[adim:],
                             support.sense[adim:],
                             support.lmi, 
                             support.vtype, support.ub, support.lb,
                             support.qmat, support.xmat, 
                             obj=support.obj + adjust_obj)

        if support is None:
            raise RuntimeError('The uncertainty set is undefined.')

        if self.sense == 1:
            ro_constr1 = ROConstr(Constr(self.expr, 0), support=support)
            ro_constr2 = ROConstr(Constr(-self.expr, 0), support=support)
            return ro_constr1.to_rc() + ro_constr2.to_rc()

        usc = support.linear.shape[1]
        size = biaffine_expr.affine.size
        pi = decision.var((usc, size))
        self.rc_dual = pi
        
        affine = biaffine_expr.affine.reshape((size,))
        rand_affine = biaffine_expr.rand_affine.reshape((size, rdim))
        left_expr = support.linear.toarray() @ pi

        aux_constrs = [support.obj@pi + affine <= 0,
                       Constr(left_expr[:rdim, :] + rand_affine.T, 
                              support.sense[:rdim, None]*np.ones((1, size)))]
        if len(support.sense) > rdim:
            rconst = support.sense[rdim:, None]*np.ones((1, size))
            aux_constrs.append(Constr(left_expr[rdim:, :], rconst))
        if any(support.ub == 0):
            aux_constrs.append(pi[support.ub == 0, :] <= 0)
        if any(support.lb == 0):
            aux_constrs.append(pi[support.lb == 0, :] >= 0)

        for q in support.qmat:
            for j in range(size):
                aux_constrs.append(SOCone(pi[q[1:], j], pi[q[0], j]))

        for ex in support.xmat:
            for j in range(size):
                aux_constrs.append(ExpoCone(pi[ex, j]))

        for lmi in support.lmi:
            for j in range(size):
                shape = lmi['const'].shape
                expr = (lmi['linear'] @ pi[:, j]).reshape(shape) - lmi['const']
                aux_constrs.append(LinMatConstr(expr))

        #self.model.top.rdim = romodel_rdim

        return aux_constrs


class Biaffine:
    """
    A class for representing biaffine expressions in decision and random
    variables.
    """

    __array_priority__ = 100

    def __init__(self, model, rand_affine, affine, adjustable_affine=False):
        """
        Create a biaffine expression in decision and random variables.

        Parameters
        ----------
        model : rsome.demod.Model
            The model of the decision variables.
        rand_affine : rsome.demod.Expr
            The affine expresssion of decision variables with respect to random
            variables.
        affine : rsome.demod.Expr
            The affine expression of decision variables.
        adjustable_affine : bool
            Indicates whether the affine expression is adjustable.
        
        Returns
        -------
        biaffine : Biaffine
            The biaffine expression in decision and random variables.
        """

        self.model = model
        self.pair = model.top.uncertain
        self.rand_affine = rand_affine
        if isinstance(affine, Real):
            affine = np.array(affine)
        self.affine = affine
        self.shape = affine.shape
        self.size = affine.size

        self.adjustable_affine = adjustable_affine

    def __add__(self, other):

        if isinstance(other, Biaffine):
            rand_affine = self.rand_affine + other.rand_affine
            affine = self.affine + other.affine
            adjustable_affine = (
                self.adjustable_affine and
                other.adjustable_affine
            )
            return Biaffine(self.model,
                            rand_affine, affine,
                            adjustable_affine)

        if isinstance(other, Expr):
            if self.pair is other.model:
                rdim, adim = self.model.top.rdim, self.model.top.adim
                other_format = other.format(True)
                rand_const = other_format.linear[:, :adim+rdim].toarray()

                adjustable_affine = (
                    self.adjustable_affine and
                    (rand_const[:, adim:] == 0).all()
                )
                rand_const = rand_const.reshape(other.shape + (-1,))
                rand_affine = self.rand_affine + rand_const
                affine = self.affine + other_format.const
                
                return Biaffine(self.model,
                                rand_affine, affine,
                                adjustable_affine)

        if isinstance(other, Real):
            rand_affine = self.rand_affine
        else:
            new_shape = other.shape + (self.rand_affine.shape[-1],)
            rand_affine = self.rand_affine + np.zeros(new_shape)
        return Biaffine(self.model,
                        rand_affine, self.affine + other,
                        self.adjustable_affine)

    def __radd__(self, other):

        return self.__add__(other)

    def __mul__(self, other):

        if isinstance(other, Real):
            return Biaffine(self.model,
                            self.rand_affine*other, self.affine*other,
                            self.adjustable_affine)
        elif isinstance(other, np.ndarray):
            rand_affine = other.reshape(other.shape + (1,)) * self.rand_affine
            affine = other * self.affine
            return Biaffine(self.model,
                            rand_affine, affine,
                            self.adjustable_affine)
        else:
            raise TypeError('Unsupported types in multiplication operation.')

    def __rmul__(self, other):

        return self.__mul__(other)
    
    def __matmul__(self, other):

        zdim = self.model.top.rdim + self.model.top.adim
        affine = self.affine @ other
        if sp.issparse(affine):
            affine = affine.toarray()
        if sp.issparse(other):
            coef = sparse_matmul_coef(self.shape, other)
        else:
            coef = matmul_coef(self.affine.shape, other, affine.shape)
        rand_affine = coef @ self.rand_affine.reshape((self.affine.size, zdim))
        rand_affine = rand_affine.reshape(affine.shape + (zdim,))

        return Biaffine(self.model,
                        rand_affine, affine,
                        self.adjustable_affine)

    def __rmatmul__(self, other):

        zdim = self.model.top.rdim + self.model.top.adim
        affine = other @ self.affine
        if sp.issparse(affine):
            affine = affine.toarray()
        if sp.issparse(other):
            coef = sparse_rmatmul_coef(self.shape, other)
        else:
            coef = rmatmul_coef(self.affine.shape, other, affine.shape)
        rand_affine = coef @ self.rand_affine.reshape((self.affine.size, zdim))
        rand_affine = rand_affine.reshape(affine.shape + (zdim,))

        return Biaffine(self.model,
                        rand_affine, affine,
                        self.adjustable_affine)


# Definition for supporting functions:
# -----------------------------------------------------------------------------
def prog_to_constrs(prog, xvar, tvar=None):
    """
    Extract constraint from a convex conic optimization program.

    Parameters
    ----------
    prog : rsome.gcp.GCProg
        The convex conic optimization program.
    xvar : rsome.demod.Expr
        A 1-D array of decision variables.
    tvar : rsome.demod.Expr, optional
        A scalar decision variable. If provided, the constraints will be
        scaled by this variable. Default is None.
    
    Returns
    -------
    constrs : list of Constr
        A list of linear and convex conic constraints of the `xvar` variable,
        extracted a given optimization program.
    """

    constrs = []
    
    linear, const, sense = prog.linear, prog.const, prog.sense
    if tvar is not None:
        const = const * tvar
    if 0 in sense:
        constrs.append(linear[sense==0] @ xvar <= const[sense==0])
    if 1 in sense:
        constrs.append(linear[sense==1] @ xvar == const[sense==1])
    
    for q in prog.qmat:
        constrs.append(SOCone(xvar[q[1:]], xvar[q[0]]))
    
    for e in prog.xmat:
        constrs.append(ExpoCone(xvar[e]))

    for c in prog.lmi:
        const = c['const'] if tvar is None else c['const'] * tvar
        ndim = int(const.size ** 0.5)
        expr = (c['linear'] @ xvar).reshape((ndim, ndim)) + const
        constrs.append(LinMatConstr(expr, equal=False))
    
    ub, lb = prog.ub, prog.lb
    if (ub == 0).any():
        np_items, = np.where(ub == 0)
        constrs.append(Orthant(xvar, np_items, 'NP'))
    if (lb == 0).any():
        nn_items, = np.where(lb == 0)
        constrs.append(Orthant(xvar, nn_items, 'NN'))

    return constrs
