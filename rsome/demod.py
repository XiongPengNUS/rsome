import numpy as np
import pandas as pd
import scipy.sparse as sp

from numbers import Real
from numpy import concatenate as concat
from scipy.sparse import csr_matrix, coo_matrix, vstack
from scipy.linalg import eigh, sqrtm

from .subroutines import *
from .gcp import Model as FModel
from .gcp import Affine, LinConstr, LMIConstr, Bounds, SOCDomain, ECDomain


class Model:
    """
    The Model class creates a deterministic conic optimization model object.
    """

    def __init__(self, top=None):
        """
        Create a deterministic conic optimization model object.

        Parameters
        ----------
        top : NoneType or rsome.ro.model
            The top-level model object. It is a robust optimization model
            object if the current model is defined on the decision varaibles
            or random varaibless of the top-level robust model. It is None
            if the current model is an indepenent deterministic model. The 
            default value is None.
        """

        self.obj = None
        self.sign = None
        self.variables = []
        self.constrs = []
        self.orthants = []
        self.socones = []

        self.fmodel = FModel()
        self.solution = None

        self.top = top

    def reset(self, variables=[]):

        self.obj = None
        self.sign = None
        self.variables = variables.copy()
        
        self.constrs = []
        self.orthants = []
        self.socones = []

        self.fmodel = FModel()
        self.solution = None
    
    def reset_prog(self, variables=[], obj=None, constrs=[]):

        self.reset(variables)
        if obj is None:
            obj = 0
        self.min(obj)
        if len(constrs) > 0:
            self.st(*constrs)
        
        return self.do_math()

    def exist(self, shape=(), vtype='C', name=None):
        """
        Return an auxiliary variable defined for the current model. 
        
        Parameters
        ----------
        shape : tuple, optional
            The shape of the variable array.
        vtype : str, optional
            The type of the variable array. It can be a single character 
            or a sequence of characters, where the value 'C' (default) 
            represents continuous variables, 'B' represents binary variables, 
            and 'I' represents general integer variables.
        name : str, optional
            The name of the variable.
        
        Returns
        -------
        rsome.demod.Expr
            An array of auxiliary variables defined for the current model.
        
        Notes
        -----
        The auxiliary variables are typically associated with a set of 
        constraints. They are initially not added to the list of variables 
        of the current model, until the `format_constr()` method is called.
        """

        if isinstance(shape, int):
            shape = shape,
        params = {'shape': shape, 'vtype': vtype, 'name': name}

        return Expr(self, shape, 'var', params=params)

    def var(self, shape=(), vtype='C', name=None):
        """
        Return a variable defined for the current model.

        Parameters
        ----------
        shape : tuple, optional
            The shape of the variable array.
        vtype : str, optional
            The type of the variable array. It is a `str` type value, where 
            the value 'C' (default) represents continuous variables, 'B' 
            represents binary variables, and 'I' represents general integer
            variables.
        name : str, optional
            The name of the variable.
        
        Returns
        -------
        var_expr : rsome.demod.Expr
            An array of variables defined for the current model.
        """

        if isinstance(shape, int):
            shape = shape,
        for dim in shape:
            if not isinstance(dim, int):
                msg = "The type of variable shapes must be int."
                raise TypeError(msg)
        if vtype in list('CBI'):
            var_expr = self.exist(shape, vtype, name)
            self.variables.append(var_expr)
        elif vtype.upper() == 'S':
            dim, = shape
            size = dim * (1+dim) // 2
            var_array = self.exist(size, 'C', name)
            self.variables.append(var_array)

            var_expr = var_array.to_symmat(dim)
            self.constrs.append(LinMatConstr(var_expr, equal=False))
        else:
            raise ValueError("Unknown variable type.")

        return var_expr

    def def_obj(self, obj, sign):
        """
        Define the objective function of the current model.

        Parameters
        ----------
        obj : rsome.demod.Expr, Real, np.ndarray
            The objective function of the current model.
        sign : int
            The sign of the objective function. 1 for minimizing the 
            objective, and -1 for maximizing the objective.
        
        Notes
        -----
        The objective must be a scalar (a variable, an expression or array
        with size one, or a real number). The objective function must be 
        convex (or affine) for minimization and concave (or affine) for 
        maximization.
        """

        if isinstance(obj, Expr):
            if obj.size > 1:
                raise ValueError("Incorrect function dimension.")
            if obj.model is not self:
                err = "The objective function is not defined for this model."
                raise ValueError(err)
            self.variables.extend(obj.all_aux_var())
            cvx = obj.cvx
        else:
            if isinstance(obj, np.ndarray):
                obj = obj.item()
            if not isinstance(obj, Real):
                raise TypeError("Unsupported type of objective function.")
            cvx = 0

        if cvx * sign < 0:
            raise ValueError("The objective is nonconvex.")

        self.obj = obj
        self.sign = sign

    def min(self, obj):
        """
        Minimize the objective function of the current model.

        Parameters
        ----------
        obj : rsome.demod.Expr, Real, np.ndarray
            The objective function of the current model.
        
        Notes
        -----
        The objective must be a scalar (a variable, an expression or array
        with size one, or a real number). The objective function must be 
        convex (or affine).
        """

        self.def_obj(obj, 1)

    def max(self, obj):
        """
        Maximize the objective function of the current model.

        Parameters
        ----------
        obj : rsome.demod.Expr, Real, np.ndarray
            The objective function of the current model.
        
        Notes
        -----
        The objective must be a scalar (a variable, an expression or array
        with size one, or a real number). The objective function must be 
        concave (or affine).
        """

        self.def_obj(obj, -1)

    def st(self, *args):
        """
        Add constraints to the current model.

        Parameters
        ----------
        *args : rsome.demod.Constr, rsome.demod.PWConstr, rsome.demod.Orthant,
                rsome.demod.LinMatConstr, rsome.demod.SchurConstr,
                rsome.demod.SOCone, rsome.demod.RSOCone,
                rsome.demod.IPCone, rsome.demod.ExpoCone
            The constraints to be added to the current model.
        """

        for arg in args:
            if isinstance(arg, PWConstr):
                self.st(*[piece <= 0 for piece in arg.expr.pieces])
            else:
                if not isinstance(arg, (Constr, Orthant,
                                        LinMatConstr, SchurConstr,
                                        SOCone, RSOCone, IPCone, ExpoCone)):
                    raise TypeError(
                        f"Unsupported data type ({type(arg).__name__}) for "
                        "at least one of the constraints."
                    )
                if arg.model is not self:
                    raise ValueError(
                        "At least one of constraints is not defined for "
                        "this model."
                    )
                self.constrs.append(arg)
                if isinstance(arg, (Constr, RSOCone, IPCone)):
                    self.variables.extend(arg.all_aux_var())
        self.update = True

    def format_var(self):

        for var in self.variables:
            var.fmt = self.fmodel.var(**var.params)

    def format_obj(self):

        if self.obj is None:
            raise RuntimeError("The objective function is undefined.")
        elif isinstance(self.obj, Expr):
            self.constrs.extend(self.obj.all_aux_constr())
            self.variables.extend(self.obj.all_aux_var())
            obj_fun = self.obj.format()
        else:
            obj_fun = self.obj

        if self.sign == 1:
            self.fmodel.min(obj_fun)
        else:
            self.fmodel.max(obj_fun)

    def format_constr(self):

        for constr in self.constrs:
            gcp_format = constr.format()
            self.fmodel.st(*gcp_format)
            constr.gcp = gcp_format

    def do_math(self, primal=True, reduce=True):
        """
        Return a convex conic optimizatoin program defined by the model.

        Parameters
        ----------
        primal : bool, optional
            If True, the primal form of the model will be returned. Otherwise,
            return the dual form of the model.
        reduce : bool, optional
            If True, the dual form of the model will be reformulated to reduce
            auxiliary variables and linear constraints related to second-order
            cones. It has no effect if the argument 'primal' is True.
        
        Returns
        -------
        rsome.gcp.GCProg
            A convex conic optimizatoin program defined by the model.
        """
            
        if self.fmodel.primal is None or self.update:
            self.format_var()
            self.format_obj()
            self.format_constr()
            primal_prog = self.fmodel.do_math()
            self.update = False
        else:
            primal_prog = self.fmodel.primal

        if primal:
            return primal_prog
        else:
            return self.fmodel.do_math(primal=False, reduce=reduce)

    def solve(self, solver=None, display=True, log=False, params={}):
        """
        Solve the model, and update the solution of the decision variables
        and solution results.
        
        Parameters
        ----------
        solver : str, optional
            The solver to be used for solving the model. If unspecified, a
            default solver will be selected based on the model's properties.
        display : bool, optional
            If True, the solution status and time will be displayed.
        log : bool, optional
            If True, the solver log will be displayed.
        params : dict, optional
            The parameters to be passed to the solver. The keys of the 
            dictionary should be the names of the parameters, and the values 
            should be the values of the parameters.
        """

        self.do_math()

        self.fmodel.solve(solver, display, log, params)
        self.solution = self.fmodel.solution

    def get(self):
        """
        Return the objective value of the model.

        Returns
        -------
        objval : float
            The objective value of the model.
        """

        return self.fmodel.get()
    
    def det_sumof(self, items, cvx, sumnum=False):
        """
        Return the sum of a list of deterministic expressions or numbers.

        Parameters
        ----------
        items : list
            A list of deterministic expressions or numbers.
        cvx : int
            The convexity of the sum. 1 for convex, -1 for concave, and 0 for
            affine.
        sumnum : bool, optional
            If True and all items are numeric values (no expression of 
            decision. variables), return the sum of the numeric values. 
            Otherwise, return the equivalent affine expression of the sum. 
            The default value is False
        """

        shape = np.broadcast_shapes(*(item.shape for item in items
                                      if not isinstance(item, Real)))
        
        if sumnum:
            if all(isinstance(item, (Real, np.ndarray)) for item in items):
                return sum(items)

        return Expr(self, shape, method='sumof', inputs=items.copy(), cvx=cvx)

class Expr:
    """
    The Expr class creates an object representing a deterministic array of 
    expressions. The expression can be affine, convex, or concave.
    """

    __array_priority__ = 100

    def __init__(self, model, shape, method, inputs=[], cvx=0, params={}):
        """
        Create an object representing a deterministic array of expressions.

        Parameters
        ----------
        model : rsome.demod.Model
            The model object that the expression is defined for.
        shape : tuple
            The shape of the array of expressions.
        method : str
            The method used to create the expression from inputs.
        inputs : list, optional
            The input expressions or values.
        cvx : int, optional
            The convexity of the expression. 1 for convex, -1 for concave, 
            and 0 for affine.
        params : dict, optional
            The parameters involved in creating the expression.
        
        Returns
        -------
        rsome.demod.Expr
            An object representing a deterministic array of expressions.
        """

        if method in convex_methods:
            for input_item in inputs:
                if isinstance(input_item, Expr):
                    if not input_item.is_affine():
                        raise ValueError(
                            "The input of a convex/concave function must be "
                            "affine."
                        )

        self.model = model
        self.method = method
        self.inputs = inputs
        self.cvx = cvx
        self.params = params

        self.shape = shape
        self.size = int(np.prod(shape))
        self.ndim = len(shape)
        self.indices = None

        self.fmt = None
        self.value = None

        if not inputs:
            self.disable_cvx = False
            self.simple_expr = False
        else:
            self.disable_cvx = any([item.disable_cvx for item in inputs
                                    if isinstance(item, Expr)])
            self.simple_expr = all([item.simple_expr for item in inputs
                                    if isinstance(item, Expr)])

    def __repr__(self):

        var = self.var_item()[0]
        if var is not None:
            expr_name = 'variable'
        elif self.cvx == 1:
            expr_name = 'convex expression'
        elif self.cvx == -1:
            expr_name = 'concave expression'
        else:
            expr_name = 'affine expression'

        if self.shape == ():
            expr_dim = 'an' if expr_name[0] in 'aeiou' else 'a'
        else:
            expr_dim = 'x'.join([str(dim) for dim in self.shape])

        suffix = 's' if self.size > 1 else ''

        return f"{expr_dim} {expr_name}{suffix}"

    def is_affine(self):
        """
        Check if the expression is affine. An expression is affine if it is 
        not convex or concave, and it is not biaffine on both decision and 
        random variables.

        Returns
        -------
        is_affine_status : bool
            True if the expression is affine, and False otherwise.
        """

        if self.cvx != 0:
            return False
        if hasattr(self, 'biaffine'):
            return not self.is_biaffine
        return True

    def match_cvx(self, other):
        """
        Check if the convexity of the expression matches with another 
        expression or value. Operations between convex and concave 
        expressions raise an error message, since such operations lead
        to nonconvex feasible sets.

        Parameters
        ----------
        other : rsome.demod.Expr, Real, np.ndarray
            The other expression or value to be checked for convexity.
        
        Returns
        -------
        cvx : int
            The convexity of the resulting expression after the operation. 
            1 for convex, -1 for concave, and 0 for affine.
        """

        left_cvx = self.cvx
        right_cvx = other.cvx if isinstance(other, Expr) else 0

        if left_cvx * right_cvx < 0:
            raise ValueError(
                "Operations between convex and concave expressions are not "
                "allowed."
            )

        cvx = np.sign(left_cvx + right_cvx)

        return cvx

    def match_model(self, other):
        """
        Check if the expression is defined for the same model as another. An
        error message will be raised if the two expressions are defined for 
        different models.

        Parameters
        ----------
        other : rsome.demod.Expr, Real, np.ndarray
            The other expression or value to be checked for model consistency.
        """

        if isinstance(other, Expr):
            if self.model is not other.model:
                raise ValueError(
                    "Expressions as operands are defined for different "
                    "models."
                )

    def all_aux_var(self):
        """
        Return all auxiliary variables associated with the expression. The 
        auxiliary variables are typically associated with convex constraints.

        Returns
        -------
        aux_var : list
            A list of auxiliary variables associated with the expression.
        """

        aux_var = self.aux_var.copy() if isinstance(self, Convex) else []

        for item in self.inputs:
            if isinstance(item, Expr):
                aux_var.extend(item.all_aux_var())

        return aux_var

    def all_aux_constr(self):
        """
        Return all auxiliary constraints associated with the expression. The 
        auxiliary constraints are typically associated with convex constraints.

        Returns
        -------
        aux_constr : list
            A list of auxiliary constraints associated with the expression.
        """

        aux_constr = self.aux_constr.copy() if isinstance(self, Convex) else []

        for item in self.inputs:
            if isinstance(item, Expr):
                aux_constr.extend(item.all_aux_constr())

        return aux_constr

    def var_item(self):
        """
        Return the variable and its index of the variable specified by the 
        __getitem__() method. If the expression is not a variable, return 
        None for both the variable and the index.

        Returns
        -------
        expr : rsome.demod.Expr or None
            The expression defined as a variable. If the expression is not a 
            variable, return None.
        index : np.ndarray or None
            The index of the variable specified by the __getitem__() method.
            If the expression is not a variable, return None.
        """

        expr = self
        items = []
        while expr.method == '__getitem__':
            items.append(expr.params['item'])
            expr = expr.inputs[0]
        if expr.method == 'dvar':
            expr = expr.inputs[0]

        if expr.method != 'var':
            return None, None
        else:
            if expr.indices is None:
                expr.indices = np.arange(expr.size).reshape(expr.shape)
            index = expr.indices
            for i in items:
                index = index[i]

            return expr, index.flatten()

    def var_indices(self):
        """
        Return the indices of the variable specified by the __getitem__()
        method. If the expression is not a variable, raise an error message.

        Returns
        -------
        indices : np.ndarray
            The indices of the variable specified by the __getitem__() 
            method.
        """

        var, item = self.var_item()
        if var is None:
            raise ValueError("This function can only apply to variables.")

        indices = var.fmt.get_indices()

        return indices[item]

    def format(self, to_affine=False):
        """
        Return a gcp.Affine object representing the expression. 

        Parameters
        ----------
        to_affine : bool, optional
            This parameter is only effective if the expression is a variable. 
            If True, return the equivalent affine representation of the 
            variable. Otherwise, return the variable itself as a gcp.Vars 
            object. The default value is False.
        
        Returns
        -------
        rsome.gcp.Affine or rsome.gcp.Vars
            The formatted representation of the expression, which can be used 
            to specify the objective function or constraints of a gcp.Model 
            type convex conic optimization.
        """

        if self.fmt is not None:
            return self.fmt.to_affine() if to_affine else self.fmt

        if self.method == 'sumof':
            return sum(item.format(to_affine)
                       if isinstance(item, Expr) else item
                       for item in self.inputs)
        if self.method == 'concat':
            item_formats = [item.format(True) for item in self.inputs]
            linear = vstack(tuple(item.linear for item in item_formats))
            const = np.concatenate(tuple(item.const.flatten()
                                         for item in item_formats))
            return Affine(self.model.fmodel, linear, const)

        if len(self.inputs) == 1:
            array = self.inputs[0].format()
        elif len(self.inputs) == 2:
            left, right = self.inputs
            if self.method == '__rmatmul__':
                left, right = right, left
            left_format = (
                left.format(True)
                if isinstance(left, Expr)
                else left
            )
            right_format = (
                right.format(True)
                if isinstance(right, Expr)
                else right
            )

        if self.method == '__getitem__':
            item = self.params['item']
            self.fmt = array[item]
        elif self.method == 'T':
            self.fmt = array.T
        elif self.method == '__add__':
            self.fmt = left_format + right_format
        elif self.method == '__mul__':
            self.fmt = left_format * right_format
        elif self.method == '__matmul__' or self.method == '__rmatmul__':
            self.fmt = left_format @ right_format
        elif self.method == 'reshape':
            shape = self.params['shape']
            self.fmt = array.reshape(shape)
        elif self.method == 'comb':
            left_format = left_format
            right_format = right_format
            const = np.concatenate((left_format.const.flatten(),
                                    right_format.const.flatten()))
            linear = sp.vstack((left_format.linear, right_format.linear))
            self.fmt = Affine(self.model.fmodel, linear, const)
        elif self.method == 'sum':
            axis = self.params['axis']
            self.fmt = array.sum(axis=axis)
        elif self.method == 'cumsum':
            axis = self.params['axis']
            self.fmt = array.cumsum(axis=axis)
        elif self.method in ['tril', 'triu', 'diag']:
            func = getattr(np, self.method)
            array = array.to_affine()
            linear = array.linear
            if self.method == 'diag':
                dim = min(self.shape)
                const = np.zeros(self.shape)
                const[range(dim), range(dim)] = np.diag(array.const)
                idx = np.zeros(self.shape)
                idx[range(dim), range(dim)] = 1
                idx = idx.flatten()
            else:
                k = self.params['k']
                const = func(array.const, k)
                idx = func(np.ones(self.shape), k).flatten()
            res = row_to_zero(linear.data, linear.indices, linear.indptr, idx)
            linear = csr_matrix(res, shape=linear.shape)
            self.fmt = Affine(self.model.fmodel, linear, const)
        elif isinstance(self, Convex):
            self.fmt = self.output.format()

        return self.fmt.to_affine() if to_affine else self.fmt

    def get(self):
        """
        Return the optimal value of the expression, after the optimization 
        model is solved.

        Returns
        -------
        value : np.ndarray or float
            The optimal value of the expression. It is only available after 
            the optimization model is solved.
        """

        #if self.value is not None:
        #    return self.value

        if len(self.inputs) == 1:
            array = self.inputs[0].get()
        elif len(self.inputs) == 2:
            left, right = self.inputs
            if self.method == '__rmatmul__':
                left, right = right, left
            left_value = left.get() if isinstance(left, Expr) else left
            right_value = right.get() if isinstance(right, Expr) else right
        if self.method == 'var':
            self.value = self.fmt.get()
        elif self.method == 'T':
            self.value = array.T
        elif self.method == '__getitem__':
            item = self.params['item']
            self.value = array[item]
        elif self.method == '__add__':
            self.value = left_value + right_value
        elif self.method == '__mul__':
            self.value = left_value * right_value
        elif self.method == '__matmul__' or self.method == '__rmatmul__':
            self.value = left_value @ right_value
        elif self.method == 'reshape':
            self.value = array.reshape(self.params['shape'])
        elif self.method == 'sum':
            self.value = array.sum(axis=self.params['axis'])
        elif self.method == 'cumsum':
            self.value = array.cumsum(axis=self.params['axis'])
        elif self.method in ['tril', 'triu']:
            self.value = getattr(np, self.method)(array, k=self.params['k'])
        elif self.method == 'diag':
            self.value = np.diag(np.diag(array))
        elif self.method == 'abs':
            self.value = abs(array)
        elif self.method == 'norm':
            degree = self.params['degree']
            if isinstance(degree, tuple):
                degree = degree[0]/degree[1]
            self.value = (abs(array)**degree).sum() ** (1/degree)
        elif self.method == 'square':
            self.value = array ** 2
        elif self.method == 'sumsqr':
            axis = self.params['axis']
            self.value = (array ** 2).sum(axis=axis)
        elif self.method == 'quolin':
            self.value = (left_value ** 2).sum() / right_value
        elif self.method == 'pexp':
            self.value = right_value * np.exp(left_value / right_value)
        elif self.method == 'plog':
            self.value = right_value * np.log(left_value / right_value)
        elif self.method == 'entropy':
            self.value = - (array * np.log(array)).sum()
        elif self.method == 'softplus':
            self.value = np.log(1 + np.exp(array))
        elif self.method == 'power':
            degree = self.params['p'] / self.params['q']
            self.value = abs(array) ** degree
        elif self.method == 'gmean':
            axis = self.params['axis']
            beta = self.params['beta']
            shape = agg_shape(array.shape, axis)
            size = np.prod(shape, dtype=int)
            coef = sum_coef(array.shape, axis)
            value = np.zeros(size)
            array = array.reshape(array.size)
            for i in range(size):
                value[i] = np.prod(array[coef[i].indices] ** np.array(beta))
            self.value = (value ** (1/sum(beta))).reshape(shape)
        elif self.method == 'rootdet':
            dim = array.shape[0]
            self.value = np.linalg.det(array) ** (1/dim)
        elif self.method == 'sumof':
            self.value = sum(item.get() if isinstance(item, Expr) else item
                             for item in self.inputs)
        else:
            raise ValueError("Unknown expression.")

        return self.value

    def set(self, value):
        """
        Set the value of the adjustable coefficients. 
        """

        value = value * np.ones(self.shape)
        if value.shape != self.shape:
            raise ValueError(
                "The shape of values does not match the shape of the array "
                "of coefficients."
            )
        self.value = value

    def to_symmat(self, dim):
        """
        Return a symmetric matrix expression from a vector of variables.

        Parameters
        ----------
        dim : int
            The dimension in terms of row/column number of the symmetric 
            matrix.
        
        Returns
        -------
        rsome.demod.Expr
            A symmetric matrix expression of size (dim, dim) created from
            the vector of variables.
        """

        if self.method != 'var':
            raise ValueError("This function can only apply to variables.")
        if self.ndim != 1:
            raise ValueError("Incorrect variable dimension.")
        size = dim * (1 + dim) // 2
        if size != self.size:
            raise ValueError("Incorrect variable dimension.")

        i, j = np.triu_indices(dim)
        mat = np.empty((dim, dim), dtype=int)
        mat[i, j] = np.arange(size)
        i, j = np.triu_indices(dim, 1)
        mat[j, i] = mat[i, j]
        indices = mat.flatten()

        return self[indices].reshape((dim, dim))

    def schur(self, Bmat, Cmat):
        """
        Return a Schur complement constraint of the form:

            [ A    B ]
            [ B.T  C ] >> 0
        
        Parameters
        ----------
        Bmat : rsome.demod.Expr, Real, np.ndarray
            The matrix B in the Schur complement constraint. It must be 2-D 
            array that has the same number of rows as A, or a 1-D array with 
            the length to be the same as the number of rows of A.
        Cmat : rsome.demod.Expr, Real, np.ndarray
            The matrix C in the Schur complement constraint. It must be a 
            square 2-D array that has the same number of rows as B, or a scalar 
            if the column number of B is 1.
        
        Returns
        -------
        rsome.demod.SchurConstr
            A Schur complement constraint of the form [A, B; B.T, C] >> 0.
        """

        self.match_model(Bmat)
        self.match_model(Cmat)

        if self.size == 1:
            Amat = self.reshape((1, 1))
        else:
            Amat = self
        is_sqmat(Amat)

        if not isinstance(Cmat, (np.ndarray, Real, Expr)):
            raise TypeError("Unsupported data type.")
        if isinstance(Cmat, Real):
            Cmat = np.array([[Cmat]])
        elif Cmat.size == 1:
            Cmat = Cmat.reshape((1, 1))
        is_sqmat(Cmat)

        if not isinstance(Bmat, (np.ndarray, Real, Expr)):
            raise TypeError("Unsupported data type.")
        if isinstance(Bmat, Real):
            Bmat = np.array([[Bmat]])
        elif Bmat.size == 1:
            Bmat = Bmat.reshape((1, 1))
        if Bmat.ndim == 1:
            if Amat.size == 1 or Cmat.size == 1:
                Bmat = Bmat.reshape((Amat.shape[0], Cmat.shape[1]))
            else:
                raise ValueError("Dimensions of matrices do not match.")
        if Bmat.shape[0] != Amat.shape[0] or Bmat.shape[1] != Cmat.shape[1]:
            raise  ValueError("Dimensions of matrices do not match.")

        return SchurConstr(Amat, Bmat, Cmat)

    @property
    def T(self):
        """
        Return the transpose of the expression.

        Returns
        -------
        rsome.demod.Expr
            The transpose of the expression.
        """

        return Expr(self.model, self.shape[::-1], 'T', [self], self.cvx)

    def __add__(self, other):

        cvx = self.match_cvx(other)
        self.match_model(other)

        if hasattr(other, 'biaffine'):
            if cvx != 0 and other.is_biaffine:
                err = (
                    "Unsupported operation between biaffine and convex "
                    "expressions."
                )
                raise ValueError(err)

        other_shape = () if isinstance(other, Real) else other.shape
        shape = np.broadcast_shapes(self.shape, other_shape)

        return Expr(self.model, shape, '__add__', [self, other], cvx)

    def __radd__(self, other):

        return self + other

    def __sub__(self, other):

        return self + (-other)

    def __rsub__(self, other):

        return (-self) + other

    def __mul__(self, other):

        cvx = self.match_cvx(other)

        if isinstance(other, Real):
            cvx = np.sign(other) * cvx
            other_shape = ()
        elif isinstance(other, np.ndarray):
            other_shape = other.shape
            if isinstance(self, Convex):
                all_cvx = (np.sign(other) >= 0).all()
                all_ccv = (np.sign(other) <= 0).all()
                if all_cvx:
                    sign = np.sign(other).max()
                elif all_ccv:
                    sign = np.sign(other).min()
                else:
                    err = "Convexity of array elements is inconsistent."
                    raise ValueError(err)
                cvx = sign * cvx
        else:
            if isinstance(other, Expr):
                if self.model is other.model:
                    err = "Unsupported biaffine expression."
                    raise ValueError(err)
            return other.__mul__(self)

        shape = np.broadcast_shapes(self.shape, other_shape)

        return Expr(self.model, shape, '__mul__', [self, other], cvx)

    def __rmul__(self, other):

        return self.__mul__(other)

    def __matmul__(self, other):

        if isinstance(self, Convex):
            err = "Matrix multiplication cannot be used in convex functions."
            raise ValueError(err)

        if isinstance(other, np.ndarray) or sp.issparse(other):
            shape = matmul_shape(self.shape, other.shape)
        else:
            raise TypeError("Unsupported types in the expression.")

        return Expr(self.model, shape, '__matmul__', [self, other], 0)

    def __rmatmul__(self, other):

        if isinstance(self, Convex):
            err = "Matrix multiplication cannot be used in convex functions."
            raise ValueError(err)

        if isinstance(other, np.ndarray) or sp.issparse(other):
            shape = matmul_shape(other.shape, self.shape)
        else:
            raise TypeError("Unsupported types in the expression.")

        return Expr(self.model, shape, '__rmatmul__', [self, other], 0)

    def __abs__(self):

        return self.abs()

    def __neg__(self):

        return self.__mul__(-1.0)

    def __le__(self, other):

        if isinstance(other, (Real, np.ndarray)):
            var, item = self.var_item()
            if var is not None:
                if (other == np.array(0)).all():
                    return Orthant(var, item, 'NP')
            return Constr(self - other, 0)
        else:
            expr = self.__add__(-other)
            return expr.__le__(0)

    def __rshift__(self, other):

        left = self - other

        return LinMatConstr(left)

    def __lshift__(self, other):

        left = other - self

        return LinMatConstr(left)

    def __ge__(self, other):

        if isinstance(other, (Real, np.ndarray)):
            var, item = self.var_item()
            if var is not None:
                if (other == np.array(0)).all():
                    return Orthant(var, item, 'NN')
            return Constr(other - self, 0)
        else:
            expr = self.__neg__().__add__(other)
            return expr.__le__(0)

    def __eq__(self, other):

        if self.cvx != 0:
            raise ValueError("The equality constraints are nonconvex.")
        if isinstance(other, (Real, np.ndarray)):
            return Constr(self - other, 1)
        else:
            expr = self.__add__(-other)
            return expr.__eq__(0)
    
    def reshape(self, shape):
        """
        Return a reshaped expression with the specified shape.

        Parameters
        ----------
        shape : tuple or int
            The new shape of the expression. If an integer is provided, it will
            be treated as a tuple with one element.
        
        Returns
        -------
        rsome.demod.Expr
            A reshaped expression with the specified shape.
        """

        try:
            shape = np.ones(self.shape).reshape(shape).shape
        except ValueError as err:
            raise ValueError(f"Shape error of Expr instance: {err}")

        return Expr(self.model, shape, 'reshape', [self],
                    cvx=self.cvx, params={'shape': shape})

    def flatten(self):
        """
        Return a flattened expression with a 1-D shape.

        Returns
        -------
        rsome.demod.Expr
            A flattened expression with a 1-D shape.
        """

        return self.reshape((self.size,))

    def elecomb(self, other):
        """
        Return a concatenated expression of two vectorized expressions. The 
        two expressions must be defined for the same model, and they must be 
        affine.

        Parameters
        ----------
        other : rsome.demod.Expr
            The other expression to be concatenated with the self expression.
        
        Returns
        -------
        rsome.demod.Expr
            A concatenated expression of the two vectorized expressions.
        """

        if not isinstance(other, Expr):
            raise TypeError("Unsupported data type.")

        if self.cvx != 0 or other.cvx != 0:
            raise ValueError("Cannot apply to convex/concave expressions.")

        return Expr(self.model, (self.size + other.size,), 'comb',
                    [self, other], cvx=self.cvx)

    def abs(self):
        """
        Return the absolute value of the expression. The input must be affine.

        Returns
        -------
        rsome.demod.Convex
            A convex expression representing the absolute value of the input
            affine expression.
        """

        shape = self.shape
        t = self.model.exist(shape)
        aux_constr = [self <= t, -self <= t]
        output = t

        return Convex(self.model, shape, 'abs', [self], output,
                      aux_var=[t], aux_constr=aux_constr)

    def rsocone(self, t, s):
        """
        Return a rotated second-order cone constraint of the form:
        
            ||x||^2 <= t * s

        where x is the a 1-D array or scalar expression, and t and s are 
        scalars. All expressions must be affine or constants.

        Parameters
        ----------
        t : rsome.demod.Expr, Real, np.ndarray
            A scalar expression on the right-hand side of the rotated second
            -order cone constraints.
        s : rsome.demod.Expr, Real, np.ndarray
            A scalar expression on the right-hand side of the rotated second
            -order cone constraints.
        
        Returns
        -------
        rsome.demod.Constr
            A rotated second-order cone constraint defined in the form 
            ||x||^2 <= t * s.
        """

        if isinstance(s, (np.ndarray, Expr)):
            if s.size != 1:
                raise ValueError(
                    "The expressions on the right-hand-size of the rotated "
                    "second-order cone inequality must be scalars."
                )

        return self.quolin(t) <= s

    def square(self):
        """
        Return the elementwise square of the expression. The input must be 
        affine.

        Returns
        -------
        rsome.demod.Convex
            A convex expression representing the elementwise square of the 
            input affine expression.
        """

        shape = self.shape
        size = self.size

        t = self.model.exist(size)
        inner = self.reshape(size)
        aux_constr = [RSOCone(inner[i], t[i], 1) for i in range(size)]
        output = t.reshape(shape)

        return Convex(self.model, shape, 'square', [self], output,
                      aux_var=[t], aux_constr=aux_constr)

    def sumsqr(self, axis=None):
        """
        Return the sum of squares of the expression along the specified axis.

        Parameters
        ----------
        axis : int or None, optional
            The axis along which to compute the sum of squares. If None, the
            sum of squares is computed over all elements. The default value is 
            None.
        
        Returns
        -------
        rsome.demod.Convex
            A convex expression representing the sum of squares of the input
            affine expression along the specified axis.
        """

        shape = agg_shape(self.shape, axis)
        coef = sum_coef(self.shape, axis)
        size = coef.shape[0]

        t = self.model.exist(size)
        inner = self.reshape(self.size)
        aux_constr = []
        for i in range(size):
            indices = coef[i].indices
            aux_constr.append(RSOCone(inner[indices], t[i], 1))
        output = t.reshape(shape)

        return Convex(self.model, shape, 'sumsqr', [self], output,
                      aux_var=[t], aux_constr=aux_constr, 
                      params={'axis': axis})
    
    def quolin(self, scale):
        """
        Return a quadratic-over-linear expression of the form:
        
             ||x||^2 / scale

        where x is the input affine expression, and scale is a scalar 
        expression or a constant.

        Parameters
        ----------
        scale : rsome.demod.Expr, Real, np.ndarray
            A scalar expression or a constant on the denominator of the
            quadratic-over-linear expression.
        
        Returns
        -------
        rsome.demod.Convex
            A convex expression representing the quadratic-over-linear
            expression of the input affine expression.
        """

        if not self.is_affine():
            raise ValueError("The input of a convex function must be affine.")

        if isinstance(scale, Real):
            scale = np.array(scale)
        if len(self.shape) > 1:
            raise ValueError(
                "The numerator of the quadratic-over-linear expression "
                "must be defined on a scalar or a 1-D array."
            )
        if scale.size != 1:
            raise ValueError(
                "The denominator of the quadratic-over-linear expression "
                "must be a scalar."
            )
        
        s = self.model.exist()
        aux_constr = [RSOCone(self, scale, s)]
        output = s

        return Convex(self.model, (), 'quolin', [self, scale], output,
                      aux_var=[s], aux_constr=aux_constr)

    def quad(self, Q):
        """
        Return a quadratic expression of the form:
        
            x.T * Q * x

        where x is the input affine expression, and Q is a constant symmetric 
        positive semidefinite matrix.

        Parameters
        ----------
        Q : np.ndarray
            A constant symmetric positive semidefinite matrix used in the
            quadratic expression.
        
        Returns
        -------
        rsome.demod.Convex
            A convex (or concave)expression representing the quadratic 
            function of the input affine expression.
        """

        if len(self.shape) != 1:
            raise ValueError("This function can only apply to 1-D arrays.")

        if (abs(Q - Q.T) > 1e-6).any():
            raise ValueError('The input matrix must be symmetrical.')
        eighvals = eigh(Q, eigvals_only=True).round(6)
        if (eighvals >= 0).all():
            sign = 1
        elif (eighvals <= 0).all():
            sign = -1
        else:
            raise ValueError('The input matrix must be semidefinite.')

        P = np.real(sqrtm(sign*Q))
        inner = P @ self

        if sign == 1:
            return inner.sumsqr()
        else:
            return - inner.sumsqr()

    def norm(self, degree=2, method='soc'):
        """
        Return the p-norm of the expression. The input must be affine.

        Parameters
        ----------
        degree : int, float, tuple, or str, optional
            The degree of the p-norm. If degree is specified as a tuple 
            (p, q), the degree is calculated as p/q. The default value of 
            degree is 2, and it must be no smaller than 1. If the degree
            is specified as 'inf' or np.inf, it indicates the infinity norm.

        method : 'soc' or 'exp', optional
            The method used to compute the p-norm. If method is 'soc', the
            p-norm is computed using the second-order cone representation. If
            method is 'exp' and the degree is specified as a floating point 
            number, the p-norm is computed using the exponential cone
            representation. The default value of method is 'soc'.
        
        Returns
        -------
        rsome.demod.Convex
            A convex expression representing the p-norm of the input affine
            expression.
        """

        if len(self.shape) != 1:
            raise ValueError("This function can only apply to 1-D array.")

        shape = ()
        if degree == 1:
            return self.abs().sum()
        elif degree == 2:
            r = self.model.exist(self.size)
            t = self.model.exist()
            aux_constr = [SOCone(r, t), r == self]
            return Convex(self.model, shape, 'norm', [self], t,
                          aux_var=[r, t], aux_constr=aux_constr,
                          params={'degree': degree})
        elif degree == np.inf or degree == 'inf':
            t = self.model.exist()
            aux_constr = [self <= t, -self <= t]
            return Convex(self.model, shape, 'norm', [self], t,
                          aux_var=[t], aux_constr=aux_constr,
                          params={'degree': degree})
        elif isinstance(degree, (Real, tuple)):
            p, q = degree if isinstance(degree, tuple) else (degree, 1)
            if p/q < 1:
                err = "The degree of the norm must be at least one."
                raise ValueError(err)
            if method == 'soc':
                if not isinstance(p, int) or not isinstance(q, int):
                    err = (
                        "The degree parameter must be integer or a fraction "
                        "of integers."
                    )
                    raise TypeError(err)

                r = self.model.exist(self.size + 1)
                aux_constr = [r[:self.size].sum() <= r[-1]]
                aux_constr += [IPCone(self[i], r[[i, -1]], [q, p-q])
                               for i in range(self.size)]
                return Convex(self.model, shape, 'norm', [self], r[-1],
                              aux_var=[r], aux_constr=aux_constr,
                              params={'degree': degree, 'method': method})
            elif method == 'exp':
                degree = p/q
                size = self.size
                r = self.model.exist((size, 3))
                s = self.model.exist((size, 3))
                aux_constr = [r[:, 2] == (degree - 1) * s[:, 2],
                              s[:, 2] >= self, s[:, 2] >= -self,
                              r[:, 1] == (degree - 1) * s[:, 1].sum(),
                              r[:, 0] == - s[:, 0]]
                aux_constr += [ExpoCone(r[i]) for i in range(size)]
                aux_constr += [ExpoCone(s[i]) for i in range(size)]
                output = s[:, 1].sum()

                return Convex(self.model, shape, 'norm', [self], output,
                              aux_var=[r, s], aux_constr=aux_constr,
                              params={'degree': degree, 'method': method})
            else:
                raise ValueError("Unknown method.")
        else:
            raise ValueError("Unsupported norm type.")

    def gmean(self, beta=None, axis=None):
        """
        Return the weighted geometric mean of along the specified axis in the 
        form of:

            (prod(x_i^beta_i))^(1/sum(beta_i))

        where x is the input affine expression, and beta is a vector of
        weights. If beta is not provided, it is assumed to be a vector of ones.

        Parameters
        ----------
        beta : list, or None, optional
            A vector of weights for the geometric mean. If None, it is 
            assumed to be a vector of ones. The default value is None.
        axis : int, or None, optional
            The axis along which to compute the geometric mean. If None, the
            geometric mean is computed over the entire array. The default 
            value is None.
        
        Returns
        -------
        rsome.demod.Convex
            A concave expression representing the weighted geometric mean of
            the input affine expression along the specified axis.
        """

        shape = agg_shape(self.shape, axis)
        coef = sum_coef(self.shape, axis)
        size = coef.shape[0]
        agg_dim = self.size // size
        if beta is None:
            beta = [1] * agg_dim
        t = self.model.exist(size)
        outer = self.reshape(self.size)
        aux_constr = []
        for i in range(size):
            indices = coef[i].indices
            aux_constr.append(IPCone(t[i], outer[indices], beta.copy()))
        output = t.reshape(shape)

        return Convex(self.model, shape, 'gmean', [self], output,
                      aux_var=[t], aux_constr=aux_constr, cvx=-1,
                      params={'beta': beta, 'axis': axis})

    def power(self, p, q=1):
        """
        Return the elementwise power of the input affine expression.

        Parameters
        ----------
        p : array-like
            The exponent for the power function.
        q : array-like, optional
            The denominator for the power function. The default value is 1.

        Returns
        -------
        rsome.demod.Convex
            The elementwise power of the input affine expression, represented
            as a Convex expression.
        """

        shape = np.broadcast_shapes(self.shape,
                                    np.array(p).shape,
                                    np.array(q).shape)
        ones = np.ones(shape)
        p_array, q_array = (ones*p).flatten(), (ones*q).flatten()
        size = int(np.prod(shape))

        if (p_array == q_array).all():
            return self.abs()
        elif (p_array < q_array).any():
            raise ValueError('Exponent values must be no smaller than one.')
        if (p_array % p_array.astype(int) > 0).any():
            raise TypeError('RSOME only supports integer exponents.')
        if (q_array % q_array.astype(int) > 0).any():
            raise TypeError('RSOME only supports integer exponents.')

        t = self.model.exist((2, size))
        if self.size == size:
            inner = self.reshape(size)
        else:
            inner = (self * np.ones(shape)).reshape(size)
        aux_constr = [t[1] == 1]
        for i, pitem, qitem in zip(range(size), p_array, q_array):
            if pitem == qitem:
                aux_constr.extend([inner[i] <= t[0, i], -inner[i] <= t[0, i]])
            else:
                new_cone = IPCone(inner[i], t[:, i], [qitem, pitem - qitem])
                aux_constr.append(new_cone)
        output = t[0].reshape(shape)

        return Convex(self.model, shape, 'power', [self], output,
                      aux_var=[t], aux_constr=aux_constr,
                      params={'p': p, 'q': q})

    def trace(self):
        """
        Return the trace of a square matrix expression.

        Returns
        -------
        rsome.demod.Expr
            The trace of the square matrix expression.
        """


        if len(self.shape) != 2:
            raise ValueError('The trace function only applies to 2-D arrays')
        dim = min(self.shape)

        return self[range(dim), range(dim)].sum()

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
        rsome.demod.Expr
            The lower triangular part of the matrix expression, with the
            specified diagonal offset.
        """

        if self.ndim < 2:
            raise ValueError(
                "This function can only be applied to arrays with at least "
                "two dimensions."
            )

        return Expr(self.model, self.shape, 'tril', [self],
                    cvx=self.cvx, params={'k': k}
                )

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
        rsome.demod.Expr
            The upper triangular part of the matrix expression, with the
            specified diagonal offset.
        """

        if self.ndim < 2:
            raise ValueError(
                "This function can only be applied to arrays with at least "
                "two dimensions."
            )

        return Expr(
            self.model, self.shape, 'triu', [self],
            cvx=self.cvx, params={'k': k}
        )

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
        rsome.demod.Expr
            The diagonal elements of the matrix expression, either as a 1-D 
            array or as a square matrix with zeros non-diagonal elements, 
            depending on the value of the fill parameter
        """

        if len(self.shape) != 2:
            raise ValueError(
                "The diag function can only be applied to arrays with two "
                "dimensions."
            )

        if fill:
            return Expr(
                self.model, self.shape, 'diag', [self],
                cvx=self.cvx, params={'fill': True}
            )
        else:
            dim = min(self.shape)
            return self[range(dim), range(dim)]

    def rootdet(self):
        """
        Return the n-th root of the determinant of a square matrix expression,
        where n is the dimension of the square matrix.

        Returns
        -------
        rsome.demod.Convex
            A concave expression representing the n-th root of the determinant
            of the square matrix expression.
        """

        is_sqmat(self)
        dim = self.shape[0]

        Z = self.model.exist((dim, dim))
        t = self.model.exist()

        aux_constr = [t <= Z.diag().gmean(),
                      self.schur(Z.tril(), Z.diag(fill=True))]
        output = t

        return Convex(self.model, (), 'rootdet', [self], output,
                      aux_var=[Z, t], aux_constr=aux_constr, cvx=-1)

    def expcone(self, outer, scale):
        """
        Return an elementwise exponential cone constraint of the form:
        
            scale_i * exp(inner_i / scale_i) <= outer_i

        where inner is an input array of affine expressions, scale and outer
        are the scaling and right-hand-side arrays of the constraint.

        Parameters
        ----------
        outer : rsome.demod.Expr, Real, np.ndarray
            An array of affine expressions or constants on the right-hand side
            of the exponential cone constraint.
        scale : rsome.demod.Expr, Real, np.ndarray
            An array of affine expressions or positive constants for scaling on
            the left-hand-side of the exponential cone constraint.

        Returns
        -------
        rsome.demod.Constr
            An exponential cone constraint of the form 
                scale_i * exp(inner_i / scale_i) <= outer_i
        """

        return self.pexp(scale) <= outer

    def pexp(self, scale):
        """
        Return elementwise perspective exponential operations in the form of:
                
            scale_i * exp(inner_i / scale_i)
        
        where inner is an input array of affine expressions, and scale is an
        array of positive values or expressions for scaling.

        Parameters
        ----------
        scale : rsome.demod.Expr, Real, np.ndarray
            An array of affine expressions or positive constants for scaling in
            the perspective exponential function.

        Returns
        -------
        rsome.demod.Convex
            A convex expression representing the perspective exponential
            function of the input affine expression.
        """

        self.match_model(scale)

        xvar = self.model.exist(3)

        if isinstance(scale, Real):
            scale = np.array(scale)

        shape = np.broadcast_shapes(self.shape, scale.shape)
        size = int(np.prod(shape))

        xvar = self.model.exist((3, size))
        aux_constr = [self == xvar[0].reshape(shape),
                      scale == xvar[2].reshape(shape)]
        for i in range(size):
            aux_constr.append(ExpoCone(xvar[:, i]))

        output = xvar[1].reshape(shape)

        return Convex(self.model, shape, 'pexp', [self, scale], output,
                      aux_var=[xvar], aux_constr=aux_constr)

    def exp(self):
        """
        Return the elementwise exponential of the input affine expression.

        Returns
        -------
        rsome.demod.Convex
            A convex expression representing the elementwise exponential of
            the input affine expression.
        """

        return self.pexp(1)

    def plog(self, scale):
        """
        Return elementwise perspective logarithm operations of the form:
        
            scale_i * log(inner_i / scale_i)

        where inner is an input array of affine expressions, and scale is an
        array of positive values or expressions for scaling.

        Parameters
        ----------
        scale : rsome.demod.Expr, Real, np.ndarray
            An array of affine expressions or positive constants for scaling in
            the perspective logarithm function.
        
        Returns
        -------
        rsome.demod.Convex
            A concave expression representing the perspective logarithm
            function of the input affine expression.
        """

        self.match_model(scale)

        xvar = self.model.exist(3)

        if isinstance(scale, Real):
            scale = np.array(scale)

        shape = np.broadcast_shapes(self.shape, scale.shape)
        size = int(np.prod(shape))

        xvar = self.model.exist((3, size))
        aux_constr = [self == xvar[1].reshape(shape),
                      scale == xvar[2].reshape(shape)]
        for i in range(size):
            aux_constr.append(ExpoCone(xvar[:, i]))

        output = xvar[0].reshape(shape)

        return Convex(self.model, shape, 'plog', [self, scale], output,
                      aux_var=[xvar], aux_constr=aux_constr, cvx=-1)

    def log(self):
        """
        Return the elementwise logarithm of the input affine expression.

        Returns
        -------
        rsome.demod.Convex
            A concave expression representing the elementwise logarithm of
            the input affine expression.
        """

        if not self.is_affine():
            err = "The input of a concave function must be affine."
            raise ValueError(err)

        return self.plog(1)

    def entropy(self):
        """
        Return the elementwise entropy function of the input affine expression
        in the form of:
        
            - sum(inner_i * log(inner_i))

        where inner is the input array of affine expressions.

        Returns
        -------
        rsome.demod.Convex
            A concave expression returned by the elementwise entropy function
            of the input array of affine expressions.
        """

        if not self.is_affine():
            err = "The input of a concave function must be affine."
            raise ValueError(err)

        if self.ndim != 1:
            err = "The input of the entropy function must be a 1-D array."
            raise ValueError(err)

        shape = ()
        size = self.size

        xvar = self.model.exist((3, size))
        aux_constr = [self == xvar[2], xvar[1] == 1]
        for i in range(size):
            aux_constr.append(ExpoCone(xvar[:, i]))
        output = xvar[0].sum()

        return Convex(self.model, shape, 'entropy', [self], output,
                      aux_var=[xvar], aux_constr=aux_constr, cvx=-1)

    def softplus(self):
        """
        Return the elementwise softplus function of the input affine expression
        in the form of:
        
            log(1 + exp(inner))

        where inner is the input affine expression.

        Returns
        -------
        rsome.demod.Convex
            A convex expression representing the elementwise softplus
            function of the input affine expression.
        """

        shape = self.shape
        size = self.size

        xvar = self.model.exist((2, 3, size))
        aux_constr = [xvar[1, 0] == self.reshape(size) + xvar[0, 0],
                      xvar[1, 2] == 1, xvar[0, 2] == 1,
                      xvar[1, 1] + xvar[0, 1] <= 1]
        for i in range(size):
            aux_constr.append(ExpoCone(xvar[0, :, i]))
            aux_constr.append(ExpoCone(xvar[1, :, i]))
        output = -xvar[0, 0].reshape(shape)

        return Convex(self.model, shape, 'softplus', [self], output,
                      aux_var=[xvar], aux_constr=aux_constr)

    def kldiv(self, p):
        """
        Return the Kullback-Leibler divergence from ``self`` to ``p``:

            D_KL(self || p) = sum(self_i * log(self_i / p_i))

        ``self`` and ``p`` are one-dimensional probability vectors. The
        reference vector ``p`` must be positive wherever ``self`` is positive.
        The expression is convex in ``self`` when ``p`` is fixed.

        Parameters
        ----------
        p : rsome.demod.Expr, Real, np.ndarray
            The one-dimensional reference probability vector.

        Returns
        -------
        rsome.demod.Convex
            A convex expression for the Kullback-Leibler divergence.
        """

        self.match_model(p)

        if self.ndim != 1:
            err = "This function can only apply to 1-D array."
            raise ValueError(err)
        p = p * np.ones(self.size) + self*0
        if p.ndim != 1:
            err = "This function can only apply to 1-D array."
            raise ValueError(err)

        return - p.plog(self).sum()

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
        rsome.demod.Expr
            An expression representing the sum of the input expression along
            the specified axis.
        """

        shape = agg_shape(self.shape, axis)

        return Expr(self.model, shape, 'sum', [self],
                            cvx=self.cvx, params={'axis': axis})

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
        rsome.demod.Expr
            An expression representing the cumulative sum of the input
            expression along the specified axis.
        """

        if axis is not None and not isinstance(axis, int):
            raise TypeError("Axis must be an integer or None.")

        shape = (self.size,) if axis is None else self.shape

        return Expr(self.model, shape, 'cumsum', [self],
                    cvx=self.cvx, params={'axis': axis})

    def __getitem__(self, item):

        size = self.size
        if self.indices is None:
            self.indices = np.arange(size).reshape(self.shape)
        shape = self.indices[item].shape

        return Expr(self.model, shape, '__getitem__', [self],
                    cvx=self.cvx, params={'item': item})


class Convex(Expr):
    """
    The Convex class creates an object representing a deterministic array of 
    convex or concaveexpressions.
    """

    def __init__(self, model, shape, method, inputs, output,
                 aux_var=[], aux_constr=[], cvx=1, params={}):
        """
        Create an object representing a deterministic array of convex or 
        concave expressions.

        Parameters
        ----------
        model : rsome.demod.Model
            The optimization model to which the convex or concave expressions
            belong.
        shape : tuple
            The shape of the convex or concave expressions.
        method : str
            The method used to create the convex or concave expressions.
        inputs : list
            A list of input expressions used to create the convex or concave
            expressions.
        output : rsome.demod.Expr
            The output expression representing the convex or concave
            expressions.
        aux_var : list, optional
            A list of auxiliary variables used in the convex or concave
            expressions.
        aux_constr : list, optional
            A list of auxiliary constraints used in the convex or concave
            expressions.
        cvx : {1, -1}, optional
            An integer indicating whether the expressions are convex (1) or
            concave (-1).
        params : dict, optional
            A dictionary of additional parameters used to create the convex
            or concave expressions.
        """
        
        for input_item in inputs:
            if isinstance(input_item, Expr):
                if input_item.disable_cvx:
                    err = (
                        "Convex/concave functions cannot be applied to this "
                        "expression."
                    )
                    raise ValueError(err)

        super().__init__(model, shape, method, inputs, cvx, params)

        self.output = output
        self.aux_var = aux_var
        self.aux_constr = aux_constr

    def all_aux_var(self):
        """
        Update and return a list of all auxiliary variables used in the
        convex or concave expressions, including those from the input
        expressions and the auxiliary constraints.

        Returns
        -------
        list
            A list of all auxiliary variables used in the convex or concave
            expressions.
        """

        aux_vars = super().all_aux_var()
        for c in self.aux_constr:
            aux_vars.extend(c.all_aux_var())

        return aux_vars

class Constr:
    """
    The Constr class creates an object representing deterministic constraints
    in an optimization model.
    """

    def __init__(self, expr, sense):
        """
        Create an object representing deterministic constraints in an
        optimization model.

        Parameters
        ----------
        expr : rsome.demod.Expr
            The expression on the left-hand side of the constraint.
        sense : {0, 1}
            The sense of the constraint, where 0 indicates an less less than
            or equal to inequality consstraint and 1 indicates an inequality
            constraint.
        
        Notes
        -----
        If the left-hand-side expression is a Conex type object, it must be
        convex and the sense must be 0, otherwise a ValueError will be raised.
        """

        if expr.cvx < 0:
            raise ValueError("Nonconvex constraints.")
        if expr.cvx != 0 and sense == 1:
            raise ValueError("Nonconvex constraints.")

        self.model = expr.model
        self.expr = expr
        self.sense = sense

    def __repr__(self):

        dim = self.expr.size
        if self.expr.cvx == 0:
            if isinstance(self.sense, int):
                eq = 'equality' if self.sense == 1 else 'inequality'
                ctype = f'linear {eq}' if self.sense == 1 else f'linear {eq}'
            else:
                if (self.sense == 1).all():
                    eq = 'equality'
                elif (self.sense == 0).all():
                    eq = 'inequality'
                else:
                    eq = 'equality/inequality'
                ctype = f'linear {eq}'
        else:
            ctype = 'convex'
        suffix = 's' if self.expr.size > 1 else ''

        return f"{dim} {ctype} constraint{suffix}"

    def all_aux_var(self):
        """
        Update and return a list of all auxiliary variables used in the
        left-hand-side of the constraints.
        """

        return self.expr.all_aux_var()

    def format(self):
        """
        Format the constraint into a list of linear or conic constraints.

        Returns
        -------
        list
            A list of linear or conic constraints representing the formatted
            constraint.
        """

        form = self.expr.format()
        all_constr = [LinConstr(form.model,
                                form.linear, form.const,
                                self.sense)]

        for c in self.expr.all_aux_constr():
            if isinstance(c, Constr):
                form = c.expr.format()
                all_constr.append(LinConstr(form.model, form.linear, 
                                            form.const, c.sense))
            else:
                all_constr.extend(c.format())

        return all_constr


class PWConstr:
    """
    The PWConstr class creates an object representing piecewise linear
    constraints in an optimization model.
    """

    def __init__(self, expr):
        """
        Create an object representing piecewise linear constraints in an
        optimization model.

        Parameters
        ----------
        expr : rsome.dro.Piecewise
            The expression on the left-hand side of the piecewise linear
            constraint.
        """

        self.expr = expr
        self.is_expected = expr.is_expected
    
    def __repr__(self):

        atype = 'affine'
        if hasattr(self, 'is_biaffine'):
            atype = 'biaffine' if self.is_biaffine else 'affine'
        
        return f'1 piecewise {atype} constraint'

class LinMatConstr:
    """
    The LinMatConstr class creates an object representing linear matrix
    inequality constraints in an optimization model.
    """

    def __init__(self, expr, equal=True):
        """
        Create an object representing linear matrix inequality constraints
        in an optimization model.

        Parameters
        ----------
        expr : rsome.dro.Expr
            The expression on the left-hand side of the linear matrix
            inequality constraint.
        equal : bool, optional
            A boolean indicating whether the upper triangular part of the
            matrix is enforced to be equal to the lower triangular part. In
            other words, it is used to add linear constraints to enforce the
            symmetry of the matrix. The default value is True.
        """

        self.model = expr.model
        self.expr = expr

        is_sqmat(expr)
        if expr.cvx != 0:
            err = (
                "Only affine expressions can be used in linear matrix "
                "inequalities."
            )
            raise ValueError(err)
        dim = expr.shape[0]
        self.dim = dim
        self.equal = equal

    def __repr__(self):

        dim = self.dim
        suffix = 's' if self.expr.size > 1 else ''

        return f"{dim}x{dim} linear matrix inequality constraint{suffix}"

    def format(self):
        """
        Format the linear matrix inequality constraint into a list of standard
        linear matrix inequality constraints.

        Returns
        -------
        list
            A list of standard linear matrix inequality constraints
            representing the formatted linear matrix inequality constraint.
        """

        form = self.expr.format().to_affine()

        return [LMIConstr(form.model, form.linear, form.const, self.equal)]

    def all_aux_var(self):
        """
        Return a empty list, as linear matrix inequality constraints do not
        have auxiliary variables.
        """

        return []

class SchurConstr:
    """
    The SchurConstr class creates an object representing Schur complement
    constraints in the form of:

        [ A  B ]
        [ B' C ] >= 0

    where A, B, and C are expressions or constant matrices.
    """

    def __init__(self, A, B, C):
        """
        Create an object representing Schur complement constraints in an
        optimization model.

        Parameters
        ----------
        A : rsome.dro.Expr
            The expression or constant matrix on the top-left block of the
            Schur complement constraint.
        B : rsome.dro.Expr or np.ndarray
            The expression or constant matrix on the top-right block of the
            Schur complement constraint. The transpose of this matrix is used
            for the bottom-left block of the Schur complement constraint.
        C : rsome.dro.Expr or np.ndarray or a numeric scalar
            The expression or constant matrix on the bottom-right block of the
            Schur complement constraint. If a numeric scalar is provided, it
            is converted to a 1x1 matrix.
        
        Notes
        -----
        If any of the inputs are expressions that are not affine, a ValueError
        is raised, indicating that linear matrix inequalities cannot be
        applied to the expression.
        """

        for expr in (A, B, C):
            if isinstance(expr, Expr):
                if expr.disable_cvx:
                    err = (
                        "Linear matrix inequalities cannot be applied to this"
                        "expression."
                    )
                    raise ValueError(err)

        self.model = A.model
        self.A = A
        self.B = B
        self.C = C
        self.dim1 = A.shape[0]
        self.dim2 = B.shape[1]

    def format(self):
        """
        Format the Schur complement constraint into a list of standard linear
        matrix inequality constraints.

        Returns
        -------
        list
            A list of standard linear matrix inequality constraints, which
            represent the formatted Schur complement constraint.
        """

        Aform = self.A.format(True)
        fmodel = Aform.model

        B = self.B
        Bform = (
            B.format(True)
            if isinstance(B, Expr)
            else fmodel.const_affine(B)
        )
        C = self.C
        Cform = (
            C.format(True)
            if isinstance(C, Expr)
            else fmodel.const_affine(C)
        )

        n, m = self.dim1, self.dim2

        row = (n+m) ** 2
        col = n**2 + n*m + m**2
        indices = schur_index(n, m).flatten()
        coef = csr_matrix((np.ones(row), indices, np.arange(row+1)),
                          shape=(row, col))
        linear = coef @ vstack((Aform.linear, Bform.linear, Cform.linear))
        const = concat((concat((Aform.const, Bform.const), axis=1),
                        concat((Bform.const.T, Cform.const), axis=1)))

        return [LMIConstr(fmodel, linear, const)]

    def all_aux_var(self):
        """
        Return a empty list, as Schur complement constraints do not have
        auxiliary variables.
        """

        return []


class Orthant:
    """
    The Orthant class creates an object representing orthant constraints in
    the format of:
    
        x_i >= 0 for all i in the specified indices (nonnegative orthant)
        or
        x_i <= 0 for all i in the specified indices (nonpositive orthant)

    where x is the input affine expression and the specified indices are
    provided as items of array indices.
    """

    def __init__(self, var, item, otype):
        """
        Create an object representing orthant constraints in an optimization
        model.

        Parameters
        ----------
        var : rsome.demod.Expr
            A 'variable' type expression to which the orthant constraints are
            applied.
        item : array-like
            The indices of the variables to which the orthant constraints are
            applied.
        otype : str
            The type of the orthant constraint ('NN' for nonnegative, 'NP'
            for nonpositive).
        
        Notes
        -----
        The orthant constraints can only be applied to 'variable' type
        expressions. If the input expression is not of type 'variable', a
        ValueError is raised.
        """

        self.model = var.model
        self.var = var
        self.item = item
        self.otype = otype

    def __repr__(self):

        size = len(self.item)
        suffix = 's' if size > 1 else ''
        orth_type = 'nonnegative' if self.otype == 'NN' else 'nonpositive'

        return f"{size} {orth_type} constraint{suffix}"

    def format(self):
        """
        Format the orthant constraints for the optimization model.

        Returns
        -------
        list
            A list of Bounds objects representing the formatted orthant
            constraints as upper or lower bounds.
        """

        indices = self.var.var_indices()
        if self.otype == 'NP':
            return [Bounds(self.model.fmodel, indices[self.item], 'UB')]
        else:
            return [Bounds(self.model.fmodel, indices[self.item], 'LB')]


class SOCone:
    """
    The SOCone class creates an object representing second-order cone
    constraints in the format of:
    
        || inner ||_2 <= outer

    where inner is an input affine expression and outer is a scalar affine.
    """

    def __init__(self, inner, outer):
        """
        Create an object representing second-order cone constraints in an
        optimization model.

        Parameters
        ----------
        inner : rsome.demod.Expr
            An input affine expression representing the inner part of the
            second-order cone constraint.
        outer : rsome.demod.Expr
            A scalar affine expression representing the outer part of the
            second-order cone constraint.
        """

        self.model = inner.model
        self.inner = inner
        self.outer = outer

    def all_aux_var(self):
        """
        Return a empty list, as second-order cone constraints do not have
        auxiliary variables.
        """

        return []

    def format(self):
        """
        Format the second-order cone constraint into a list of standard
        second-order cone and bound constraints.

        Returns
        -------
        list
            A list of standard second-order cone and bound constraints
            representing the formatted second-order cone constraint.
        """

        idx_inner = self.inner.var_indices()
        idx_outer = self.outer.var_indices().item()

        return [SOCDomain(self.model.fmodel, idx_inner, idx_outer),
                Bounds(self.model.fmodel, [idx_outer], 'LB')]


class RSOCone:
    """
    The RSOCone class creates an object representing rotated second-order cone
    constraints in the format of:
    
        || inner ||_2^2 <= outer1 * outer2

    where inner is an input affine expression and outer1, outer2 are scalar
    affine expressions.
    """

    def __init__(self, inner, outer1, outer2):
        """
        Create an object representing rotated second-order cone constraints
        in an optimization model.

        Parameters
        ----------
        inner : rsome.demod.Expr
            An input affine expression representing the inner part of the
            rotated second-order cone constraint.
        outer1 : rsome.demod.Expr
            A scalar affine expression representing the first outer part of
            the rotated second-order cone constraint.
        outer2 : rsome.demod.Expr
            A scalar affine expression representing the second outer part of
            the rotated second-order cone constraint.
        
        Notes
        -----
        The rotated second-order cone constraint
        
            || inner ||_2^2 <= outer1 * outer2
        
        is equivalent to the second-order conic representable constraints:

            2 * inner == u[:-1]
            u[-1] == outer1 - outer2
            v == outer1 + outer2
            || u ||_2 <= v
        
        where u and v are auxiliary variables. 
        """

        self.model = inner.model
        self.inner = inner
        self.outer1 = outer1
        self.outer2 = outer2

        size = self.inner.size
        u = inner.model.exist(size + 1)
        v = inner.model.exist()

        self.aux_vars = [u, v]
        self.aux_constrs = [u[:size] == 2*inner,
                            u[size] == outer1 - outer2,
                            v == outer1 + outer2,
                            SOCone(u, v)]

    def all_aux_var(self):
        """
        Return a list of all auxiliary variables used in the rotated
        second-order cone constraint, including those from the auxiliary
        constraints.
        """

        return self.aux_vars

    def format(self):
        """
        Format the rotated second-order cone constraint into a list of standard
        second-order cone and bound constraints.

        Returns
        -------
        list
            A list of standard second-order cone and bound constraints
            representing the formatted rotated second-order cone constraint.
        """

        aux_constrs = []
        for c in self.aux_constrs:
            aux_constrs.extend(c.format())

        return aux_constrs

class IPCone:
    """
    The IPCone class creates an object representing a generalized integer power
    cone constraints in the format of a weighted geometric mean:

        inner ** sum(beta_i) <= prod(outer_i ** beta_i)
    
    where inner is a scalar affine expression, outer is an array of affine
    expression, and beta is a list of positive integers.
    """

    def __init__(self, inner, outer, beta):
        """
        Create an object representing integer power cone constraints in an
        optimization model.

        Parameters
        ----------
        inner : rsome.demod.Expr
            An input scalar affine expression representing the inner part of
            the integer power cone constraint.
        outer : rsome.demod.Expr
            An array of affine expressions representing the outer part of the
            integer power cone constraint.
        beta : list of int
            A list of positive integers representing the degrees of the
            integer power cone constraint.
        
        Notes
        -----
        In the generalized integer power cone constraint, the inner expression
        must be a scalar affine expression, and the outer expression must have
        the same size as the length of the beta list. Otherwise, a ValueError
        will be raised, indicating a variable dimension error or a mismatch
        between the variable dimensions and the degrees.
        """

        self.model = inner.model
        self.inner = inner
        self.outer = outer
        if self.inner.size != 1:
            raise ValueError('Variable dimension error.')
        if self.outer.size != len(beta):
            raise ValueError('Variable dimension mismatches degrees.')

        self.beta = list(beta)

        self.aux_vars = []
        self.aux_constrs = []
        self.formatted = False

    def prep(self):
        """
        Prepare the generalized integer power cone constraint for recursive
        formatting by updateing the degree of the geometric mean to be a power
        of 2.

        Notes
        -----
        If the degree of the generalized integer power cone constraint is not a
        power of 2, the outer array and the beta list are updated, to include
        an array of auxiliary variables and additional integer degree, so that
        the total degree of the geometric mean constraint becomes a power of 2.
        """

        beta = self.beta.copy()
        degree = sum(beta)
        xbeta = int(2 ** np.ceil(np.log2(degree)) - degree)

        if xbeta > 0:
            model = self.model
            s = model.exist()
            self.beta += [xbeta]
            self.aux_vars = [s]
            self.aux_constrs = [s >= self.inner, s >= -self.inner]
            self.inner = s
            self.outer = self.outer.elecomb(s)

    def split(self):
        """
        Split the generalized integer power cone constraint into smaller
        subproblems, by recursively applying the geometric mean inequality.

        Returns
        -------
        tuple
            A tuple containing a list of auxiliary variables and a list of
            auxiliary constraints representing the split generalized integer
            power cone constraint.
        """

        model = self.model

        beta = self.beta
        degree = sum(beta)
        inner = self.inner
        outer = self.outer

        if len(beta) == 2 and beta[0] == beta[1]:
            self.aux_constrs += [inner.rsocone(outer[0], outer[1])]
        elif max(beta) >= degree/2:
            index = np.argmax(beta)
            mid = beta[index] - degree//2
            beta1 = beta[:index] + ([] if mid == 0 else [mid]) + beta[index+1:]
            if mid > 0:
                outer1 = outer
            else:
                idx = list(range(len(beta)))
                idx.remove(index)
                outer1 = outer[idx]

            u = model.exist()
            ipcone1 = IPCone(u, outer1, beta1)
            aux_var1, constr1 = ipcone1.split()

            self.aux_vars += [u] + aux_var1
            self.aux_constrs += [inner.rsocone(u, outer[index])] + constr1
        else:
            cum = np.cumsum(beta)
            index = np.argmax(cum >= degree/2)
            mid = degree//2 - cum[index-1]
            beta1 = beta[:index] + [mid]
            outer1 = outer[:index+1]
            if mid == beta[index]:
                beta2 = beta[index+1:]
                outer2 = outer[index+1:]
            else:
                beta2 = [beta[index] - mid] + beta[index+1:]
                outer2 = outer[index:]

            u = model.exist()
            v = model.exist()
            aux_var1, constr1 = IPCone(u, outer1, beta1).split()
            aux_var2, constr2 = IPCone(v, outer2, beta2).split()

            self.aux_vars += [u, v] + aux_var1 + aux_var2
            self.aux_constrs += [inner.rsocone(u, v)] + constr1 + constr2

        return self.aux_vars, self.aux_constrs

    def to_soc(self):
        """
        Convert the generalized integer power cone constraint into a list of
        second-order cone and linear constraints, by recursively applying the
        geometric mean inequality and introducing auxiliary variables.
        """

        if len(self.beta) == 1:
            self.aux_constrs += [self.inner <= self.outer,
                                 -self.inner <= self.outer]
        else:
            self.prep()
            self.split()

        self.formatted = True

    def all_aux_var(self):
        """
        Return a list of all auxiliary variables used in the generalized
        integer power cone constraint, including those from the auxiliary
        constraints.
        """

        if self.formatted == False:
            self.to_soc()

        aux_vars = self.aux_vars
        for c in self.aux_constrs:
            aux_vars.extend(c.all_aux_var())

        return aux_vars

    def format(self):
        """
        Format the generalized integer power cone constraint into a list of
        second-order cone and linear constraints, by recursively applying the
        geometric mean inequality and introducing auxiliary variables.

        Returns
        -------
        list
            A list of second-order cone and linear constraints representing the
            formatted generalized integer power cone constraint.
        """

        if self.formatted == False:
            self.to_soc()

        aux_constrs = []
        for c in self.aux_constrs:
            aux_constrs.extend(c.format())

        return aux_constrs


class ExpoCone:
    """
    The ExpoCone class creates an object representing exponential cone
    constraints in the format of:

        xvar[2] * exp(xvar[0] / xvar[2]) <= xvar[1], xvar[2] >= 0
    
    where xvar is an array of 3 variables.
    """

    def __init__(self, xvar):
        """
        Create an object representing exponential cone constraints in an
        optimization model.

        Parameters
        ----------
        xvar : rsome.demod.Expr
            An array of 3 variables representing the variables in the
            exponential cone constraint.
        """

        self.model = xvar.model
        self.xvar = xvar

    def all_aux_var(self):
        """
        Return a empty list, as exponential cone constraints do not have
        auxiliary variables.
        """

        return []

    def format(self):
        """
        Format the exponential cone constraint into a list of standard
        exponential cone constraints.

        Returns
        -------
        list
            A list of standard exponential cone constraints representing the
            formatted exponential cone constraint.
        """

        idx = self.xvar.var_indices()

        return [ECDomain(self.model.fmodel, idx)]


def fconcat(items):
    """
    Return a new vector expression that represents the concatenation of a
    collection of flattened expressions or arrays.

    Parameters
    ----------
    items : list or tuple
        A list or tuple of expressions or values to be concatenated.
    
    Returns
    -------
    rsome.demod.Expr
        A new expression representing the concatenation of the input
        expressions or values. This new expression is a vector (1-D array).
    """

    model = items[0].model
    size = sum(item.size for item in items)

    return Expr(model, (size,), method='concat', inputs=list(items), cvx=0)
