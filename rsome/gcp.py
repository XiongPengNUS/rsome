import numpy as np
import pandas as pd
import scipy.sparse as sp

from numbers import Real
from scipy.sparse import csr_matrix, coo_matrix

from .subroutines import *
from .solvers import def_solver
from .solvers import lpg_solver as lpg
from .solvers import eco_solver as eco
from .solvers import clb_solver as clb
from .solvers import grb_solver as grb
from .solvers import msk_solver as msk
from .solvers import cpt_solver as cpt

class Model:
    """
    The Model class creates a conic optimization model object.
    """

    def __init__(self):
        """
        Create a conic optimization model object.
        """

        self.obj = None
        self.sign = 1
        self.variables = []
        self.constrs = []
        self.lmicons = []
        self.bounds = []
        self.socdoms = []
        self.ecdoms = []
        self.last = 0

        self.solution = None
        self.primal = None
        self.dual = None

        self.primal_update = True
        self.dual_update = True

    def var(self, shape=(), vtype='C', name=None):
        """
        Returns a new variable array.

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
            The name of the variable array. 

        Returns
        -------
        var_array : rsome.gcp.Vars
            A new variable array.
        """

        vtypes = pd.Series(list(vtype)).str.upper().astype(str)
        if not vtypes.isin(['C', 'B', 'I']).all():
            msg = "Variable type can only be 'C' or 'B' or 'I'."
            raise ValueError(msg)
        if len(vtypes) > 1:
            vtype = vtypes.values.flatten()

        var_array = Vars(self, self.last, shape, vtype, name)
        self.last += var_array.size
        self.variables.append(var_array)

        return var_array

    def min(self, obj):
        """
        Specify the model objective to be minimized.

        Parameters
        ----------
        obj : rsome.gcp.Vars or rsome.gcp.Affine
            The objective function to be minimized.
        """

        if isinstance(obj, (Vars, Affine)):
            obj = obj.to_affine()

        self.obj = obj
        self.sign = 1
        self.primal_update = True
        self.dual_update = True

    def max(self, obj):
        """
        Specify the model objective to be maximized.

        Parameters
        ----------
        obj : rsome.gcp.Vars or rsome.gcp.Affine
            The objective function to be maximized.
        """

        if isinstance(obj, (Vars, Affine)):
            obj = obj.to_affine()

        self.obj = obj
        self.sign = -1
        self.primal_update = True
        self.dual_update = True

    def st(self, *args):
        """
        Add constraints to the model.
        
        Parameters
        ----------
        *args : rsome.gcp.LinConstr, rsome.gcp.Bounds, rsome.gcp.SOCDomain,
                rsome.gcp.ECDomain, rsome.gcp.LMIConstr
            The constraints to be added to the model.
        """

        for arg in args:
            if isinstance(arg, LinConstr):
                self.constrs.append(arg)
            elif isinstance(arg, Bounds):
                self.bounds.append(arg)
            elif isinstance(arg, SOCDomain):
                self.socdoms.append(arg)
            elif isinstance(arg, ECDomain):
                self.ecdoms.append(arg)
            elif isinstance(arg, LMIConstr):
                self.lmicons.append(arg)
                if arg.equal:
                    i, j = np.triu_indices(arg.dim, 1)
                    affine = Affine(arg.model, arg.linear, arg.const)
                    self.constrs.append(affine[i, j] == affine[j, i])
            else:
                raise TypeError("Unknown constraint type.")

        self.primal_update = True
        self.dual_update = True

    def const_affine(self, const):
        """
        Create an affine type expression that is equivalent to a constant.
        
        Parameters
        ----------
        const : Real or array-like
            The constant to be converted to an affine type expression.
        
        Returns
        -------
        affine : rsome.gcp.Affine
            The affine expresion that is equivalent to the constant.

        Examples
        --------
        >>> model = Model()
        >>> x = model.var(shape=(3,), vtype='C', name='x')
        >>> model.const_affine(1)
        >>> model.const_affine(np.array([1, 2, 3]))
        """

        if isinstance(const, Real):
            const = np.array(const)
        size = const.size
        linear = csr_matrix(([], [], [0]*(size+1)), shape=(size, self.last))

        return Affine(self, linear, const)

    def get_primal(self):
        """
        Return the primal form of the model as a convex conic optimization 
        program.

        Returns
        -------
        primal : rsome.gcp.GCProg
            The primal form of the model.
        """

        if len(self.variables) == 0:
            raise RuntimeError("No variable is defined for this model.")
        elif self.obj is None:
            raise RuntimeError("The objective function is undefined.")
        elif isinstance(self.obj, (Real, np.ndarray)):
            linear = csr_matrix(([], ([], [])), (1, self.last))
            self.obj = Affine(self, linear, np.array(self.obj).flatten())

        data_each_list = []
        indices_each_list = []
        constr_last = 0
        for constr in self.constrs:
            data_each_list.append(constr.linear.data)
            indices_each_list.append(constr.linear.indices)
            constr_last += constr.linear.shape[0]
            constr.last = constr_last
        data_each = tuple(data_each_list)
        indices_each = tuple(indices_each_list)

        if data_each:
            data = np.concatenate(data_each)
            indices = np.concatenate(indices_each)

            nnz = 0
            indptr = [0]
            for constr in self.constrs:
                indptr.extend(constr.linear.indptr[1:] + nnz)
                nnz += constr.linear.nnz

            row, col = len(indptr) - 1, self.last
            linear = csr_matrix((data, indices, indptr), (row, col))
            const_items = tuple(constr.const.flatten()
                                for constr in self.constrs)
            const = np.concatenate(const_items)
            sense_items = tuple(constr.sense.flatten()
                                for constr in self.constrs)
            sense = np.concatenate(sense_items)
        else:
            linear = csr_matrix(([], ([], [])), (1, self.last))
            const = np.array([0])
            sense = np.array([1])
        const = const.astype(float)

        obj = self.obj.linear.toarray().flatten().astype(float)
        vtype_items = [np.array([var.vtype] * var.size) if len(var.vtype) == 1
                       else np.array(list(var.vtype))
                       for var in self.variables]
        vtype = np.concatenate(vtype_items)
        ub = np.array([np.inf] * self.last)
        lb = np.array([-np.inf] * self.last)
        for b in self.bounds:
            if b.btype == 'UB':
                ub[b.indices] = 0
            elif b.btype == 'LB':
                lb[b.indices] = 0

        qmat = [[q.idx_outer] + list(q.idx_inner) for q in self.socdoms]
        xmat = [c.idx for c in self.ecdoms]
        lmi = [{'linear': c.linear, 'const': -c.const, 'dim': c.dim}
               for c in self.lmicons]

        formula = GCProg(
            linear, -const, sense, lmi,
            vtype, ub, lb,
            qmat, xmat, self.sign*obj
        )
        self.primal = formula
        self.primal_update = False

        return formula

    def get_dual(self, reduce=True):
        """
        Return the dual form of the model as a convex conic optimization 
        program.

        Parameters
        ----------
        reduce : bool, optional
            If True, the dual form of the model will be reformulated to reduce
            auxiliary variables and linear constraints related to second-order
            cones.
        
        Returns
        -------
        dual : rsome.gcp.GCProg
            The dual form of the model.
        """

        pform = self.do_math(primal=True)

        linear = csr_matrix(pform.linear.T)
        row, col = linear.shape
        all_row = row
        const = - pform.obj.copy()
        sense = np.zeros(row)
        idx_neg = (pform.ub == 0) & (pform.lb < 0)
        if (idx_neg).any():
            linear[idx_neg] = - linear[idx_neg]
            const[idx_neg] = - const[idx_neg]
        idx_free = (pform.ub > 0) & (pform.lb < 0)
        sense[idx_free] = 1
        idx_fixed = (pform.ub == pform.lb)
        if (idx_fixed).any():
            linear = linear[~idx_fixed]
            const = const[~idx_fixed]
            sense = sense[~idx_fixed]
            row = linear.shape[0]

        obj = - pform.const.copy()
        ub = np.zeros(col)
        lb = - np.inf * np.ones(col)
        ub[pform.sense == 1] = np.inf

        qmat = []
        idx_qmat = [idx for q in pform.qmat for idx in q]
        reduce = is_speye(linear[idx_qmat], len(idx_qmat)) and reduce
        if reduce:
            for q in pform.qmat:
                dq = list(linear[q].indices)
                qmat.append(dq)
                obj[dq[0]] *= -1
                linear[:, dq[0]] *= -1
                ub[dq[0]], lb[dq[0]] = - lb[dq[0]], 0

            idx_constr = np.delete(np.arange(row), idx_qmat)
            linear = linear[idx_constr]
            sense = sense[idx_constr]
            const = const[idx_constr]
            row, col = linear.shape
        elif pform.qmat:
            extra_col = 0
            for q in pform.qmat:
                qmat.append(list(col + extra_col + np.arange(len(q))))
                extra_col += len(q)

            extra_ub = np.inf * np.ones(extra_col)
            extra_lb = - np.inf * np.ones(extra_col)
            extra_lb[[q[0] - col for q in qmat]] = 0
            extra_block = csr_matrix(
                (np.ones(extra_col), (idx_qmat, np.arange(extra_col))),
                shape=(row, extra_col)
            )
            linear = sp.hstack((linear, extra_block))
            ub = np.concatenate((ub, extra_ub))
            lb = np.concatenate((lb, extra_lb))
            obj = np.concatenate((obj, np.zeros(extra_col)))
            row, col = linear.shape

        pxmat = pform.xmat
        num_ec = len(pxmat)
        if num_ec > 0:
            xmat = [col + i*3 + np.arange(3) for i in range(num_ec)]
            extra_col = num_ec * 3
            values = [-1, np.exp(-1), -1] * num_ec
            row_idx = np.array([ec[::-1] for ec in pxmat]).flatten()
            col_idx = np.arange(num_ec * 3)
            extra_block = sp.csr_matrix(
                (values, (row_idx, col_idx)),
                (all_row, extra_col)
            )
            if reduce:
                extra_block = extra_block[idx_constr]
            linear = sp.hstack((linear, extra_block))
            obj = np.hstack((obj, np.zeros(extra_col)))
            ub = np.hstack((ub, np.inf*np.ones(extra_col)))
            lb = np.hstack((lb, -np.inf*np.ones(extra_col)))
            row, col = linear.shape
        else:
            xmat = []

        plmi = pform.lmi
        num_psc = len(plmi)
        if num_psc > 0:
            extra_col = sum([each['dim']**2 for each in plmi])
            lmi = []
            current_col = 0
            all_linear = []
            all_const = [obj]
            for psc in plmi:
                each_dim = psc['dim']
                size = each_dim ** 2
                all_linear.append(psc['linear'])
                all_const.append(-psc['const'].flatten())

                values = np.ones(size)
                row_idx = np.arange(size)
                col_idx = col + current_col + row_idx
                lmi_linear = csr_matrix((values, (row_idx, col_idx)),
                                        (size, col + extra_col))
                lmi.append({'linear': lmi_linear,
                            'const': np.zeros((each_dim, each_dim)),
                            'dim': each_dim})
                current_col += size
            extra_block = sp.csr_matrix(sp.vstack(all_linear).T)
            obj = np.hstack((all_const))
            if reduce:
                extra_block = extra_block[idx_constr]
            linear = sp.hstack((linear, extra_block))
            ub = np.hstack((ub, np.inf*np.ones(extra_col)))
            lb = np.hstack((lb, -np.inf*np.ones(extra_col)))
            row, col = linear.shape
        else:
            lmi = []

        vtype = np.array(['C'] * col)
        formula = GCProg(linear, -const, sense, lmi, 
                         vtype, ub, lb, qmat, xmat, obj)
        self.dual = formula
        self.dual_update = False

        return formula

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
        program : rsome.gcp.GCProg
            A convex conic optimizatoin program defined by the model.
        """

        if primal:
            if self.primal is None or self.primal_update:
                return self.get_primal()
            else:
                return self.primal
        else:
            if self.dual is None or self.dual_update:
                return self.get_dual(reduce=reduce)
            else:
                return self.dual

    def solve(self, solver=None, display=True, log=False, params={}):
        """
        Solve the model, and update the solution attribute of the model by
        the solution result.
        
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

        self.solution = self.do_math().solve(solver, display, log, params)

    def get(self):
        """
        Return the objective value of the model.

        Returns
        -------
        objval : float
            The objective value of the model.
        """

        if self.solution is None:
            raise RuntimeError("No optimal solution available.")
        else:
            objval = self.sign*self.solution.objval + self.obj.const.item()
            return objval


class Vars:
    """
    The Vars class creates a decision variable array object.
    """

    __array_priority__ = 100

    def __init__(self, model, first, shape, vtype, name=None):
        """
        Create a variable object.
        
        Parameters
        ----------
        model : Model
            The model to which the variable belongs.
        first : int
            The index of the first element of the variable in the model.
        shape : int or tuple
            The shape of the variable.
        vtype : str
            The type of the variable.
        name : str, optional
            The name of the variable.
        """

        shape = (shape, ) if isinstance(shape, int) else tuple(shape)

        self.model = model
        self.first = first
        self.shape = shape
        self.size = int(np.prod(shape))
        self.last = first + self.size
        self.indices = None
        self.ndim = len(shape)
        self.vtype = vtype
        self.name = name

    def __repr__(self):

        var_name = f"{self.name}: " if self.name is not None else ""

        vtype = pd.Series(list(self.vtype)).unique()
        if len(vtype) == 1:
            all_types = {'C': 'continuous',
                         'B': 'binary',
                         'I': 'integer'}
            var_type = all_types[vtype.item()]
        else:
            if pd.Series(list(vtype)).isin(['C', 'B', 'I']).all():
                var_type = 'mixed-type'
            else:
                msg = "Variable type can only be 'C' or 'B' or 'I'."
                raise ValueError(msg)

        if self.shape == ():
            var_dim = 'an' if var_type[0] == 'i' else 'a'
        else:
            var_dim = 'x'.join([str(dim) for dim in self.shape])

        suffix = 's' if np.prod(self.shape) > 1 else ''

        return f"{var_name}{var_dim} {var_type} variable{suffix}"

    def get_indices(self):
        """
        Return the indices of the variable.

        Returns
        -------
        indices : np.ndarray
            The indices of the variable.
        """

        if self.indices is None:
            self.indices = np.arange(self.first, self.last)

        return self.indices

    def to_affine(self):
        """
        Return the equivalent affine expression of the variable.

        Returns
        -------
        affine : rsome.gcp.Affine
            The equivalent affine expression of the variable.
        """

        rows = self.size

        data = np.ones(rows)
        indices = self.first + np.arange(rows)
        indptr = np.arange(rows+1)

        linear = csr_matrix(
            (data, indices, indptr),
            shape=(rows, self.model.last)
        )

        const = np.zeros(self.shape)

        return Affine(self.model, linear, const)

    def __getitem__(self, item):

        var_idx =  np.arange(self.first, self.last).reshape(self.shape)
        indices = var_idx[item]
        size = indices.size
        indptr = np.arange(size + 1)
        values = np.ones(size)
        linear = csr_matrix(
            (values, indices.flatten(), indptr),
            shape=(size, self.model.last)
        )

        return Affine(self.model, linear, np.zeros(indices.shape))

    def __mul__(self, other):

        return self.to_affine().__mul__(other)

    def __rmul__(self, other):

        return self.to_affine().__mul__(other)

    def __matmul__(self, other):

        return self.to_affine().__matmul__(other)

    def __rmatmul__(self, other):

        return self.to_affine().__rmatmul__(other)

    @property
    def T(self):

        return self.to_affine().T

    def __neg__(self):

        return self.to_affine().__neg__()

    def __add__(self, other):

        return self.to_affine().__add__(other)

    def __radd__(self, other):

        return self.__add__(other)

    def __sub__(self, other):

        return self.__add__(-other)

    def __rsub__(self, other):

        return (-self).__add__(other)

    def reshape(self, shape):

        """
        Reshape the variable.

        Parameters
        ----------
        shape : tuple
            The new shape of the variable.
        
        Returns
        -------
        variable : rsome.gcp.Affine
            The equivalent affine expression of the reshaped variable.
        """

        return self.to_affine().reshape(shape)

    def sum(self, axis=None):
        """
        Return the sum of the variable along the given axis.

        Parameters
        ----------
        axis : int, tuple, optional
            The axis along which the sum is computed. If None, the sum of the
            variable is returned. It specified as an integer or a tuple of
            integers, the sum is computed along the specified axis or axes.
        
        Returns
        -------
        variable : rsome.gcp.Affine
            The affine expression representing the summation of variables.
        """

        return self.to_affine().sum(axis)

    def cumsum(self, axis=None):
        """
        Return the cumulative sum of the variable along the given axis.

        Parameters
        ----------
        axis : int, tuple, optional
            The axis along which the cummulative sum is computed. The default
            (None) is to compute the cumsum over the flattened array.
            
        Returns
        -------
        variable : rsome.gcp.Affine
            The affine expression representing the cumulative sum of
            expressions.
        """
    
        return self.to_affine().cumsum(axis)

    def __le__(self, other):

        if isinstance(other, (Real, np.ndarray)):
            if (other == np.array(0)).all():
                return Bounds(
                    self.model, 
                    np.arange(self.first, self.last), 'UB'
                )

        return self.to_affine().__le__(other)

    def __ge__(self, other):

        if isinstance(other, (Real, np.ndarray)):
            if (other == np.array(0)).all():
                return Bounds(
                    self.model, 
                    np.arange(self.first, self.last), 'LB'
                )

        return self.to_affine().__ge__(other)

    def __eq__(self, other):

        return self.to_affine().__eq__(other)

    def __rshift__(self, other):

        return self.to_affine().__rshift__(other)

    def __lshift__(self, other):

        return self.to_affine().__lshift__(other)

    def get(self):

        """
        Return the optimal solution of the decision variable.

        Returns
        -------
        value : np.ndarray or float
            The optimal solution of the decision variable.
        """

        solution = self.model.solution
        if np.isnan(solution.objval):
            raise RuntimeError(
                "No optimal solution available. "
                f"{solution.solver} solution status: {solution.status}"
            )

        indices = range(self.first, self.first + self.size)
        var_sol = np.array(solution.x)[indices]
        if self.shape == ():
            var_sol = var_sol[0]
        else:
            var_sol = var_sol.reshape(self.shape)

        return var_sol


class Affine:
    """
    The Affine class creates an affine expression array object.
    """

    __array_priority__ = 100

    def __init__(self, model, linear, const):

        """
        Create an affine expression object.

        Parameters
        ----------
        model : Model
            The model to which the affine expression belongs.
        linear : csr_matrix
            The linear coefficients of the affine expression.
        const : np.ndarray
            The constant term of the affine expression.
        
        Returns
        -------
        affine : rsome.gcp.Affine
            The affine expression object.
        """

        const = np.array(const)

        self.model = model
        self.linear = linear
        self.const = const
        self.shape = const.shape
        self.size = const.size
        self.ndim = len(self.shape)

    def __repr__(self):

        if self.shape == ():
            expr_dim = 'an'
        else:
            expr_dim = 'x'.join([str(dim) for dim in self.shape])
        suffix = 's' if self.size > 1 else ''

        return f"{expr_dim} affine expression{suffix}"

    def to_affine(self):

        return self
 
    def __getitem__(self, item):

        const = self.const[item]
        index = np.arange(self.size).reshape(self.shape)[item].flatten()
        linear = self.linear[index, :]

        return Affine(self.model, linear, const)

    def __mul__(self, other):

        const = self.const * other
        if isinstance(other, Real):
            linear = other * self.linear
        else:
            other = check_numeric(other, toarray=True)
            linear = mul_coef(self.shape, other) @ self.linear

        return Affine(self.model, linear, const)

    def __rmul__(self, other):

        return self.__mul__(other)

    def __matmul__(self, other):

        if sp.issparse(other) and self.ndim in [1, 2]:
            const = self.const @ other
            coef = sparse_matmul_coef(self.shape, coo_matrix(other))
        else:
            other = check_numeric(other, toarray=True)
            const = self.const @ other
            coef = matmul_coef(self.shape, other, const.shape) 
        
        linear = coef @ self.linear
        return Affine(self.model, linear, const)

    def __rmatmul__(self, other):

        if sp.issparse(other) and self.ndim in [1, 2]:
            const = other @ self.const
            coef = sparse_rmatmul_coef(self.shape, coo_matrix(other))
        else:
            other = check_numeric(other, toarray=True)
            const = other @ self.const
            coef = rmatmul_coef(self.shape, other, const.shape) 
        
        linear = coef @ self.linear
        return Affine(self.model, linear, const)

    @property
    def T(self):

        linear = tp_coef(self.shape) @ self.linear
        const = self.const.T

        return Affine(self.model, linear, const)

    def __neg__(self):

        return Affine(self.model, -self.linear, -self.const)

    def __add__(self, other):

        if isinstance(other, Real):
            const = self.const + other
            linear = self.linear
        elif isinstance(other, np.ndarray):
            const = self.const + other
            shape = const.shape
            if self.shape != shape:
                linear = (self * np.ones(shape)).linear
            else:
                linear = self.linear
        else:
            other = other.to_affine()
            if self.model is not other.model:
                raise ValueError("Models of operands mismatch.")
            const = self.const + other.const
            shape = const.shape
            if self.shape != shape:
                left_linear = (self * np.ones(shape)).linear
            else:
                left_linear = self.linear
            if other.shape != shape:
                right_linear = (other * np.ones(shape)).linear
            else:
                right_linear = other.linear

            linear = left_linear + right_linear

        return Affine(self.model, linear, const)

    def __radd__(self, other):

        return self.__add__(other)

    def __sub__(self, other):

        return self.__add__(-other)

    def __rsub__(self, other):

        return (-self).__add__(other)

    def reshape(self, shape):
        """
        Return the reshaped affine expression.

        Parameters
        ----------
        shape : int, tuple
            The new shape of the affine expression.

        Returns
        -------
        affine : rsome.gcp.Affine
            The reshaped affine expression.
        
        >>> from rsome import demod as dm
        >>> model = dm.Model()
        >>> x = model.var((2, 3))
        >>> y = model.var(9)
        >>> (x + 2).reshape(6)
        6 affine expressions
        >>> (3 * y).reshape((3, 3))
        3x3 affine expressions
        """

        const = self.const.reshape(shape)

        return Affine(self.model, self.linear, const)

    def sum(self, axis=None):
        """
        Return the sum of the affine expression along the given axis.

        Parameters
        ----------
        axis : int, tuple, optional
            The axis along which the sum is computed. If None, the sum of all
            elements is returned. If specified as an integer or a tuple of
            integers, the sum is computed along the specified axis or axes.

        Returns
        -------
        affine : rsome.gcp.Affine
            The affine expression representing the summation.

        >>> from rsome import demod as dm
        >>> model = dm.Model()
        >>> x = model.var((2, 3))
        >>> (x + 1).sum()
        an affine expression
        >>> (2 * x).sum(axis=0)
        3 affine expressions
        >>> (x + 1).sum(axis=1)
        2 affine expressions
        """

        const = self.const.sum(axis=axis)
        if self.size == 0:
            linear = csr_matrix((1, self.linear.shape[1]))
        else:
            linear = sum_coef(self.shape, axis) @ self.linear

        return Affine(self.model, linear, const)

    def cumsum(self, axis=None):
        """
        Return the cumulative sum of the affine expression along the given
        axis.

        Parameters
        ----------
        axis : int, tuple, optional
            The axis along which the cumulative sum is computed. The default
            (None) is to compute the cumsum over the flattened array.

        Returns
        -------
        affine : rsome.gcp.Affine
            The affine expression representing the cumulative summation.
        """

        const = np.cumsum(self.const, axis=axis)
        if self.size == 0:
            linear = csr_matrix((1, self.linear.shape[1]))
        else:
            linear = cumsum_coef(self.shape, axis) @ self.linear

        return Affine(self.model, linear, const)

    def __le__(self, other):

        left = self - other

        return LinConstr(left.model, left.linear, left.const, 0)

    def __ge__(self, other):

        left = other - self

        return LinConstr(left.model, left.linear, left.const, 0)

    def __eq__(self, other):

        left = other - self

        return LinConstr(left.model, left.linear, left.const, 1)

    def __rshift__(self, other):

        left = self - other
        if len((left.shape)) != 2:
            raise ValueError(
                "Only two-dimensional arrays can be used in linear matrix "
                "inequalities."
            )
        if left.shape[0] != left.shape[1]:
            raise ValueError(
                "Only squared matrix can be used in linear matrix "
                "inequalities."
            )

        return LMIConstr(left.model, left.linear, left.const)

    def __lshift__(self, other):

        return (-self).__rshift__(-other)


class LinConstr:
    """
    The LinConstr class creates a linear constraint object.
    """

    def __init__(self, model, linear, const, sense):
        """
        Create a linear constraint object.

        Parameters
        ----------
        model : Model
            The model to which the constraint belongs.
        linear : csr_matrix
            The coefficient matrix of the linear constraint.
        const : np.ndarray
            The constant term of the linear constraint.
        sense : int or np.ndarray
            The sense of the linear constraint. The value 0 represents
            inequalities and 1 represents equalities.

        Returns
        -------
        constr : rsome.gcp.LinConstr
            A linear constraint object.
        """

        self.model = model
        self.linear = linear
        self.const = const
        if isinstance(sense, np.ndarray):
            self.sense = sense
        else:
            self.sense = np.array([sense] * linear.shape[0])

    def __repr__(self):

        size = self.linear.shape[0]
        if (self.sense == 1).all():
            ctype = 'equality'
        elif (self.sense == 0).all():
            ctype = 'inequality'
        else:
            ctype = 'equality/inequality'

        if size == 1:
            return f"a linear {ctype} constraint"
        else:
            return f"{size} linear {ctype} constraints"

class LMIConstr:
    """
    The LMIConstr class creates a linear matrix inequality object.
    """

    def __init__(self, model, linear, const, equal=True):
        """
        Create a linear matrix inequality object.

        Parameters
        ----------
        model : Model
            The model to which the constraint belongs.
        linear : csr_matrix
            The coefficient matrix of the linear matrix inequality.
        const : np.ndarray
            The constant term of the linear matrix inequality.
        equal : bool, optional
            If True, additional linear equality constraints are added to 
            enforce the upper and lower triangular elements are the same.

        Returns
        -------
        constr : rsome.gcp.LMIConstr
            A linear matrix inequality object.
        """

        self.model = model
        self.linear = linear
        self.const = const
        dim = int(linear.shape[0] ** 0.5)
        if dim**2 != linear.shape[0]:
            raise ValueError(
                "Expression used in Linear matrix inequality can only be "
                "square matrices.")
        self.dim = dim
        self.equal = equal

    def __repr__(self):

        dim = self.dim

        return f"a {dim} x {dim} linear matrix inequality"

class Bounds:
    """
    The Bounds class creates a variable bound (nonnegative or nonpositive) 
    constraint object.
    """

    def __init__(self, model, indices, btype):
        """
        Create a variable bound constraint object.

        Parameters
        ----------
        model : Model
            The model to which the constraint belongs.
        indices : array-like
            The indices of the bounded variables.
        btype : str
            The type of bound. The value ``'UB'`` represents nonpositive, as 
            the upper bounds are zeros, and ``'LB'`` represents nonnegative, 
            as the lower bounds are zeros.

        Returns
        -------
        bounds : rsome.gcp.Bounds
            A variable bound constraint object.
        """

        self.model = model
        self.indices = indices
        self.btype = btype

class SOCDomain:
    """
    The SOCDomain class creates a second-order cone constraint object. 
    """

    def __init__(self, model, idx_inner, idx_outer):
        """
        Create a second-order cone constraint object.

        Parameters
        ----------
        model : Model
            The model to which the constraint belongs.
        idx_inner : array-like
            The indices of the variables in the inner part of the cone.
        idx_outer : int
            The index of the variable in the outer part of the cone.

        Returns
        -------
        soc : rsome.gcp.SOCDomain
            A second-order cone constraint object.
        """

        self.model = self
        self.idx_inner = idx_inner
        self.idx_outer = idx_outer

class ECDomain:
    """
    The ECDomain class creates an exponential cone constraint object.
    """

    def __init__(self, model, idx):
        """
        Create an exponential cone constraint object.

        Parameters
        ----------
        model : Model
            The model to which the constraint belongs.
        idx : array-like
            The indices of the variables in the exponential cone constraint.

        Returns
        -------
        ec : rsome.gcp.ECDomain
            An exponential cone constraint object.
        """

        self.model = self
        self.idx = idx

class GCProg:
    """
    The GCProg class creates a convex conic optimization program object.
    """

    def __init__(self, linear, rconst, sense, lmi,
                 vtype, ub, lb, qmat, xmat, obj):
        """
        Create a convex conic optimization program object.

        Parameters
        ----------
        linear : csr_matrix
            The coefficient matrix of linear constraints.
        rconst : np.ndarray
            The constant terms of linear constraints.
        sense : np.ndarray
            The senses of linear constraints. The value 0 represents
            inequalities and 1 represents equalities.
        lmi : list
            The positive semidefinite cone constraints. Each element is a
            dictionary with keys ``'linear'``, ``'const'``, and ``'dim'``.
        vtype : np.ndarray
            The types of decision variables. The value ``'C'`` represents
            continuous variables, ``'B'`` represents binary variables, and
            ``'I'`` represents general integer variables.
        ub : np.ndarray
            The upper bounds of decision variables.
        lb : np.ndarray
            The lower bounds of decision variables.
        qmat : list
            The second-order cone constraints. Each element is a list of
            variable indices defining one cone constraint.
        xmat : list
            The exponential cone constraints. Each element is a list of
            variable indices defining one cone constraint.
        obj : np.ndarray
            The coefficients of the objective function.

        Returns
        -------
        program : rsome.gcp.GCProg
            A convex conic optimization program object.
        """

        self.obj = obj
        self.linear = linear
        self.const = rconst
        self.sense = sense
        self.vtype = vtype
        self.ub = ub
        self.lb = lb
        self.qmat = qmat
        self.xmat = xmat
        self.lmi = lmi
    
    def copy(self):
        
        return GCProg(
            self.linear.copy(), self.const.copy(), self.sense.copy(),
            self.lmi.copy(), self.vtype.copy(), self.ub.copy(),
            self.lb.copy(), self.qmat.copy(), self.xmat.copy(),
            self.obj.copy()
        )

    def __repr__(self):

        linear = self.linear
        nc, nb, ni = (sum(self.vtype == 'C'),
                      sum(self.vtype == 'B'),
                      sum(self.vtype == 'I'))
        nineq, neq = sum(self.sense == 0), sum(self.sense == 1)
        nnz = self.linear.indptr[-1]

        string = (
            '=============================================\n'
            f'Number of variables:           {linear.shape[1]}\n'
            f'Continuous/binaries/integers:  {nc}/{nb}/{ni}\n'
            '---------------------------------------------\n'
            f'Number of linear constraints:  {linear.shape[0]}\n'
            f'Inequalities/equalities:       {nineq}/{neq}\n'
            f'Number of coefficients:        {nnz}\n'
            '---------------------------------------------\n'
            f'Number of SOC constraints:     {len(self.qmat)}\n'
            '---------------------------------------------\n'
            f'Number of ExpCone constraints: {len(self.xmat)}\n'
            '---------------------------------------------\n'
            f'Number of PSCone constraints:  {len(self.lmi)}\n'
            '=============================================\n'
        )

        return string


    def show(self):
        """
        Return the program in a tabular form.

        The returned table includes the objective function, linear
        constraints, second-order cone constraints, exponential cone
        constraints, positive semidefinite cone constraints, and variable
        bounds and types.

        Returns
        -------
        table : pd.DataFrame
            A table representation of the program.
        """

        var_names = ['x{0}'.format(i)
                     for i in range(1, self.linear.shape[1] + 1)]
        constr_names = ['LC{0}'.format(j)
                        for j in range(1, self.linear.shape[0] + 1)]
        table = pd.DataFrame(self.linear.todense(), columns=var_names,
                             index=constr_names)
        table['Sense'] = ['==' if sense else '<=' for sense in self.sense]
        table['Constant'] = self.const

        obj_row = pd.DataFrame(
            self.obj.reshape((1, self.obj.size)),
            columns=table.columns[:-2], index=['Obj']
        )
        ub = pd.DataFrame(
            self.ub.reshape((1, self.ub.size)),
            columns=table.columns[:-2], index=['UB']
        )
        lb = pd.DataFrame(
            self.lb.reshape((1, self.lb.size)),
            columns=table.columns[:-2], index=['LB']
        )
        vtype = pd.DataFrame(
            self.vtype.reshape((1, self.vtype.size)),
            columns=table.columns[:-2], index=['Type']
        )
        if self.qmat:
            n = len(self.qmat)
            indices = np.concatenate([q for q in self.qmat])
            values = np.concatenate([[-1.0] + [1.0]*(len(q)-1)
                                     for q in self.qmat])
            indptr = [0] * (n + 1)
            for i in range(n):
                indptr[i+1] = indptr[i] + len(self.qmat[i])
            constr_names = ['QC{0}'.format(j) for j in range(1, n + 1)]
            soc = pd.DataFrame(
                csr_matrix(
                    (values, indices, indptr),
                    shape=(n, self.linear.shape[1])
                ).todense(),
                columns=var_names, index=constr_names
            )
        else:
            soc = pd.DataFrame([])

        if self.xmat:
            n = len(self.xmat)
            indices = np.concatenate([e for e in self.xmat])
            values = np.concatenate([[1.0]*(len(e)) for e in self.xmat])
            indptr = [0] * (n + 1)
            for i in range(n):
                indptr[i+1] = indptr[i] + len(self.xmat[i])
            constr_names = ['EC{0}'.format(j) for j in range(1, n + 1)]
            xpc = pd.DataFrame(
                csr_matrix(
                    (values, indices, indptr),
                    shape=(n, self.linear.shape[1])
                ).todense(),
                index=constr_names, columns=var_names
            )
        else:
            xpc = pd.DataFrame([])

        if self.lmi:
            linear_list = []
            for c in self.lmi:
                linear_list.append(c['linear'])

            left = sp.vstack(linear_list).toarray()

            right = np.concatenate([c['const'].flatten() for c in self.lmi])

            var_names = ['x{0}'.format(i)
                         for i in range(1, self.linear.shape[1] + 1)]

            name_items = [[f'PSDC{i+1}'] * (c['dim'] ** 2)
                          for i, c in enumerate(self.lmi)]
            constr_names = np.concatenate(name_items)

            psdc = pd.DataFrame(left, columns=var_names, index=constr_names)

            psdc['Sense'] = '>>'
            psdc['Constant'] = right
        else:
            psdc = pd.DataFrame([])

        table = pd.concat(
            [obj_row, table, soc, xpc, psdc, ub, lb, vtype],
            axis=0
        )

        return table.astype('object').fillna('-')

    def solve(self, solver=None, display=True, log=False, params={}):
        """
        Solve the program.

        Parameters
        ----------
        solver : str or function object, optional
            The solver to be used for solving the program. If unspecified, a
            default solver will be selected based on the program's properties.
            It can also be specified as a string, which can be ``'scipy'``,
            ``'ecos'``, ``'clarabel'``, ``'gurobi'``, ``'mosek'``, or
            ``'copt'``. A custom solver object with a ``solve`` method is
            also accepted.
        display : bool, optional
            If True, the solution status and time will be displayed.
        log : bool, optional
            If True, the solver log will be displayed.
        params : dict, optional
            The parameters to be passed to the solver. The keys of the
            dictionary should be the names of the parameters, and the values
            should be the values of the parameters.

        Returns
        -------
        solution : rsome.solvers.solution.Solution
            The solution object returned by the solver.
        """

        if not solver:
            sol_fun = def_solver.solve
        elif isinstance(solver, str):
            try:
                solver_dict = {'scipy': lpg, 'ecos': eco, 'clarabel': clb,
                               'gurobi': grb, 'mosek': msk, 'copt': cpt}
                sol_fun = solver_dict[solver.lower()].solve
            except KeyError:
                raise KeyError("Unknown solver.")
        else:
            sol_fun = solver.solve

        return sol_fun(self, display, log, params)
