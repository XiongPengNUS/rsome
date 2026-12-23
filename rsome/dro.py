import numpy as np
import pandas as pd
from collections.abc import Iterable
from numbers import Real

from .demod import Model as DetModel
from .demod import Constr, PWConstr, LinMatConstr, Orthant, SchurConstr
from .demod import SOCone, RSOCone, IPCone, ExpoCone
from .demod import Expr, fconcat
from .ro import Model as ROModel
from .ro import ROExpr, prog_to_constrs
from .subroutines import *


class Model:
    """
    A class for representing a distributionally robust optimization (DRO) model
    with a specified number of scenarios.
    """

    def __init__(self, ns=1):
        """
        Create a DRO model with a specified number of scenarios.

        Parameters
        ----------
        ns : int, optional
            The number of scenarios in the DRO model. Default is 1.
        """

        self.ns = ns
        self.obj = None
        self.sign = 1

        self.obj_val = None
        self.dvar_exprs = []
        
        self.romodel = ROModel(top=self)

        self.expectation = DetModel(top=self)
        self.probability = DetModel(top=self)
        self.p = self.probability.var(ns)

        self.random = []
        self.mean_random = []
        self.rdim = 0

        self.obj = None
        self.objvar = None
        self.obj_ambiguity = None
        self.all_constrs = []

        self.primal = None
        self.dual = None
        self.solution = None
    
    def dvar(self, shape=(), vtype='C', name=None):
        """
        Return a decision variable defined for the DRO model.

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
        var_expr : DROExpr
            A DRO expression representing the decision variable.
        
        Notes
        -----
        All decision variables are initially defined to be non-adaptive. To
        make a decision variable adaptive, use the `adapt` method of the
        `DROExpr` class.
        """

        romodel = self.romodel
        roexpr = romodel.to_roexpr(romodel.decision.exist(shape, vtype, name))
        roexpr.method = 'ewra'

        var_expr = DROExpr(roexpr, events=[set(range(self.ns))],
                           is_expected=False)

        return var_expr
    
    def rvar(self, shape=(), name=None):
        """
        Return a random variable defined for the DRO model.

        Parameters
        ----------
        shape : tuple, optional
            The shape of the random variable. Default is () (scalar).
        name : str, optional
            The name of the random variable. Default is None.

        Returns
        -------
        rand_expr : RandVar
            A random variable expression representing the random variable.
        """

        mean_expr = self.expectation.var(shape)
        rand_expr = RandVar(self.romodel.rvar(shape, name), mean_expr)
        self.random.append(rand_expr)
        self.rdim += rand_expr.size
        
        return rand_expr
    
    def ambiguity(self):
        """
        Return an ambiguity set for the DRO model.

        Returns
        -------
        amb_set : Ambiguity
            An ambiguity set object for defining support, expectation, and
            probability constraints on the random variables.
        """

        return Ambiguity(self)
    
    def def_obj(self, obj, sign):
        """
        Define the objective function of the DRO model.

        Parameters
        ----------
        obj : rsome.dro.DROExpr, rsome.dro.Piecewise, or numeric scalar
            The objective function expression to be minimized or maximized.
        sign : int
            The sign of the objective function. 1 for minimizing the 
            objective, and -1 for maximizing the objective.
        
        Notes
        -----
        The objective must be a scalar (a variable, an expression or array
        with size one, or a real number). It must be affine, biaffine, or
        convex for minimization and concave for maximization.        
        """

        if isinstance(obj, (DROExpr, Real)):
            if isinstance(obj, DROExpr):
                if obj.model is not self.romodel.decision:
                    raise ValueError(
                        "The objective function is defined for a different "
                        "model."
                    )
                if sign * obj.cvx < 0:
                    raise ValueError("The objective is nonconvex.")
                if obj.is_biaffine:
                    raise RuntimeError(
                        "Uncertainty set for the objective function is "
                        "undefined."
                    )
            self.obj = obj
        elif isinstance(obj, np.ndarray):
            self.obj = obj.item()
        else:
            raise TypeError("Unsupported objective type.")

        self.sign = sign

    def min(self, obj):
        """
        Define the objective function for minimization in the DRO model.

        Parameters
        ----------
        obj : rsome.dro.DROExpr, rsome.dro.Piecewise, or numeric scalar
            The objective expression to be minimized.
        
        Notes
        -----
        The objective must be a scalar (a variable, an expression or array
        with size one, or a real number). The objective function must be
        affine, biaffine, or convex.
        """

        if isinstance(obj, Piecewise):
            self.minsup(obj, forall=None)
        else:
            self.def_obj(obj, 1)

    def max(self, obj):
        """
        Define the objective function for maximization in the DRO model.

        Parameters
        ----------
        obj : rsome.dro.DROExpr, rsome.dro.Piecewise, or numeric scalar
            The objective expression to be maximized.
        
        Notes
        -----
        The objective must be a scalar (a variable, an expression or array
        with size one, or a real number). The objective function must be
        affine, biaffine, or concave.
        """

        if isinstance(obj, Piecewise):
            self.maxinf(obj, forall=None)
        else:
            self.def_obj(obj, -1)

    def minsup(self, obj, forall):
        """
        Minimize a worst-case expectation of an objective function over an
        ambiguity set.
        
        Parameters
        ----------
        obj : rsome.dro.DROExpr, rsome.dro.Piecewise, or numeric scalar
            The objective expression to be minimized.
        forall : rsome.dro.Ambiguity or Iterable of constraints, optional
            The ambiguity set or uncertainty set in terms of constraints of
            random variables.
        
        Notes
        -----
        The objective is reformulated using an auxiliary decision variable.
        """

        if self.objvar is None:
            self.objvar = self.dvar()
        self.min(self.objvar)
        self.st(self.objvar >= obj, forall=forall)
        self.obj_ambiguity = forall

    def maxinf(self, obj, forall):
        """
        Maximize a worst-case expectation of an objective function over an
        ambiguity set.
        
        Parameters
        ----------
        obj : rsome.dro.DROExpr, rsome.dro.Piecewise, or numeric scalar
            The objective expression to be maximized.
        forall : rsome.dro.Ambiguity or Iterable of constraints, optional
            The ambiguity set or uncertainty set in terms of constraints of
            random variables.
        
        Notes
        -----
        The objective is reformulated using an auxiliary decision variable.
        """

        if self.objvar is None:
            self.objvar = self.dvar()
        self.max(self.objvar)
        self.st(self.objvar <= obj, forall=forall)
        self.obj_ambiguity = forall

    def st(self, *args, forall=None, s=None):
        """
        Add constraints to the DRO model.
        
        Parameters
        ----------
        *args : constraints or scenario indices
            The constraints or scenario indices to be applied.
        forall : rsome.dro.Ambiguity or Iterable of constraints, optional
            The ambiguity set or uncertainty set (defined by constraints of
            random variables) for the added biaffine constraints. If None, the
            uncertainty set is unbounded.
        
        Notes
        -----
        For the added biaffine constraints, the ambiguity or uncertainty set
        defined by the `forall` parameter overwrites the ambiguity or
        uncertainty set defined by the `def_obj()`, `minsup()`, and `maxinf()`
        functions.
        """

        if self.primal is not None:
            raise RuntimeError(
                "Cannot add more constraints to a solved or formulated "
                "model."
            )

        if isinstance(s, int):
            s = s,
        elif isinstance(s, Iterable):
            s = tuple(s)
        elif s is not None:
            raise TypeError('Unknown type for scenario indexes.')

        if forall is None:
            forall = self.obj_ambiguity
        if forall is None:
            ambset = None
        elif isinstance(forall, Ambiguity):
            ambset = forall
        elif isinstance(forall, (Iterable, Constr)):
            if isinstance(forall, Constr):
                forall = (forall,)
            ambset = self.ambiguity()

            supp_constrs = []
            expt_constrs = []
            prob_constrs = []
            for item in forall:
                if item.model is self.romodel.uncertain:
                    supp_constrs.append(item)
                elif item.model is self.expectation:
                    expt_constrs.append(item)
                elif item.model is self.probability:
                    prob_constrs.append(item)
                else:
                    raise TypeError("Unsupported ambiguity set constraints")
            if len(supp_constrs) > 0:
                ambset.suppset(*supp_constrs)
            if len(expt_constrs) > 0:
                ambset.exptset(*expt_constrs)
            if len(prob_constrs) > 0:
                ambset.probset(*prob_constrs)
        else:
            raise TypeError('Unknown constraint for the ambiguity set.')

        all_args = []
        for arg in args:
            if isinstance(arg, Iterable):
                all_args.extend(arg)
            elif isinstance(arg, PWConstr):
                if arg.expr.is_expected:
                    all_args.append(arg)
                else:
                    all_args.extend([expr <= 0 for expr in arg.expr.pieces])
            else:
                all_args.append(arg)

        for arg in all_args:
            if not isinstance(arg, (DROConstr, PWConstr)):
                raise TypeError("Unknown constraint for the DRO model.")
            if arg.expr.model is not self.romodel.decision:
                raise ValueError(
                    "At least of one of the constraints is defined for a "
                    "different model."
                )
            if arg.is_expected and s is not None:
                raise RuntimeError(
                    "Cannot specify scenarios for constraints of worst-case "
                    "expectations.")
            if (arg.is_expected or arg.expr.is_biaffine) and ambset is None:
                raise RuntimeError("The ambiguity set is undefined.")
            arg.s = s
            arg.ambset = ambset
        
        self.all_constrs.extend(all_args)
    
    def do_math(self, primal=True):
        """
        Return a convex conic optimization program that represents the
        deterministic equivalence of the DRO model.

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

        if self.primal is None:
            obj = (
                self.obj.to_ro_exprs()[0]
                if isinstance(self.obj, DROExpr)
                else self.obj
            )
            obj_fun = self.romodel.min if self.sign == 1 else self.romodel.max
            obj_fun(obj)
            for constrs in self.all_constrs:
                self.romodel.st(*to_roconstrs(constrs))
            self.primal = self.romodel.do_math(primal=True)
        
        if primal:
            return self.primal
        else:
            self.dual = self.romodel.do_math(primal=False)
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

        self.do_math()
        self.romodel.solve(solver, display, log, params)
        self.solution = self.romodel.solution

    def get(self):
        """
        Return the objective value of the solved model.
        
        Returns
        -------
        float
            The optimal objective value.
        """

        return self.romodel.get()

class Scenarios:
    """
    A class representing scenarios of the DRO model
    """

    def __init__(self, ambset, items):
        """
        Create an object representing a collection of scenarios defined for the
        DRO model
        
        Parameters
        ----------
        ambset : rsome.dro.Ambiguity
            The ambiguity set containing the selected scenarios.
        items : slice, int, or array-like
            The indexing or slicing expression for specifying a subset of
            scenarios of the DRO model.
        """

        self.ambset = ambset
        self.items = items
    
    def __repr__(self):

        size = np.arange(self.ambset.ns)[self.items].size
        suffix = "" if size == 1 else "s"

        return f"{size} scenario{suffix}"
    
    def suppset(self, *args):
        """
        Define the support in terms of random variable constraints for all
        scenarios.
        
        Parameters
        ----------
        *args : constraints
            The constraints of random variables used to define the support for
            all scenarios.
        """

        top = self.ambset.top
        for arg in args:
            if not isinstance(arg, (Constr, LinMatConstr, Orthant, SchurConstr,
                                    SOCone, RSOCone, IPCone, ExpoCone)):
                raise TypeError(
                    f"Unsupported data type ({type(arg).__name__}) for at "
                    "least one of the support set constraints."
                )

            if arg.model is not top.romodel.uncertain:
                err = (
                    "At least one constraint is not defined on random "
                    "variables."
                )
                raise ValueError(err)

        idx = pd.Series(range(self.ambset.ns))[self.items]
        if not isinstance(idx, Iterable):
            idx = [idx]
        for i in idx:
            if self.ambset.support_constrs[i] is None:
                self.ambset.support_constrs[i] = list(args)
            else:
                err = f"Repeated definition on the support for scenario {i}."
                raise RuntimeError(err)

    def exptset(self, *args):
        """
        Define the support of the expectation of random variables for the
        selected scenarios.
        
        Parameters
        ----------
        *args : constraints
            The constraints of the expectation of random variables used to
            define the support of the means of random variables for the
            selected scenarios.
        """

        top = self.ambset.top
        for arg in args:
            if arg.model is not top.expectation:
                err = (
                    "At least one constraint is not defined on expected "
                    "variables."
                )
                raise ValueError(err)
        
        idx = pd.Series(range(self.ambset.ns))[self.items]
        event = tuple(idx) if isinstance(idx, Iterable) else (idx,)
        if event in self.ambset.mean_constrs:
            err = (
                "Repeated definition on the expectation for senario set "
                f"{event}."
            )
            raise RuntimeError(err)
        else:
            self.ambset.mean_constrs[event] = list(args)


class Ambiguity:
    """
    A class representing the ambiguity set of random variables, specified with
    the information on scenario-wise supports, event-wise expectations, and
    scenario probabilities.
    """

    def __init__(self, top):
        """
        Create an ambiguity set for a DRO model. The information on scenario-
        wise support, event-wise expectations, and scenario probabilities is
        unspecified.
        
        Parameters
        ----------
        top : rsome.dro.Model
            The DRO model associated with the ambiguity set.
        """

        self.top = top
        self.ns = top.ns

        self.p = top.p
        self.support_constrs = [None] * top.ns
        self.mean_constrs = {}
        self.proba_constrs = None

        self.pvars = None
        self.muvars = []
        
        self.update = True
    
    def __repr__(self):

        suffix = "" if self.ns == 1 else "s"

        return f"ambiguity set with {self.ns} scenario{suffix}"
    
    def __getitem__(self, items):

        return Scenarios(self, items)

    def suppset(self, *args):
        """
        Define support constraints for all scenarios.
        
        Parameters
        ----------
        *args : constraints or scenario indices
            The constraints or scenario indices to be applied.
        """

        self[:].suppset(*args)
    
    def exptset(self, *args):
        """
        Define the support of the expectation of random variables for all
        scenarios.
        
        Parameters
        ----------
        *args : constraints
            The constraints of the expectation of random variables used to
            define the support of the means of random variables for all
            scenarios.
        """

        self[:].exptset(*args)
    
    def probset(self, *args):
        """
        Define the feasible set of the distribution of scenarios in terms of
        constraints on the scenario probabilities.
        
        Parameters
        ----------
        *args : constraints
            The constraints of scenario probabilities.
        """

        if self.proba_constrs is not None:
            raise RuntimeError("Repeated definition on the probability set.")

        for arg in args:
            if arg.model is not self.top.probability:
                err = (
                    "At least one constraint is not defined on scenario "
                    "probabilities."
                )
                raise ValueError(err)

        self.proba_constrs = [self.p >= 0, self.p.sum() == 1] + list(args)
    
    def showevents(self):
        """
        Return a data frame showing support and expectation event definitions.
        
        Returns
        -------
        pandas.DataFrame
            A table of support definitions and expectation events.
        """

        event_table = pd.DataFrame({
            ('Support', ''): ['Undefined' if c is None else 'Defined'
                              for c in self.support_constrs]
        })
        for i, e in enumerate(self.mean_constrs):
            event_table[('Expectation', f'Event {i}')] = [
                s in e
                for s in range(self.ns)
            ]
        
        return event_table
    
    def prob_mean_support(self, add_mean=True):
        """
        Return constraints that construct an uncertainty set for scenario
        probabilities and event-wise expectations of random variables. 
        
        Parameters
        ----------
        add_mean : bool, optional
            Whether to include constraints on the scaled expectations.
        
        Returns
        -------
        list
            Constraints of scenario probabilities and expectations of random
            variables that define their uncertainty set.
        """

        top = self.top
        uncertain = top.romodel.uncertain

        if self.proba_constrs is None:
            pr = top.p
            proba_constrs = [pr >= 0, pr.sum() == 1]
        else:
            proba_constrs = self.proba_constrs
        prob_prog = top.probability.reset_prog([top.p], constrs=proba_constrs)
        mean_vars = top.expectation.variables.copy()
        mean_progs = [top.expectation.reset_prog(mean_vars, constrs=constrs)
                      for constrs in self.mean_constrs.values()]
        
        self.pvars = uncertain.exist(prob_prog.linear.shape[1])
        self.muvars = [uncertain.exist(prog.linear.shape[1])
                       for prog in mean_progs]

        constrs = prog_to_constrs(prob_prog, self.pvars)
        if add_mean:
            for prog, event, muvar in zip(mean_progs,
                                          self.mean_constrs,
                                          self.muvars):
                p_event = self.pvars[list(event)].sum()
                constrs.extend(prog_to_constrs(prog, muvar, p_event))

        return constrs
    
    def supports_defined(self):
        """
        Return scenario support constraints after checking completeness.
        
        Returns
        -------
        list
            The support constraints for each scenario. It is returned if the
            supports of all scenarios are defined, otherwise raise a
            RuntimeError. 
        """

        constrs = self.support_constrs
        undefined = [str(i) for i, each in enumerate(constrs) if each is None]
        if len(undefined) > 0:
            idx_str = ' and '.join([', '.join(undefined[:-1]), undefined[-1]])
            raise RuntimeError(
                "Incorrect ambiguity set due to undefined support(s) for "
                f"scenario(s) indexed by {idx_str}."
            )
        
        return constrs


class RandVar(Expr):
    """
    A class representing an array of random variables and their expectations.
    """

    def __init__(self, var, meanvar):
        """
        Create an array of random variables.
        
        Parameters
        ----------
        var : rsome.demod.Expr
            The variable expression to be converted into a random variable
            array.
        meanvar : rsome.demod.Expr
            The corresponding expectation of the array of random variables.
        """

        if var.method != 'var':
            raise ValueError('Expectation must be based on random variables.')
        
        super().__init__(var.model, var.shape,
                         var.method, var.inputs, var.cvx, var.params)
        
        self.formvar = var
        self.meanvar = meanvar

        #self.items = items

    def __add__(self, other):

        if isinstance(other, DROExpr):
            return other.__add__(self)
        else:
            return super().__add__(other)

    def __mul__(self, other):

        if isinstance(other, DROExpr):
            return other.__mul__(self)
        else:
            return super().__mul__(other)
    
    def __matmul__(self, other):

        if isinstance(other, DROExpr):
            return other.__rmatmul__(self)
        else:
            return super().__matmul__(other)
    
    def __le__(self, other):

        if isinstance(other, DROExpr):
            return other.__le__(self)
        else:
            return self.formvar.__le__(other)
    
    def __ge__(self, other):

        if isinstance(other, DROExpr):
            return other.__ge__(self)
        else:
            return self.formvar.__ge__(other)
    
    def E(self):
        """
        Return the expectation of an array of random variables.
        
        Returns
        -------
        rsome.demod.Expr
            The expectation of the random variable.
        """

        return self.meanvar
    
    def format(self, to_affine=False):
        """
        Return the formatted representation of the random variable.
        
        Parameters
        ----------
        to_affine : bool, optional
            Whether to convet the random variables into equivalent affine
            expression.
        
        Returns
        -------
        rsome.gcp.Affine or rsome.gcp.Vars
            The formatted random variable.
        """

        self.fmt = self.formvar.format(to_affine)

        return self.fmt
    

class DROExpr(ROExpr):
    """
    A class representing an affine/convex/concave expression of decision
    variables, or a biaffine expression of decision and random variables in a
    DRO model.
    """

    def __init__(self, roexpr, events, multi_events=False, is_expected=False):
        """
        Create an affine/convex/concave expression of decision variables, or a
        biaffine expression of decision and random variables in a robust
        optimization model.

        Parameters
        ----------
        roexpr : rsome.ro.ROExpr
            The RO expression to be converted into a DRO expression.
        events : set or None
            The scenario-event partition associated with the expression.
        multi_events : bool, optional
            Whether the expression adapts to more than one event.
        is_expected : bool, optional
            Whether the expression represents a worst-case expectation.
        """

        if isinstance(roexpr, ROExpr):
            top = roexpr.top
            is_biaffine = roexpr.is_biaffine
        else:
            raise TypeError("Unknown type of expression.")
        super().__init__(top, roexpr.model, roexpr.shape, roexpr.method,
                         roexpr.inputs, roexpr.cvx, roexpr.params, is_biaffine)
        
        self.events = events
        self.multi_events = multi_events
        self.is_expected = is_expected
        self.ro_exprs = None

    def __repr__(self):

        expect_str = "expectation of " if self.is_expected else ""
        repr = super().__repr__()
        if self.method == 'ewra':
            repr = repr.replace('expression', 'event-wise adaptation')

        return f'{expect_str}{repr}'
    
    def is_adapt(self):
        """
        Check whether the DRO expression affinely depends on random variables
        or adapts to more than one event.
        
        Returns
        -------
        bool
            True if the DRO expression is adaptive with respect to random
            variables or events, otherwise False.
        """

        return self.multi_events or self.is_biaffine
    
    def to_ro_exprs(self):
        """
        Return the robust optimization expression for each scenario.
        
        Returns
        -------
        list of rsome.ro.ROExpr
            The robust expression corresponding to each scenario.
        """

        if self.ro_exprs is not None:
            return self.ro_exprs
        
        top = self.model.top.top
        inputs, method, params = self.inputs, self.method, self.params
        if method == 'E':
            ro_exprs = self.inputs[0].to_ro_exprs()
        elif method == 'ewra':
            events = {} if self.events is None else self.events
            shape = (len(self.events),) + self.shape
            vtype = inputs[0].params['vtype']
            dvar = top.romodel.dvar(shape, vtype=vtype)
            for rv, _, (ditem, ritem) in params['adapt']:
                if ditem is None:
                    dec_adapt = dvar
                elif isinstance(ditem, tuple):
                    dec_adapt = dvar[(slice(None, None, None),) + ditem]
                else:
                    dec_adapt = dvar[(slice(None, None, None), ditem)]
                rand_expr = rv if ritem is None else rv
                dec_adapt.adapt(rand_expr)

            scens = scen_dict(self.events)    
            ro_exprs = [dvar[scens[s]] for s in range(top.ns)]
        elif method == 'T':
            ro_exprs = [expr.T for expr in inputs[0].to_ro_exprs()]
        elif method in ('__getitem__', 'reshape', 'sum',
                        'tril', 'triu', 'diag'):
            ro_exprs = [getattr(expr, method)(**params)
                        for expr in inputs[0].to_ro_exprs()]
        elif method == '__add__':
            if isinstance(inputs[1], DROExpr):
                zip_exprs = zip(inputs[0].to_ro_exprs(),
                                inputs[1].to_ro_exprs())
                ro_exprs = [left + right for left, right in zip_exprs]
            else:
                ro_exprs = [left + inputs[1]
                            for left in inputs[0].to_ro_exprs()]
        elif method in ('__mul__', '__matmul__', '__rmatmul__',
                        'ro__add__', 'ro__mul__',
                        'ro__matmul__', 'ro__rmatmul__'):
            ro_exprs = [getattr(left, method.replace('ro', ''))(inputs[1])
                        for left in inputs[0].to_ro_exprs()]
        elif method in convex_methods:
            input_exprs = [each.to_ro_exprs()
                           if isinstance(each, DROExpr) else [each]*top.ns
                           for each in inputs]
            ro_exprs = [getattr(args[0], method)(*args[1:], **params)
                        for args in zip(*input_exprs)]
        elif method == 'sumof':
            input_exprs = [each.to_ro_exprs()
                           if isinstance(each, DROExpr) else [each]*top.ns
                           for each in inputs]
            ro_exprs = [top.romodel.ro_sumof([expr[s] for expr in input_exprs])
                        for s in range(top.ns)]
        else:
            raise ValueError(f"Unknown method: {method}")

        self.ro_exprs = ro_exprs

        return self.ro_exprs

    def adapt(self, *args):
        """
        Specify the event-wise affine adaptation for decision variables.
        
        Parameters
        ----------
        *args : random variables or scenario indices
            If the argument is a random variable, this mehtod specifies the
            affine dependence of the decision on this random variable. If the
            argument is an event in terms of one or more scenarios, it means
            that the decision adapts to this event.
        
        Notes
        -----
        The affine dependence of a decision on a random variable cannot be
        specified more than once. For the event-wise adaptation, all events
        must be mutually exclusive.        
        """

        for arg in args:
            if isinstance(arg, Expr):
                super().adapt(arg)
            else:
                if self.method != 'ewra':
                    err = (
                        "Event-wise adaptation must be applied to decision "
                        "variables."
                    )
                    raise ValueError(err)
                arg = {arg} if isinstance(arg, int) else set(arg)
                for idx in arg:
                    if idx not in range(self.model.top.top.ns):
                        err = "Incorrect scenario adaptation."
                        raise ValueError(err)
                    if idx not in self.events[0]:
                        err = "The events are not mutually exclusive."
                        raise ValueError(err)
                self.events[0] -= arg
                self.events.append(arg)
                self.multi_events = True
                
                if self.events[0] == set():
                    self.events.pop(0)
        
    def E(self):
        """
        Return the worst-case expectation of a DRO expression.
        
        Returns
        -------
        rsome.dro.DROExpr
            The worst-case expectation expression.
        """

        if self.is_expected:
            raise RuntimeError('Incorrect use of the expected expression.')
        
        roexpr = ROExpr(self.top, self.model, self.shape,
                        method='E', inputs=[self], cvx=self.cvx, params={},
                        is_biaffine=self.is_biaffine)

        return DROExpr(roexpr, events=None, multi_events=self.multi_events,
                       is_expected=True)
    
    def get(self, rvar=None):
        """
        Return the optimal solution of the decision variables or coefficients
        of the event-wise affine recourse decision variables in the DRO model.
        
        Parameters
        ----------
        rvar : rsome.dro.RandVar, optional
            The random variable to get the optimal coefficients of the affine
            recourse decision variables. Default is None.
        
        Returns
        -------
        numpy.ndarray or dict
            If the decision variable is non-adaptive to all scenarios, return
            the optimal solution of the decision variable or coefficients of
            the affinely adaptive decision. If the decision variable is event-
            wise adaptive, return a dictionary with the optimal deicsion or
            affine coefficients for all events.
        
        Notes
        -----
        The model must be solved before the optimal solution can be retrieved.
        """

        if not isinstance(rvar, RandVar) and rvar is not None:
            raise TypeError(
                "The input argument of the get method must be None or a "
                "random variable."
            )

        arg = () if (rvar is None or not self.is_biaffine) else (rvar.formvar,)
        values = [expr.get(*arg) for expr in self.to_ro_exprs()]

        results = {tuple(event): values[list(event)[0]]
                   for event in self.events}

        return list(results.values())[0] if len(results) == 1 else results

    def __le__(self, other):

        return DROConstr(self - other, sense=0)
    
    def __ge__(self, other):

        return DROConstr(-self + other, sense=0)
    
    def __eq__(self, other):

        expr = self - other
        if expr.is_expected:
            err = (
                "Worst-case expectation cannot be used in defining equality "
                "constraints."
            )
            raise ValueError(err)
        return DROConstr(expr, sense=1)

    def __getitem__(self, item):

        return DROExpr(super().__getitem__(item), events=self.events,
                       multi_events=self.multi_events,
                       is_expected=self.is_expected)
    
    @property
    def T(self):

        """
        Return the transpose of the expression.

        Returns
        -------
        transpose : ROExpr
            The transpose of the expression.
        """

        return DROExpr(super().T, events=self.events,
                       multi_events=self.multi_events,
                       is_expected=self.is_expected)

    def __add__(self, other):

        expr = super().__add__(other)
        if expr.is_biaffine and expr.cvx != 0:
            raise TypeError(
                "Unsupported operation between biaffine and convex "
                "expressions."
            )
        is_expected = self.is_expected
        
        if isinstance(other, DROExpr):
            if self.is_adapt() and other.is_adapt():
                if self.is_expected != other.is_expected:
                    err = "Unsupported operation on expected expressions."
                    raise ValueError(err)
            is_expected = is_expected or other.is_expected
            events = (
                None
                if is_expected
                else comb_events(self.events, other.events)
            )
        elif isinstance(other, Expr):
            events = [{s} for s in range(self.model.top.top.ns)]
        else:
            events = self.events

        return DROExpr(expr, events=events,
                       multi_events=self.multi_events,
                       is_expected=is_expected)
    
    def __radd__(self, other):

        return self.__add__(other)
    
    def __mul__(self, other):

        if self.match_pair(other):
            if self.is_expected:
                err = "Unsupported operation on expected expressions."
                raise ValueError()
        expr = super().__mul__(other)
        
        return DROExpr(expr, events=self.events,
                       multi_events=self.multi_events,
                       is_expected=self.is_expected)
    
    def __rmul__(self, other):

        return self.__mul__(other)

    def __matmul__(self, other):

        if self.match_pair(other):
            if self.is_expected:
                err = "Unsupported operation on expected expressions."
                raise ValueError(err)
        
        return DROExpr(super().__matmul__(other), events=self.events,
                       multi_events=self.multi_events,
                       is_expected=self.is_expected)

    def __rmatmul__(self, other):

        if self.match_pair(other):
            if self.is_expected:
                err = "Unsupported operation on expected expressions."
                raise ValueError(err)
        
        return DROExpr(super().__rmatmul__(other), events=self.events,
                       multi_events=self.multi_events,
                       is_expected=self.is_expected)
    
    def reshape(self, shape):
        """
        Reshape the expression.

        Parameters
        ----------
        shape : tuple
            The new shape of the expression.
        
        Returns
        -------
        reshaped : DROExpr
            The reshaped expression.
        """

        return DROExpr(super().reshape(shape), events=self.events,
                       multi_events=self.multi_events,
                       is_expected=self.is_expected)
    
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
        rsome.dro.DROExpr
            The diagonal elements of the matrix expression, either as a 1-D 
            array or as a square matrix with zeros non-diagonal elements, 
            depending on the value of the fill parameter
        """

        return DROExpr(super().diag(fill), events=self.events,
                       multi_events=self.multi_events,
                       is_expected=self.is_expected)
    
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
        rsome.dro.DROExpr
            The lower triangular part of the matrix expression, with the
            specified diagonal offset.
        """

        return DROExpr(super().tril(k), events=self.events,
                       multi_events=self.multi_events,
                       is_expected=self.is_expected)
    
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
        rsome.dro.DROExpr
            The upper triangular part of the matrix expression, with the
            specified diagonal offset.
        """

        return DROExpr(super().triu(k), events=self.events,
                       multi_events=self.multi_events,
                       is_expected=self.is_expected)
    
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
        rsome.dro.DROExpr
            An expression representing the sum of the input expression along
            the specified axis.
        """

        return DROExpr(super().sum(axis), events=self.events,
                       multi_events=self.multi_events,
                       is_expected=self.is_expected)
    
    def convex_to_dro(self, method, params={}, **kwargs):
        """
        Apply a convex or concave transformation to a DRO expression.
        
        Parameters
        ----------
        method : str
            The transformation method to apply.
        params : dict, optional
            Parameters used in the convex or concave transformation.
        **kwargs : dict
            The kwargs argument.
        
        Returns
        -------
        rsome.dro.DROExpr
            The DRO expression of the convex or concave transofmration.
        """

        if self.is_expected:
            raise ValueError(
                "Expected expressions can not be applied in convex or "
                "concave transformations."
            )
        
        convex = getattr(super(), method)(**kwargs, **params)
        roexpr = ROExpr(self.model.top, self.model, shape=convex.shape,
                        method=convex.method, inputs=convex.inputs,
                        cvx=convex.cvx, params=convex.params,
                        is_biaffine=False)
        
        return DROExpr(roexpr, events=self.events,
                       multi_events=self.multi_events)
    
    def abs(self):

        """
        Return the absolute value of the DRO expression.
        
        Returns
        -------
        rsome.dro.DROExpr or expression
            The resulting expression or value.
        """

        return self.convex_to_dro(method='abs')

    def norm(self, degree=2, method='soc'):

        """
        Return the norm of the DRO expression.
        
        Parameters
        ----------
        degree : int, float, or tuple, optional
            The degree of the norm.
        method : str
            The transformation method to apply.
        
        Returns
        -------
        rsome.dro.DROExpr or expression
            The resulting expression or value.
        """

        return self.convex_to_dro(
            method='norm', 
            params=dict(degree=degree, method=method)
        )
    
    def square(self):
        """
        Return the element-wise square of the expression. The input must be 
        affine.

        Returns
        -------
        rsome.dro.DROExpr
            A convex expression representing the element-wise square of the 
            input affine expression.
        """

        return self.convex_to_dro(method='square')
    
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
        rsome.dro.DROExpr
            A convex expression representing the sum of squares of the input
            affine expression along the specified axis.
        """

        return self.convex_to_dro(method='sumsqr', params=dict(axis=axis))
    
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
        rsome.dro.DROExpr
            A convex expression representing the quadratic-over-linear
            expression of the input affine expression.
        """

        return self.convex_to_dro(method='quolin', scale=scale)

    def quad(self, Q):
        """
        Return a quadratic expression of the form:
        
            x.T * Q * x

        where x is the input affine expression, and Q is a constant symmetric 
        positive semidefinitematrix.

        Parameters
        ----------
        Q : np.ndarray
            A constant symmetric positive semidefinite matrix used in the
            quadratic expression.
        
        Returns
        -------
        rsome.dro.DROExpr
            A convex (or concave)expression representing the quadratic 
            function of the input affine expression.
        """

        return self.convex_to_dro(method='quad', Q=Q)  
    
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
        rsome.dro.DROExpr
            A convex expression representing the weighted geometric mean of
            the input affine expression along the specified axis.
        """

        return self.convex_to_dro(
            method='gmean',
            params=dict(axis=axis), beta=beta
        )
    
    def power(self, p, q=1):
        """
        Return the element-wise power of the input affine expression.

        Parameters
        ----------
        p : array-like
            The exponent for the power function.
        q : array-like, optional
            The denominator for the power function. The default value is 1.

        Returns
        -------
        rsome.demod.Convex
            The element-wise power of the input affine expression, represented
            as a Convex expression.
        """

        return self.convex_to_dro(method='power', p=p, q=q)
    
    def plog(self, scale):
        """
        Return an element-wise perspective logarithm function of the form:
        
            scale * log(inner / scale)

        where inner is the input affine expression, and scale is a scalar
        expression or a constant.

        Parameters
        ----------
        scale : rsome.demod.Expr, Real, np.ndarray
            A scalar expression or a constant on the denominator of the
            perspective logarithm function.
        
        Returns
        -------
        rsome.dro.DROExpr
            A concave expression representing the perspective logarithm
            function of the input affine expression.
        """

        return self.convex_to_dro(method='plog', scale=scale)
    
    def pexp(self, scale):
        """
        Return an element-wise perspective exponential function of the form:
        
            scale * exp(inner / scale)

        where inner is the input affine expression, and scale is a scalar
        expression or a constant.

        Parameters
        ----------
        scale : rsome.demod.Expr, Real, np.ndarray
            A scalar expression or a constant on the denominator of the
            perspective exponential function.

        Returns
        -------
        rsome.dro.DROExpr
            A convex expression representing the perspective exponential
            function of the input affine expression.
        """

        return self.convex_to_dro(method='pexp', scale=scale)
    
    def entropy(self):
        """
        Return the element-wise entropy function of the input affine
        expression in the form of:
        
            - inner * log(inner)

        where inner is the input affine expression.

        Returns
        -------
        rsome.dro.DROExpr
            A concave expression representing the element-wise entropy function
            of the input affine expression.
        """

        return self.convex_to_dro(method='entropy')
    
    def softplus(self):
        """
        Return the element-wise softplus function of the input affine
        expression in the form of:
        
            log(1 + exp(inner))

        where inner is the input affine expression.

        Returns
        -------
        rsome.dro.DROExpr
            A convex expression representing the element-wise softplus
            function of the input affine expression.
        """

        return self.convex_to_dro(method='softplus')
    
    def rootdet(self):
        """
        Return the n-th root of the determinant of a square matrix expression,
        where n is the dimension of the square matrix.

        Returns
        -------
        rsome.dro.DROExpr
            A concave expression representing the n-th root of the determinant
            of the square matrix expression.
        """

        return self.convex_to_dro(method='rootdet')


class Piecewise(DROExpr):
    """
    The class representing a piecewise affine expression for the RO or DRO
    model.
    """

    def __init__(self, model, pieces, sign=1,
                 is_biaffine=None, is_expected=None):
        """
        Create a piecewise affine DRO expression.
        
        Parameters
        ----------
        model : rsome.demod.Model
            The model associated with the expression.
        pieces : list of expressions
            The affine pieces of the piecewise expression.
        sign : int
            The optimization sense: 1 for minimization and -1 for maximization.
        is_biaffine : bool, optional
            Whether the expression is biaffine in decisions and uncertainty.
        is_expected : bool, optional
            Whether the expression represents a worst-case expectation.
        """

        roexpr = Model().dvar()
        super().__init__(roexpr, events=None, is_expected=is_expected)

        self.top = model.top
        self.model = model
        self.pieces = pieces
        self.sign = sign
        self.is_biaffine = is_biaffine
    
    def __repr__(self):

        ptype = 'maximum' if self.sign == 1 else 'minimum'
        atype = 'biaffine' if self.is_biaffine else 'affine'
        np = len(self.pieces)

        suffix = '' if np == 1 else 's'
        return f"the {ptype} of {np} piecewise {atype} expression{suffix}"

    def __add__(self, other):

        if isinstance(other, Piecewise):
            raise TypeError(
                "Addition is not supported between two piecewise affine "
                f"functions."
            )
        if isinstance(other, Expr):
            if other.cvx != 0:
                raise ValueError(
                    "Addition is not supported between piecewise affine "
                    "and convex/concav functions."
                )
        if isinstance(other, DROExpr):
            if other.is_expected:
                raise ValueError(
                    "Addition is not supported between a piecewise affine "
                    "function and a worst-case expected expression."
                )
        
        pieces = [piece + other for piece in self.pieces]

        is_biaffine = self.is_biaffine
        is_expected = self.is_expected
        model = self.model
        for piece in pieces:
            if not is_biaffine or is_biaffine is None:
                if isinstance(piece, ROExpr):
                    if piece.is_biaffine:
                        is_biaffine = True
                        model = piece.model
            if is_expected is None:
                if isinstance(piece, DROExpr):
                    is_expected = False
                    
        return Piecewise(
            model, pieces, self.sign,
            is_biaffine=is_biaffine, is_expected=is_expected
        )
    
    def __radd__(self, other):

        return self.__add__(other)
    
    def __mul__(self, other):

        if not isinstance(other, Real):
            try:
                other = other.item()
            except ValueError:
                raise ValueError(
                    "Multiplier of a piecewise affine expression must be a "
                    "numeric scalar."
                )
            except AttributeError:
                raise TypeError(
                    "Multiplier of a piecewise affine expression must be a "
                    "numeric scalar."
                )
        
        if other == 0:
            return 0
        else:
            sign = np.sign(other) * self.sign
        
        pieces = [piece * abs(other) for piece in self.pieces]

        return Piecewise(self.model, pieces, sign,
                         self.is_biaffine, self.is_expected)
    
    def __rmul__(self, other):

        return self.__mul__(other)
    
    def __le__(self, other):

        exprs = self - other
        if exprs.sign < 0:
            raise ValueError("Nonconvex constraint.")

        return PWConstr(exprs)
    
    def __ge__(self, other):

        return (-self).__le__(-other)
    
    def __eq__(self, _):

        raise TypeError(
            "Piecewise affine functions cannot be used in equality "
            "constraints."
        )
    
    def E(self):
        """
        Return the worst-case expectation of the piecewise expression.
        
        Returns
        -------
        rsome.dro.Piecewise
            The worst-case expectation expression.
        """

        if self.is_expected or self.is_expected is None:
            raise RuntimeError('Incorrect use of the expected expression.')

        return Piecewise(
            self.model, self.pieces, self.sign, self.is_biaffine,
            is_expected=True
        )


class DROConstr:
    """
    The class representing a constraint defined on a DRO expression.
    """

    def __init__(self, expr, sense, s=None, ambset=None):
        """
        Create a distributionally robust constraint.
        
        Parameters
        ----------
        expr : rsome.dro.DROExpr or rsome.dro.Piecewise
            The expression on the left hand side of the constraint.
        sense : int
            The constraint sense: 0 for inequality and 1 for equality.
        s : int or Iterable of int, optional
            The scenario indices to which the constraints apply.
        ambset : rsome.dro.Ambiguity
            The ambiguity set containing the selected scenarios.
        """

        if expr.cvx < 0:
            raise ValueError("Nonconvex constraints.")
        
        self.expr = expr
        self.sense = sense
        self.is_expected = expr.is_expected
        self.s = s
        self.ambset = ambset

    def __repr__(self):

        if self.expr.cvx != 0:
            ctype = 'convex'
        else:
            eq = 'equality' if self.sense == 1 else 'inequality'
            if self.expr.is_biaffine:
                ctype = f'robust {eq}'
            else:
                ctype = f'linear {eq}'

        dim = self.expr.size
        suffix = 's' if self.expr.size > 1 else ''
        return f'{dim} {ctype} constraint{suffix}'


def to_roconstrs(constr):
    """
    Convert a DRO constraint into RO constraints.
    
    Parameters
    ----------
    constr : rsome.dro.DROConstr or rsome.demod.PWConstr
        The DRO constraint to reformulate.
    
    Returns
    -------
    list of rsome.ro.ROConstr
        The equivalent robust optimization constraints.
    """

    if isinstance(constr, PWConstr):
        expr = constr.expr.pieces
        top = constr.expr.model.top.top
        is_biaffine = constr.expr.is_biaffine
    else:
        expr = constr.expr
        top = expr.model.top.top
        is_biaffine = expr.is_biaffine
    romodel = top.romodel
    ambset = constr.ambset

    if ambset is not None and is_biaffine:
        supp_constrs = ambset.supports_defined()
    else:
        supp_constrs = [None] * top.ns

    ro_constrs = []
    if constr.is_expected:
        if isinstance(expr, list):
            ro_exprs = [piece.to_ro_exprs() for piece in expr]
            size = 1
        else:
            ro_exprs = [item.reshape(-1) for item in expr.to_ro_exprs()]
            size = expr.size
        
        pm_forall = ambset.prob_mean_support(add_mean=is_biaffine)
        rdim = top.rdim
        events = list(ambset.mean_constrs.keys()) if is_biaffine else []

        for n in range(size):
            alpha = romodel.dvar(top.ns)
            pm_terms = [alpha @ ambset.pvars[:top.ns]]

            betas = []
            pm_rvars = [ambset.pvars]
            for i, _ in enumerate(events):
                beta = romodel.dvar(rdim)
                betas.append(beta)
                pm_terms.append(ambset.muvars[i][:rdim] @ beta)
                pm_rvars.append(ambset.muvars[i])

            pm_constrs = romodel.ro_sumof(pm_terms, is_biaffine=True) <= 0
            pm_rdim = sum(var.size for var in pm_rvars)
            pm_constrs = romodel.add_roconstr(
                pm_constrs, pm_forall,
                pm_rdim, pm_rvars
            )
            ro_constrs.append(pm_constrs)

            if is_biaffine:
                zvec = fconcat([var for var in romodel.random])

            for s in range(top.ns):
                left = alpha[s]
                if is_biaffine:
                    beta_items = [betas[i]
                                  for i, event in enumerate(events)
                                  if s in event]
                    if len(beta_items) > 0:
                        left += romodel.ro_sumof(beta_items) @ zvec

                if isinstance(expr, list):
                    rights = [items[s] for items in ro_exprs]
                else:
                    rights = [ro_exprs[s][n]]

                for right in rights:
                    sw_constrs = romodel.add_roconstr(
                        left >= right, supp_constrs[s],
                        top.rdim, romodel.random
                    )
                    ro_constrs.append(sw_constrs)
    else:
        scens = tuple(range(top.ns)) if constr.s is None else constr.s
        adapt_events = comb_events(expr.events, [set(scens)])
        ro_exprs = expr.to_ro_exprs()
        cfun = (lambda x: x == 0) if constr.sense == 1 else (lambda x: x <= 0)
        for event in adapt_events:
            s = list(event)[0]
            ro_constr = romodel.add_roconstr(
                cfun(ro_exprs[s]), supp_constrs[s],
                top.rdim, romodel.random,
                reduce=True
            )
            ro_constrs.append(ro_constr)

    return ro_constrs
