import numpy as np
import pytest
from rsome.demod import Expr


def _check_no_solution(model, solver=None, solver_error=False, open_source=True):

    if open_source:
        if solver_error:
            with pytest.raises(RuntimeError):
                model.solve(solver)
        else:
            with pytest.warns(UserWarning):
                model.solve(solver)
    else:
        if solver_error:
            with pytest.raises(RuntimeError):
                model.solve(solver)
        else:
            try:
                with pytest.warns(UserWarning):
                    model.solve(solver)
            except:
                with pytest.raises(ImportError):
                    model.solve(solver)

def _check_optimal_solution(model, target, solver=None, 
                            solver_error=False, mip=False, dual=True, open_source=True):
    
    def optimal_objval(objval, target, gap=1e-4):

        if isinstance(target, Expr):
            target = target.get()

        assert abs(objval - target) < gap * np.maximum(abs(target), 1)
    
    def check_dual(model, solver, gap=1e-4):

        primal_obj = model.do_math().solve(solver).objval
        dual_obj = model.do_math(False).solve(solver).objval

        assert abs(primal_obj + dual_obj) < gap * np.maximum(abs(primal_obj), 1)
    
    def check_solution_repr(model):

        form = model.do_math()
        dual_available = dual and (not mip) and len(form.qmat) + len(form.xmat) + len(form.lmi) == 0

        sol_string = (
            f"Solver:          {model.solution.solver.info}\n"
            f"Solution status: {model.solution.status}\n"
            f"Solution time:   {model.solution.time:.4f}s\n"
            "-------------------------------------\n"
            f"Objective value: {model.solution.objval}\n"
            f"Primal solution: Available\n"
            f"Dual solution:   {'Available' if dual_available else 'Unavailable'}"
        )
        assert model.solution.__repr__() == sol_string

    if open_source:
        if solver_error:
            with pytest.raises(RuntimeError):
                model.solve(solver)
        else:
            model.solve(solver)
            optimal_objval(model.get(), target)
            if not mip:
                check_dual(model, solver)
            check_solution_repr(model)
    else:
        if solver_error:
            with pytest.raises(RuntimeError):
                model.solve(solver)
        else:
            try:
                model.solve(solver)
                optimal_objval(model.get(), target)
                if not mip:
                    check_dual(model, solver)
                check_solution_repr(model)
            except:
                with pytest.raises(ImportError):
                    model.solve(solver)


def _check_expr_values(expr, target, 
                       expr_type='affine', var=False, shape=None, gap=1e-4):

    if shape is None:
        shape = target.shape if isinstance(target, np.ndarray) else ()
    suffix = '' if expr.size == 1 else 's'
    expr_repr = 'variable' if var else f'{expr_type} expression'
    if expr.ndim == 0:
        article = 'an' if expr_type[0].lower() in 'aeiou' and not var else 'a'
        expr_string = f"{article} {expr_repr}"
    else:
        expr_string = f"{'x'.join([str(dim) for dim in shape])} {expr_repr}{suffix}"

    assert expr.shape == shape
    if expr.ndim > 0:
        assert expr[0].shape == shape[1:]
        assert expr[:3].shape == (np.minimum(3, shape[0]),) + shape[1:]

    assert expr.size == np.prod(shape)
    assert expr.ndim == len(shape)
    assert (abs(expr.get() - target) < gap * np.maximum(abs(target), 1)).all()
    assert expr.__repr__() == expr_string
