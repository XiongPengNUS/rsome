from .clb_solver import solve as clb_solve
from .eco_solver import solve as eco_solve
from .lpg_solver import solve as lpg_solve

def solve(form, display=True, log=False, params={}):

    qmat = form.qmat
    xmat = form.xmat
    lmi = form.lmi

    if len(qmat) == 0 and len(xmat) == 0 and len(lmi) == 0:
        return lpg_solve(form, display, log, params)
    elif len(lmi) == 0:
        return eco_solve(form, display, log, params)
    else:
        return clb_solve(form, display, log, params)
