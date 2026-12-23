class Solution:
    """
    The Solution class creats an object summarizing solution information.
    """

    def __init__(self, solver, objval, x, status, time, xs=None, y=None):

        self.solver = solver
        self.objval = objval
        self.x = x
        self.xs = xs
        self.y = y
        self.status = status
        self.time = time

    def __repr__(self):

        primal_available = "Available" if self.x is not None else "Unavailable"
        dual_available = "Available" if self.y is not None else "Unavailable"
        
        string = (
            f"Solver:          {self.solver.info}\n"
            f"Solution status: {self.status}\n"
            f"Solution time:   {self.time:.4f}s\n"
            "-------------------------------------\n"
            f"Objective value: {self.objval}\n"
            f"Primal solution: {primal_available}\n"
            f"Dual solution:   {dual_available}"
        )

        return string
