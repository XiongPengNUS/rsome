<img src="https://github.com/XiongPengNUS/rsome/blob/master/rsologo.png?raw=true" width=200>

# Robust Stochastic Optimization Made Easy

[![PyPI](https://img.shields.io/pypi/v/rsome?label=PyPI)](https://pypi.org/project/rsome/)
[![PyPI - downloads](https://img.shields.io/pypi/dm/rsome?label=PyPI%20downloads)](https://pypi.org/project/rsome/)
[![Commit activity](https://img.shields.io/github/commit-activity/m/xiongpengnus/rsome)](https://github.com/XiongPengNUS/rsome/graphs/commit-activity)
[![Last commit](https://img.shields.io/github/last-commit/xiongpengnus/rsome)](https://github.com/XiongPengNUS/rsome/graphs/commit-activity)
[![tests](https://github.com/XiongPengNUS/rsome/actions/workflows/test.yml/badge.svg)](https://github.com/XiongPengNUS/rsome/actions/workflows/test.yml)
[![Docs](https://github.com/XiongPengNUS/rsome/actions/workflows/pages.yml/badge.svg?label=Docs)](https://github.com/XiongPengNUS/rsome/actions/workflows/pages.yml)
[![Project Status: Active - The project has reached a stable, usable state and is being actively developed.](http://www.repostatus.org/badges/latest/active.svg)](http://www.repostatus.org/#active)
![GitHub closed issues](https://img.shields.io/github/issues-closed/XiongPengNUS/rsome)
![GitHub issues](https://img.shields.io/github/issues-raw/XiongPengNUS/rsome)

- Website: [RSOME for Python](https://xiongpengnus.github.io/rsome/)
- PyPI: [RSOME 2.0.0](https://pypi.org/project/rsome/)
- License: [GNU General Public License v3.0 only](https://github.com/XiongPengNUS/rsome/blob/master/LICENSE.md)

RSOME (Robust Stochastic Optimization Made Easy) is an open-source Python package for generic modeling of optimization problems (subject to uncertainty). Models in RSOME are constructed by variables, constraints, and expressions that are formatted as N-dimensional arrays. These arrays are consistent with the NumPy library in terms of syntax and operations, including broadcasting, indexing, slicing, element-wise operations, and matrix calculation rules, among others. In short, RSOME provides a convenient platform to facilitate developments of robust optimization models and their applications.

## Content

- [Installation via PyPI](#section1)
- [Dependencies](#section2)
- [Solver interfaces](#section3)
- [Citation](#section4)

## Installation via PyPI <a id="section1"></a>

The RSOME package can be installed with the `pip` command:

```console
pip install rsome
```

regardless of the versions of Python or the operating systems.

The following linear optimization problem

$$
\begin{aligned}
\max~&0.2x_1 + 0.4x_2 + 0.3x_3 \\
\text{s.t.}~&\|\pmb{x}\|_2 \leq 1
\end{aligned}
$$

can be implemented as follows to test the installation of the RSOME package.

```python
import numpy as np
from rsome import ro                # import the ro modeling tool

c = np.array([0.2, 0.4, 0.3])       # coefficients of the objective function

model = ro.Model()                  # create a Model object
x = model.dvar(3)                   # define x as an array of three variables

model.max(c @ x)                    # maximize the objective function
model.st(x.norm() <= 1)             # specify the constraint

model.solve()                       # solve the model by the default solver
```
```
Being solved by ECOS 2.0.14...
Solution status: Optimal solution found
Running time: 0.0001s
```

If the installation is successful, the problem will be solved by the default `ECOS` solver (see the documentation [here](https://github.com/embotech/ecos-python)) as it is a second-order cone program, and the solution status and running time will be printed. We can then access the optimal solution and the corresponding objective value can be attained by the `get()` method.

```python
print(f'x: {x.get()}')
print(f'Objective: {model.get()}'.format())
```
```
x: [0.37139068 0.74278135 0.55708601]
Objective: 0.5385164806182464
```

## Dependencies <a id="section1"></a>

The minimum dependencies of the current version of RSOME are:

- [Python](https://www.python.org/) >= 3.12
- [Pandas](https://pandas.pydata.org/) >= 0.25.0
- [NumPy](https://numpy.org/) >= 1.26.4
- [Numba](https://numba.pydata.org) >= 0.65.1
- [SciPy](https://scipy.org/) >= 1.17.1
- [ECOS](https://github.com/embotech/ecos) >= 2.0.10
- [Clarabel](https://clarabel.org/stable/) >= 0.11.0

The installation of commercial solvers is optional and the details can be found below.

## Solver Interfaces


RSOME offers interfaces for a range of open-source and commercial solvers. The open-source solvers like the Scipy linear solver, ECOS and Clarabel are installed with RSOME as its dependencies. However, commercial solvers requires additional installation steps. Please refer to the following table that directs you to their respective websites with installation instructions.

| Solver | License | Name | RSOME Interface | 
|:-------|:-----------|:------|:----------------|
|[SciPy >= 1.17.1](https://docs.scipy.org/doc/scipy/reference/optimize.html) | Open-source | `'scipy'` | `lpg_solver` |
|[ECOS >= 2.0.10](https://github.com/embotech/ecos-python) | Open-source | `'ecos'` | `eco_solver` |
|[Clarabel >= 0.11.0](https://github.com/oxfordcontrol/Clarabel.jl) | Open-source | `'clarabel'` | `clb_solver` |
|[Gurobi >= 11.0.0](https://www.gurobi.com/) | Commercial | `'gurobi'` | `grb_solver` |
|[Mosek >= 10.0.44](https://www.mosek.com/) | Commercial | `'mosek'` | `msk_solver` |
|[COPT >= 7.0.3](https://www.shanshu.ai/copt) | Commercial | `'copt'` | `cpt_solver` |

Consider the commercial COPT solver as an example; once successfully installed, it can be applied to solve the RSOME model via the imported solver interface object or the solver name `'copt'`.

```python
from rsome import cpt_solver as cpt

model.solve(cpt)             # Use the COPT solver interface cpt_solver
```
```
Being solved by COPT 8.0.5...
Solution status: 1
Running time: 0.0088s
```

```python
model.solve('copt')          # Use the solver name 'copt'
```
```
Being solved by COPT 8.0.5...
Solution status: 1
Running time: 0.0022s
```


## Citation <a id="section4">

If you use RSOME in your research, please cite our papers:

- Chen, Zhi, and Peng Xiong. 2023. [RSOME in Python: an open-source package for robust stochastic optimization made easy](https://pubsonline.informs.org/doi/abs/10.1287/ijoc.2023.1291). <i>INFORMS Journal on Computing</i> <b>35</b>(4) 717-724.

- Chen, Zhi, Melvyn Sim, Peng Xiong. 2020. [Robust stochastic optimization made easy with RSOME](https://pubsonline.informs.org/doi/abs/10.1287/mnsc.2020.3603). <i>Management Science</i> <b>66</b>(8) 3329-3339.

Bibtex entry:

```
@article{chen2021rsome,
  title={{RSOME} in {Python}: An open-source package for robust stochastic optimization made easy},
  author={Chen, Zhi and Xiong, Peng},
  journal={INFORMS Journal of Computing},
  volume={35},
  number={4},
  pages={717--724},
  year = {2023},
  publisher={INFORMS}
}
```

```
@article{chen2020robust,
  title={Robust stochastic optimization made easy with RSOME},
  author={Chen, Zhi and Sim, Melvyn and Xiong, Peng},
  journal={Management Science},
  volume={66},
  number={8},
  pages={3329--3339},
  year={2020},
  publisher={INFORMS}
}
```
