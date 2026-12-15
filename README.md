# Homogeneous mass-spring surface

A NumPy-based simulation of the deformation of a homogeneous elastic surface under a localized external load. The model uses SI units and can display the motion in Pygame and the final geometry in Matplotlib.

## Acknowledgments

This project is inspired by the [massspring simulator](https://github.com/pooya-shams/massspring) developed by Pooya Shams Kolahi. The original approach has been adapted and optimized for efficient elastic surface deformation simulations using vectorized NumPy operations, reducing Python-level loops and object-oriented computational overhead. Spring forces are computed in batches and accumulated using `numpy.bincount`. The implementation is specialized for homogeneous elastic surfaces. No comparative performance benchmark is reported.

The original project is distributed under the [MIT License](https://github.com/pooya-shams/massspring/blob/master/LICENSE).

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
python -m pip install -r requirements.txt
```

On Windows, activate the environment using `.venv\Scripts\activate` instead.

## Usage

```bash
python mesh_numpy.py
```

Run without animation, or without either graphical output:

```bash
python mesh_numpy.py --headless
python mesh_numpy.py --headless --no-plot
```

Only NumPy is needed for the second command. Press Escape or close the Pygame window to stop an interactive simulation early.

## Model

The surface consists of an N × N grid of movable point masses with one coincident, fixed anchor per node. Horizontal, vertical and (optionally) one family of diagonal springs connect neighboring nodes. All neighbor springs have stiffness `k`; all anchor springs have stiffness `k2` and zero rest length. No random stiffness field is used.

Spring forces follow Hooke's law along each spring. A constant load is applied to nodes within a circular region centered at `(posx, posy)`: nodes within radius R/√2 receive the full vector `f`, and the remaining nodes within R receive half of it. R is one tenth of the mesh width. Linear and cubic velocity damping dissipate motion. The equations are integrated using semi-implicit Euler. Convergence requires both the maximum nodal net-force norm and maximum velocity norm to fall below their respective tolerances after the minimum number of steps.

## Default parameters

Edit the constants at the top of `mesh_numpy.py`.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `N` | 32 | Nodes per edge |
| `mesh_size` | 0.05 m | Edge-to-edge width |
| `m` | 0.00016 kg | Mass per movable node |
| `k` | 200 N/m | Neighbor stiffness |
| `k2` | 0.2 N/m | Anchor stiffness |
| `f` | (0, 0, -0.01) N | Force per fully loaded node (not total force) |
| `DT` | 0.0001 s | Integration step |
| `LINEAR_DAMPING` | 0.03 kg/s | Linear damping coefficient |
| `DAMPING` | 0.1 kg s/m² | Cubic damping coefficient |
| `FORCE_TOL` | 1e-6 N | Net-force tolerance |
| `VELOCITY_TOL` | 1e-4 m/s | Velocity tolerance |

## Example numerical result

With the default configuration, the headless simulation produced 1,024 movable nodes, 3,969 springs, 32 loaded nodes, a total vertical load of -0.24 N, and approximately 7.65 mm of maximum downward deformation. It converged after 21,202 integration steps. Small numerical differences across environments are possible.

## Using the simulation from Python

```python
from mesh_numpy import create_surface, simulate, deformation_field

surface = create_surface(0.0, 0.0, (0.0, 0.0, -0.01))
initial, final = simulate(surface, displaying=False)
displacement = final - initial  # meters, shape (1024, 3)
points, transformed, normalized = deformation_field(initial, final)
```

`deformation_field` returns dimensionless arrays of shape `(3, N*N)` using the mesh width as the normalization scale (multiply by `mesh_size / 2` to recover meters). Pass the actual mesh width if using a nondefault grid.

## Limitations

This is a discrete surface on an elastic foundation, not a calibrated continuum or volumetric tissue model. The single diagonal family introduces directional bias. Changing resolution, stiffness, mass or loading may require adjusting the time step and convergence settings. Results are not experimentally validated. The default headless numerical run was tested; graphical rendering was not tested.
