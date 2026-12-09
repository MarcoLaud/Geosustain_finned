# GEOSUSTAIN finned pipes

Compute pressure drop and heat transfer in a straight periodic pipe with a circular or fixed 2:1 elliptical cross-section. The finned cases have 16 internal trapezoidal fins. Each fin travels once around the perimeter over the first half of the pipe and reverses direction over the second half. The axes of the ellipse stay fixed along the pipe. Smooth versions of both sections provide analytical checks on the solver and post-processing.

## Install

Use Linux, Python 3.11 or later, and the OpenCFD distribution of OpenFOAM v2506 (double precision, 32-bit labels). Activate OpenFOAM according to your installation. A packaged installation, for example, can use `source /usr/lib/openfoam/openfoam2506/etc/bashrc`. Check the environment in the shell that will run the cases.

```bash
echo "$WM_PROJECT_VERSION $WM_PRECISION_OPTION $WM_LABEL_SIZE"
command -v checkMesh simpleFoam pimpleFoam
```

From the directory containing this README, install the Python package and test dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[test]'
geosustain-finned --help
```

## Run the smooth-pipe verification

```bash
geosustain-finned prepare smooth-circle runs/smooth-circle
geosustain-finned run runs/smooth-circle
geosustain-finned summary runs/smooth-circle
```

Repeat with `smooth-ellipse` in place of `smooth-circle` in all three commands. Both examples run in serial at Re = 500, with Pr = 20, 40 and 75. The summary gives the Darcy friction factor and one Nusselt number per Prandtl number. Multiply the reported friction factor by 500 to compare it with the table. The analytical Nu values apply to a uniform volumetric heat sink and a fixed wall temperature.

| Section | Analytical f·Re | Computed f·Re | Analytical Nu | Computed Nu across the three Pr |
| --- | ---: | ---: | ---: | ---: |
| Circle | 64.000 | 63.909 | 6.000 | 5.9990–5.9991 |
| 2:1 ellipse | 67.293 | 67.250 | 6.3087 | 6.3111–6.3144 |

## Run a finned pipe

The reference length is the hydraulic diameter of the smooth section, `Dh = 4A₀/P₀`. Both this diameter and the target bulk velocity are one in simulation units. Fin height, base width and tip width are 0.015, 0.030 and 0.0105 diameters. The circular mesh follows the fins around the axis. The elliptical mesh connects a fin-following near-wall region to a stationary core through a conforming band. Its fitted section coordinates and connectivity are included in the package.

| Preset | Cells | Length / Dh | Default Re | Solver and default duration |
| --- | ---: | ---: | ---: | --- |
| `smooth-circle` | 14,172 | 2 | 500 | SIMPLE, 3,000 iterations |
| `smooth-ellipse` | 20,008 | 2 | 500 | SIMPLE, 3,000 iterations |
| `finned-circle` | 7,880,320 | 35 | 3,300 | PIMPLE, time 250, step 0.001 |
| `finned-ellipse` | 13,713,408 | 35 | 3,300 | PIMPLE, time 12, step 0.0004 |

Build the full finned meshes on a high-memory compute node. Preparation uses one process even when the solver will use MPI. Allow space for the mesh, decomposed fields and saved time directories. Use a new case directory for each run. Inside an allocation with an MPI launcher compatible with OpenFOAM and Scotch decomposition available, set `RANKS` to the number of allocated MPI processes. The following examples use 512 ranks for the circle and 768 for the ellipse.

```bash
RANKS=512
geosustain-finned prepare finned-circle runs/finned-circle --ranks "$RANKS"
geosustain-finned run runs/finned-circle
geosustain-finned summary runs/finned-circle --start 200 --end 250
```

`run` checks the mesh, decomposes it when multiple ranks are requested, launches the solver and reconstructs the last written time. Run this command once per fresh case. To examine thermal startup on the fixed ellipse, use its shorter sampling interval.

```bash
RANKS=768
geosustain-finned prepare finned-ellipse runs/finned-ellipse --ranks "$RANKS"
geosustain-finned run runs/finned-ellipse
geosustain-finned summary runs/finned-ellipse --start 0 --end 12
```

The ellipse example measures startup. Estimating developed-flow heat transfer requires a longer run, a stationary averaging window and a mesh-sensitivity study. Use `geosustain-finned prepare --help` for Reynolds number, Prandtl numbers, fixed time step, end time and field-output interval. For transient cases, time is in units of Dh/Ub. The launcher stops if the peak Courant number exceeds 0.4.

## Model and outputs

The inlet and outlet are translationally periodic. A uniform pressure-gradient forcing maintains the bulk velocity. The walls are no-slip and isothermal. The transient solver integrates the incompressible equations with second-order backward time differencing, central momentum convection and no turbulence closure. Each temperature starts at the wall value and evolves as a passive scalar with its own constant volumetric sink. The circular case uses central scalar convection and the elliptical case uses first-order upwind. A reproducible pair of cross-stream rolls perturbs the initial parabolic velocity profile inside the fin tips.

The sink strength uses the circular-pipe heat-transfer correlation of Hidman et al. The measured Nu is computed independently from the integrated wall temperature gradient and the difference between the wall and velocity-weighted bulk temperatures. The area used to normalize heat transfer is the smooth-wall perimeter times the pipe length. The friction factor is `f = 2 aₓ Dh / Ub²`, where `aₓ` is the driving acceleration. Transient summaries average the instantaneous measurements over `(start, end]`. [Hidman et al., International Journal of Heat and Mass Transfer](https://doi.org/10.1016/j.ijheatmasstransfer.2025.128114)

Each generated case includes the mesh under `constant/polyMesh/`, initial fields under `0/`, solver dictionaries under `system/`, and a summary of the case parameters in `pipe.json`. After the run, solver logs and time directories are in the case root. The wall heat flux, bulk temperatures and bulk velocity histories are under `postProcessing/`.

## Tests

```bash
python -m pytest -m 'not native'
python -m pytest -m native
```

The first command checks geometry, periodic mesh connectivity and case generation. The second runs the smooth analytical comparisons and exercises both transient transport setups on short meshes. Native tests require the activated OpenFOAM environment.
