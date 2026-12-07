# MultiView ME Inversion

Pixel-by-pixel Bayesian inversion of co-aligned Stokes profiles using DREAM
MCMC and Milne–Eddington atmosphere model. Views share one magnetic field `{Bz, Bx, By}`;
each view has its own velocity, wavelength grid, noise, and
atmospheric parameters.

Adapted from [StokesInversion](https://github.com/HaoLi-70/StokesInversion), with development assistance from OpenAI Codex.

---

## Parameters

Follows the analytic solutions described in Introduction to Spectropolarimetry by J. C. del Toro Iniesta (2003), and Polarization in Spectral Lines by E. Landi Degl’Innocenti & M. Landolfi (2004).

- Instead of using the source function ($S_0$) and its gradient ($S_1$), the code adopts:

  - $S$ = $S_0$ + $S_1$
  - $\beta$ = $S_0$/($S_0$ + $S_1$)

$S$ corresponds to the continuum intensity, which is less correlated with other model parameters.

---

## Requirements

- C compiler
- MPI library — for parallel execution.
- [CFITSIO](https://heasarc.gsfc.nasa.gov/docs/software/fitsio/) (for FITS file input/output)
  - It can be easily installed using Homebrew on macOS or apt on Ubuntu.
- Make / GNU Make

## Build and run

```sh
./configure
make
cp examples/phihmi
mpirun -np 4 ../../MultiViewINV ./input 
```

- If CFITSIO is not detected automatically, specify its library and include paths using lflags="PATH/lib" and iflags="PATH/include" in configure file
- The default control file is `./input`.

---

## Control file

Place global settings first, followed by optional `[view_defaults]` and
consecutive `[view 0]`, `[view 1]`. Single-view inversion also require
`[view 0]`. All views must be spatially co-aligned.

- `field_frame_longitude`, `field_frame_latitude`, `field_frame_rotation`:
  define the coordinate system of the inferred magnetic field, in degrees. Longitude and latitude specify the +z direction. Counterclockwise rotation sets the +x with respect to solar north. If one of three keyweords omitted, the coordinate frame of view 0 is used.
- `observer_longitude`, `observer_latitude`, `stokes_rotation`:specify each observer's heliographic longitude and latitude, and the counterclockwise rotation of the Stokes Q reference axis from solar north, all in degrees.
- `Bounds_<parameter> = lower, upper`:
  set parameter bounds. Use global `Bounds_Bz`, `Bounds_Bx`, and `Bounds_By` for the shared field (G), and `Bounds_Vlos` (km/s), `Bounds_Dopp` (m$\rm \AA$), `Bounds_Damp`, `Bounds_Eta`, and `Bounds_Beta` in `[view_defaults]` or individual view sections. Continuum bounds are derived from each observed profile.
- `Invert_<parameter> = No, value`:
  fix a model parameter with the value in the inversion. global: `Bz`, `Bx`, `By`. individual: `Vlos`, `Dopp`, `Damp`, `Eta`, `Beta`, `Continuum`
- `num_chains`:
  number of chains.
- `burnin_generations`:
  maximum burn-in proposal generations.
- `sampling_generations`:
  number of sampling states retained per chain after burn-in, including the initial sampling state. 
- `sample_output = NONE | MAGNETIC | ALL`:
  save no samples, free magnetic parameters, or all free parameters. Saved samples also include log likelihood.
  - Note: sample files can be very large.
- `max_sample_file_gb`: 
  maximum allowed sample file size in GiB. The code stops if the estimated size exceeds this limit.
- `sol_box = x0, x1, y0, y1`:
  select the image region to invert. Pixel indices start at 0, and both endpoints are included. Use `-1, -1, -1, -1` to invert the full image [default].




---

## Input FITS and noise

Each observation primary HDU has FITS axes `[nw, 4, nx, ny]`, ordered
wavelength, Stokes I/Q/U/V, x, y. NumPy shape is `(ny, nx, 4, nw)`.

Each wavelength file contains a one-dimensional array of `nw`.
Wavelengths and line centers are in Angstrom. Each `lines` entry specifies
`line_center, effective_Lande_factor`.

| `noise_mode`           | Standard deviation σ                                |
| ------------------------ | ---------------------------------------------------- |
| `INTENSITY1`           | noise_level *$I_{max}$                             |
| `INTENSITY2`           | noise_level *$I(\lambda)$                          |
| `INTENSITY3` (default) | noise_level *$\sqrt{I(\lambda) I_{max}}$           |
| `GLOBAL`               | HDU 2 of the observation file, FITS axes `[nw, 4]` |
| `PIXEL`                | HDU 2 matching the observation dimensions            |

- $I_{max}$ is the maximum observed Stokes I for the current pixel and view.
- The four `noise_level` values correspond to I/Q/U/V. Noise must be finite
  and positive.

---

## Outputs

`result_path` contains three float32 FITS HDUs:

| HDU                      | Contents                                                              |
| ------------------------ | --------------------------------------------------------------------- |
| `BEST_FIT`             | Model parameters followed by joint log likelihood                     |
| `PARAMETER_QUANTILE`   | Marginal 15.87% and 84.13% quantiles                                  |
| `SAMPLING_DIAGNOSTICS` | Burn-in acceptance, sampling acceptance, burn-in proposal generations |

- Parameter order is shared Bz/Bx/By, then each view's Vlos,
  Dopp, Damp, Eta, Continuum, Beta.
- Samples are stored as float32 in `sample_path`.

---

## Python tools

- [hmi_phi_alignment.ipynb](python/hmi_phi_alignment.ipynb): Align HMI and
  PHI/HRT observations, and export co-aligned Stokes FITS files.
- [analyze_samples.ipynb](python/analyze_samples.ipynb): Read samples for a
  selected pixel.
- [transform.ipynb](python/transform.ipynb): Transform inferred magnetic-field
  components to another coordinate frame.

---

## Forward synthesis

Set `run_mode = FORWARD` and `./MultiViewINV input` with one MPI process,
using the configuration matching the result.

---

## License

MIT License.
