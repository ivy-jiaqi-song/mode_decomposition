# Standalone MHD mode decomposition

This repository performs Cho-Lazarian-style compressible-MHD mode decomposition
on HDF5 snapshots produced elsewhere. The simulation solver is intentionally not
included: drop remote-run snapshots into `input_snapshots/`, then run the local
analysis scripts.

## Setup

Install Julia 1.10 or later, then instantiate the project:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The required packages are `FFTW.jl`, `HDF5.jl`, and `PyPlot.jl`. The committed
`Manifest.toml` pins the tested dependency set. Edit `config/analysis.toml` if
the remote simulation used different physical parameters.

## Input contract

Place one or more `.h5` files in `input_snapshots/`. Each file must contain:

- `gas_density`
- `i_velocity`, `j_velocity`, `k_velocity`
- `i_mag_field`, `j_mag_field`, `k_mag_field`
- `time`

Snapshots are intentionally ignored by Git because they are large remote-run
artifacts.

## Analysis

Run the preferred direct Fourier analysis:

```bash
julia --project=. scripts/analyze_directional_modes.jl
```

It writes CSV summaries under `outputs/analysis/` and figures under
`outputs/figures/`. By default it analyzes the final quarter of the available
snapshot-time range. Override that window with:

```bash
julia --project=. scripts/analyze_directional_modes.jl T_START K_FIT_MIN K_FIT_MAX K_PLOT_MAX
```

The earlier half-spectrum shell-sum comparison is retained for reproducibility:

```bash
julia --project=. scripts/analyze_modes.jl
```

Generate a local slope table after the direct analysis:

```bash
julia --project=. scripts/local_slope_diagnosis.jl
```

## Export mode fields

Export real-space Alfven, slow, and fast fields for one snapshot:

```bash
julia --project=. scripts/export_mode_h5.jl input_snapshots/state_t_0006.h5
```

The default CPU exporter writes to `outputs/exported_modes/STATE_NAME/`. GPU
export remains optional:

```bash
julia --project=. -e 'using Pkg; Pkg.add("CUDA")'
julia --project=. scripts/export_mode_h5.jl input_snapshots/state_t_0006.h5 --device gpu
```

After exporting snapshots, compare the round-tripped real-space fields against
the direct Fourier projection:

```bash
julia --project=. scripts/compare_exported_mode_spectra.jl
```

See `docs/method.md` for the decomposition and spectrum conventions.
