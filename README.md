# Standalone MHD mode decomposition

This repository is a Julia calculation tool for Cho-Lazarian-style
compressible-MHD mode decomposition on existing HDF5 snapshots. It does not run
a simulation solver; it reads snapshots produced elsewhere and writes analysis
products and optional decomposed-mode HDF5 files.

## Setup

Install Julia 1.10 or later, then instantiate the project:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The required packages are `FFTW.jl`, `HDF5.jl`, and `PyPlot.jl`. The committed
`Manifest.toml` pins the tested dependency set. GPU export is optional and
requires `CUDA.jl`.

## Configure

Edit `config/config.toml` before running. The input can be either a single
`.h5` file or a directory containing `.h5` files:

```toml
[paths]
input = "C:/path/to/snapshots"
output = "results"

[run]
analysis = true
h5_output = true
device = "cpu"
```

Relative paths are resolved from the repository root. Generated products and
local data folders are ignored by Git.

## Input Contract

Each input HDF5 file must contain:

- `gas_density`
- `i_velocity`, `j_velocity`, `k_velocity`
- `i_mag_field`, `j_mag_field`, `k_mag_field`
- `time`

## Run

Run the config-driven workflow:

```bash
julia --project=. scripts/run_mode_decomposition.jl
```

This script runs `scripts/analyze_directional_modes.jl` when
`run.analysis = true`, and runs `scripts/export_mode_h5.jl` when
`run.h5_output = true`.

Outputs are written under the configured output root:

- `analysis/`: CSV summaries and markdown diagnostics
- `figures/`: spectrum plots
- `exported_modes/`: Alfven, slow, and fast HDF5 mode files

You can also run individual steps:

```bash
julia --project=. scripts/analyze_directional_modes.jl --config config/config.toml
julia --project=. scripts/export_mode_h5.jl --config config/config.toml
```

For GPU export:

```bash
julia --project=. -e 'using Pkg; Pkg.add("CUDA")'
```

Then set `device = "gpu"` in `config/config.toml`, or pass
`--device gpu` to `scripts/export_mode_h5.jl`.

See `docs/method.md` for the decomposition and spectrum conventions.
