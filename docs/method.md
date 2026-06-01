# Method

This repository analyzes primitive-field HDF5 snapshots produced by an external
compressible-MHD simulation. It does not run a simulation and does not depend on
`MHDFlows`.

Each input file must contain:

- `gas_density`
- `i_velocity`, `j_velocity`, `k_velocity`
- `i_mag_field`, `j_mag_field`, `k_mag_field`
- `time`

The mode projection uses Cho-Lazarian-style linear compressible-MHD
eigenvectors. The Alfven magnetic component is projected directly. Slow and
fast magnetic components are reconstructed from the linear induction relation.
Slow and fast density components are reconstructed from the continuity
relation.

Two shell-spectrum conventions are retained:

- `analyze_modes.jl` reproduces the earlier raw shell sum on the stored
  real-FFT half-spectrum. It intentionally does not restore Hermitian symmetry.
- `analyze_directional_modes.jl` restores Hermitian symmetry and bins projected
  power directly in `k`, `k_perp`, and `k_parallel`. Prefer this script for new
  analyses.
