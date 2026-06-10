include(joinpath(@__DIR__, "standalone_common.jl"))

function usage()
    println("Usage:")
    println("  julia --project=. scripts/local_slope_diagnosis.jl [--config PATH] [mode_csv] [undecomposed_csv]")
    println()
    println("Defaults:")
    println("  ANALYSIS_OUTPUT/analysis/mode_spectra_direct_shell.csv")
    println("  ANALYSIS_OUTPUT/analysis/undecomposed_spectra_direct_shell.csv")
end

if !isempty(ARGS) && ARGS[1] in ["-h", "--help"]
    usage()
    exit(0)
end

cfg = load_config(option_value(ARGS, "--config", config_path()))
args = positional_args(ARGS)
ensure_output_dirs!(cfg)
paths = list_snapshot_paths(input_root(cfg))
isempty(paths) && error("No HDF5 snapshots found at $(input_root(cfg))")
meta = metadata_for_snapshot(read_snapshot(paths[1]), cfg)
mode_path = length(args) >= 1 ? normpath(args[1]) : joinpath(analysis_root(cfg), "mode_spectra_direct_shell.csv")
undecomp_path = length(args) >= 2 ? normpath(args[2]) : joinpath(analysis_root(cfg), "undecomposed_spectra_direct_shell.csv")
isfile(mode_path) || error("Run analyze_directional_modes.jl first. Missing: $(mode_path)")
isfile(undecomp_path) || error("Run analyze_directional_modes.jl first. Missing: $(undecomp_path)")

mode = read_direct_shell_csv(mode_path)
undecomp = read_spectra_csv(undecomp_path)
bands = [(4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 24.0), (24.0, 32.0), (32.0, 40.0)]

format_fit(fit) = fit === nothing ? "n/a" : @sprintf("%.3f", fit.slope)
function table_row(name, k, values)
    fits = [format_fit(fit_log_slope(k, values; kmin = a, kmax = b)) for (a, b) in bands]
    return "| " * join([name; fits], " | ") * " |"
end

header = ["curve"; [@sprintf("%.0f-%.0f", a, b) for (a, b) in bands]]
summary_path = joinpath(analysis_root(cfg), "local_slope_diagnosis.md")
open(summary_path, "w") do io
    println(io, "# Local slope diagnosis")
    println(io)
    println(io, "- mode spectra: `$(mode_path)`")
    println(io, "- undecomposed spectra: `$(undecomp_path)`")
    println(io, "- conservative component-wise 2/3 cutoff: `k <= $(round(component_kmax(meta.nx, meta.L) * 2 / 3, digits = 4))`")
    println(io)
    println(io, "## Undecomposed spectra")
    println(io)
    println(io, "| " * join(header, " | ") * " |")
    println(io, "| " * join(fill("---", length(header)), " | ") * " |")
    println(io, table_row("kinetic", undecomp.k, undecomp.kinetic))
    println(io, table_row("magnetic fluctuation", undecomp.k, undecomp.magnetic_fluct))
    println(io)
    println(io, "## Mode spectra")
    println(io)
    println(io, "| " * join(header, " | ") * " |")
    println(io, "| " * join(fill("---", length(header)), " | ") * " |")
    for sym in MODE_FIELDS
        println(io, table_row(string(sym), mode.k, mode.spectra[sym]))
    end
end

println("Wrote local slope diagnosis: $(summary_path)")
