include(joinpath(@__DIR__, "standalone_common.jl"))
include(joinpath(@__DIR__, "athena_convert.jl"))

function usage()
    println("Usage:")
    println("  julia --project=. scripts/run_mode_decomposition.jl [--config PATH]")
    println()
    println("Runs the configured mode-decomposition workflow:")
    println("  input.format = \"athdf\" -> convert Athena snapshots to HDF5 first")
    println("  run.analysis = true    -> analyze_directional_modes.jl")
    println("  run.h5_output = true   -> export_mode_h5.jl")
end

if !isempty(ARGS) && ARGS[1] in ["-h", "--help"]
    usage()
    exit(0)
end

cfg_path = abspath(normpath(option_value(ARGS, "--config", config_path())))
positionals = positional_args(ARGS)
isempty(positionals) || error("Unexpected positional arguments: $(join(positionals, ", "))")

cfg = load_config(cfg_path)
if !cfg.run_analysis && !cfg.write_h5
    println("No work enabled. Set run.analysis or run.h5_output to true in $(cfg_path).")
    exit(0)
end

convert_athena_inputs!(cfg)

function run_script(script_name::String, cfg_path::String)
    script_path = joinpath(@__DIR__, script_name)
    run(`$(Base.julia_cmd()) --project=$(workspace_root()) $(script_path) --config $(cfg_path)`)
end

if cfg.run_analysis
    run_script("analyze_directional_modes.jl", cfg_path)
end

if cfg.write_h5
    run_script("export_mode_h5.jl", cfg_path)
end
