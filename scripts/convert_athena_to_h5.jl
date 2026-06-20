include(joinpath(@__DIR__, "standalone_common.jl"))
include(joinpath(@__DIR__, "athena_convert.jl"))

function usage()
    println("Usage:")
    println("  julia --project=. scripts/convert_athena_to_h5.jl [--config PATH] [INPUT.athdf|INPUT_DIR] [--outdir DIR] [--overwrite]")
    println()
    println("Defaults:")
    println("  input and converted output from config/config.toml")
    println("  Athena grid handling from [athena] metadata = auto|required|manual")
end

if !isempty(ARGS) && ARGS[1] in ["-h", "--help"]
    usage()
    exit(0)
end

const CONVERT_OPTIONS_WITH_VALUES = Set(["--config", "--outdir"])
const CONVERT_FLAG_OPTIONS = Set(["--overwrite"])

cfg = load_config(option_value(ARGS, "--config", config_path()))
args = positional_args(ARGS; options_with_values = CONVERT_OPTIONS_WITH_VALUES, flag_options = CONVERT_FLAG_OPTIONS)
length(args) <= 1 || error("Expected at most one input path, got $(length(args))")

input_path = isempty(args) ? source_input_root(cfg) : abspath(normpath(args[1]))
output_path = abspath(normpath(option_value(ARGS, "--outdir", cfg.athena_output_path)))
overwrite = cfg.athena_overwrite || has_option(ARGS, "--overwrite")

cfg = AnalysisConfig(;
    input_path = input_path,
    output_root = cfg.output_root,
    input_format = "athdf",
    athena_metadata = cfg.athena_metadata,
    athena_eos = cfg.athena_eos,
    athena_magnetic = cfg.athena_magnetic,
    athena_gravity = cfg.athena_gravity,
    athena_output_path = output_path,
    athena_nx = cfg.athena_nx,
    athena_ny = cfg.athena_ny,
    athena_nz = cfg.athena_nz,
    athena_overwrite = overwrite,
    run_analysis = cfg.run_analysis,
    write_h5 = cfg.write_h5,
    device = cfg.device,
    export_fluctuation_only = cfg.export_fluctuation_only,
    export_include_mean_velocity = cfg.export_include_mean_velocity,
    export_float64 = cfg.export_float64,
    L = cfg.L,
    cₛ = cfg.cₛ,
    kf = cfg.kf,
    forcing_power = cfg.forcing_power,
    ν = cfg.ν,
    η = cfg.η,
    t_start_fraction = cfg.t_start_fraction,
    k_fit_min = cfg.k_fit_min,
    k_fit_max = cfg.k_fit_max,
    k_plot_max = cfg.k_plot_max,
)

convert_athena_inputs!(cfg)
