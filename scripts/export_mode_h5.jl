include(joinpath(@__DIR__, "standalone_common.jl"))

function usage()
    println("Usage:")
    println("  julia --project=. scripts/export_mode_h5.jl [--config PATH] [INPUT.h5|INPUT_DIR]")
    println("      [--outdir DIR] [--prefix NAME] [--device cpu|gpu]")
    println("      [--cs VALUE] [--L VALUE] [--fluctuation-only] [--include-mean-velocity] [--float64]")
    println()
    println("Defaults:")
    println("  input, output root, and device from config/config.toml")
    println("  --outdir ANALYSIS_OUTPUT/exported_modes/PREFIX")
    println("  --cs and --L from config physical parameters")
    println()
    println("GPU mode is optional. Install CUDA.jl in this project before using --device gpu.")
end

if !isempty(ARGS) && ARGS[1] in ["-h", "--help"]
    usage()
    exit(0)
end

const EXPORT_OPTIONS_WITH_VALUES = Set(["--config", "--outdir", "--prefix", "--device", "--cs", "--L"])
const EXPORT_FLAG_OPTIONS = Set(["--fluctuation-only", "--include-mean-velocity", "--float64"])

cfg = load_config(option_value(ARGS, "--config", config_path()))
if !cfg.write_h5
    println("HDF5 mode output disabled by config run.h5_output = false")
    exit(0)
end

positionals = positional_args(ARGS; options_with_values = EXPORT_OPTIONS_WITH_VALUES, flag_options = EXPORT_FLAG_OPTIONS)
length(positionals) <= 1 || error("Expected at most one input path, got $(length(positionals))")
input_source = isempty(positionals) ? input_root(cfg) : positionals[1]
paths = list_snapshot_paths(input_source)
isempty(paths) && error("No input HDF5 files found at $(abspath(normpath(input_source)))")

prefix_override = option_value(ARGS, "--prefix", nothing)
prefix_override === nothing || length(paths) == 1 || error("--prefix can only be used with a single input file")
outdir_override = option_value(ARGS, "--outdir", nothing)
cₛ = parse(Float64, option_value(ARGS, "--cs", string(cfg.cₛ)))
L = parse(Float64, option_value(ARGS, "--L", string(cfg.L)))
device_name = lowercase(option_value(ARGS, "--device", cfg.device))
background_plus_mode = cfg.export_fluctuation_only ? false : !has_option(ARGS, "--fluctuation-only")
include_mean_velocity = cfg.export_include_mean_velocity || has_option(ARGS, "--include-mean-velocity")
write_float64 = cfg.export_float64 || has_option(ARGS, "--float64")
device_name in ("gpu", "cpu") || error("Unsupported device `$(device_name)`. Use --device gpu or --device cpu.")

compute_T = Float64
if device_name == "gpu"
    Base.find_package("CUDA") === nothing &&
        error("CUDA.jl is not installed. Run `julia --project=. -e 'using Pkg; Pkg.add(\"CUDA\")'` before using --device gpu.")
    include(joinpath(@__DIR__, "gpu_decomposition.jl"))
    cuda_backend_functional() || error("Requested --device gpu, but CUDA is not functional on this machine.")
end

to_host_array(arr::Array) = arr
to_host_array(arr) = Array(arr)
add_scalar_background(arr, value) = arr .+ value

function write_dataset(file, name, arr, output_T)
    write(file, name, output_T.(to_host_array(arr)))
end

function export_outdir(cfg::AnalysisConfig, input_path::String, prefix::String, outdir_override, count::Int)
    if outdir_override === nothing
        return joinpath(export_root(cfg), prefix)
    end
    root = abspath(normpath(outdir_override))
    return count == 1 ? root : joinpath(root, prefix)
end

function export_snapshot(input_path::String, cfg::AnalysisConfig; prefix_override = nothing, outdir_override = nothing, count::Int = 1)
    prefix = prefix_override === nothing ? splitext(basename(input_path))[1] : String(prefix_override)
    outdir = export_outdir(cfg, input_path, prefix, outdir_override, count)
    snapshot = read_snapshot(input_path)
    meta = CaseMetadata(;
        nx = size(snapshot.ux, 1),
        L = L,
        cₛ = cₛ,
        kf = cfg.kf,
        forcing_power = cfg.forcing_power,
        ν = cfg.ν,
        η = cfg.η,
    )

    println("Reading snapshot: $(input_path)")
    println("Grid: $(size(snapshot.ux))")
    println("Device: $(uppercase(device_name))")
    println("Decomposing velocity, magnetic field, and density into Alfven/slow/fast modes...")

    fields = if device_name == "gpu"
        decompose_snapshot_mode_fields_gpu(snapshot, meta; T = compute_T)
    else
        decompose_snapshot_mode_fields(snapshot, meta)
    end

    output_T = write_float64 ? Float64 : eltype(snapshot.bx)
    output_T <: AbstractFloat || (output_T = Float32)
    mkpath(outdir)

    function write_common_attrs(file, mode_label)
        attrs(file)["mode_label"] = mode_label
        attrs(file)["source_file"] = input_path
        attrs(file)["sound_speed"] = meta.cₛ
        attrs(file)["box_size"] = meta.L
        attrs(file)["mean_density"] = fields.rho_mean
        attrs(file)["mean_velocity"] = collect(fields.velocity_mean)
        attrs(file)["mean_magnetic_field"] = collect(fields.B0)
        attrs(file)["alfven_speed_from_mean_field"] = fields.VA
        attrs(file)["alpha_cs2_over_va2"] = fields.alpha
        attrs(file)["sonic_mach_number"] = fields.Mₛ
        attrs(file)["plasma_beta_mean_field"] = fields.beta
        attrs(file)["density_representation"] = background_plus_mode ? "mean_density_plus_mode_perturbation" : "mode_density_perturbation_only"
        attrs(file)["magnetic_representation"] = background_plus_mode ? "mean_B_plus_mode_fluctuation" : "mode_magnetic_fluctuation_only"
        attrs(file)["velocity_representation"] = include_mean_velocity ? "mean_velocity_plus_mode_fluctuation" : "mode_velocity_fluctuation_only"
        attrs(file)["decomposition_device"] = device_name
        attrs(file)["decomposition_compute_type"] = string(compute_T)
        attrs(file)["array_output_type"] = string(output_T)
        attrs(file)["decomposition_note"] = "Cho-Lazarian-style linear compressible MHD mode projection using the snapshot mean magnetic field."
    end

    function write_mode_file(path, mode_label, mode_symbol)
        velocity = getproperty(fields.velocity, mode_symbol)
        magnetic = getproperty(fields.magnetic_fluct, mode_symbol)
        density = getproperty(fields.density_fluct, mode_symbol)
        ux = include_mean_velocity ? add_scalar_background(velocity[1], fields.velocity_mean[1]) : velocity[1]
        uy = include_mean_velocity ? add_scalar_background(velocity[2], fields.velocity_mean[2]) : velocity[2]
        uz = include_mean_velocity ? add_scalar_background(velocity[3], fields.velocity_mean[3]) : velocity[3]
        bx = background_plus_mode ? add_scalar_background(magnetic[1], fields.B0[1]) : magnetic[1]
        by = background_plus_mode ? add_scalar_background(magnetic[2], fields.B0[2]) : magnetic[2]
        bz = background_plus_mode ? add_scalar_background(magnetic[3], fields.B0[3]) : magnetic[3]
        ρ = background_plus_mode ? add_scalar_background(density, fields.rho_mean) : density

        h5open(path, "w") do file
            write_dataset(file, "i_velocity", ux, output_T)
            write_dataset(file, "j_velocity", uy, output_T)
            write_dataset(file, "k_velocity", uz, output_T)
            write_dataset(file, "i_mag_field", bx, output_T)
            write_dataset(file, "j_mag_field", by, output_T)
            write_dataset(file, "k_mag_field", bz, output_T)
            write_dataset(file, "gas_density", ρ, output_T)
            isfinite(snapshot.time) && write(file, "time", snapshot.time)
            write_common_attrs(file, mode_label)
        end
        return path
    end

    outputs = Dict(
        :alfven => write_mode_file(joinpath(outdir, "$(prefix)_alfven.h5"), "alfven", :alfven),
        :slow => write_mode_file(joinpath(outdir, "$(prefix)_slow.h5"), "slow", :slow),
        :fast => write_mode_file(joinpath(outdir, "$(prefix)_fast.h5"), "fast", :fast),
    )

    println("Wrote mode HDF5 files:")
    println("  Alfven: $(outputs[:alfven])")
    println("  Slow:   $(outputs[:slow])")
    println("  Fast:   $(outputs[:fast])")
    return outputs
end

ensure_output_dirs!(cfg)
for path in paths
    export_snapshot(path, cfg; prefix_override = prefix_override, outdir_override = outdir_override, count = length(paths))
end
