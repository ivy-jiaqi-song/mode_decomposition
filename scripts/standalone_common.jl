using FFTW
using HDF5
using LinearAlgebra
using Printf
using Statistics
using TOML

workspace_root() = normpath(joinpath(@__DIR__, ".."))
config_path() = joinpath(workspace_root(), "config", "config.toml")
local_config_path() = joinpath(workspace_root(), "config", "config.local.toml")
legacy_config_path() = joinpath(workspace_root(), "config", "analysis.toml")

const MODE_FIELDS = [
    :v_alfven,
    :b_alfven,
    :v_slow,
    :b_slow,
    :rho_slow,
    :v_fast,
    :b_fast,
    :rho_fast,
]

Base.@kwdef struct AnalysisConfig
    input_path::String = joinpath(workspace_root(), "data", "snapshots")
    output_root::String = joinpath(workspace_root(), "results")
    input_format::String = "h5"
    athena_metadata::String = "auto"
    athena_eos::String = "isothermal"
    athena_magnetic::Bool = true
    athena_gravity::Bool = false
    athena_output_path::String = joinpath(workspace_root(), "results", "converted_h5")
    athena_nx::Union{Nothing,Int} = nothing
    athena_ny::Union{Nothing,Int} = nothing
    athena_nz::Union{Nothing,Int} = nothing
    athena_overwrite::Bool = false
    run_analysis::Bool = true
    write_h5::Bool = false
    device::String = "cpu"
    export_fluctuation_only::Bool = false
    export_include_mean_velocity::Bool = false
    export_float64::Bool = false
    L::Float64 = 2π
    cₛ::Float64 = sqrt(2.0)
    kf::Float64 = 2.0
    forcing_power::Float64 = 8.0e3
    ν::Float64 = 1.0e-2
    η::Float64 = 1.0e-2
    t_start_fraction::Float64 = 0.75
    k_fit_min::Float64 = 4.0
    k_fit_max::Float64 = 20.0
    k_plot_max::Float64 = 40.0
end

Base.@kwdef struct CaseMetadata
    nx::Int
    L::Float64
    cₛ::Float64
    kf::Float64
    forcing_power::Float64
    ν::Float64
    η::Float64
end

mutable struct EnergyHistory
    times::Vector{Float64}
    rho_mean::Vector{Float64}
    kinetic::Vector{Float64}
    magnetic_total::Vector{Float64}
    magnetic_fluct::Vector{Float64}
    total_resolved::Vector{Float64}
    fluct_total::Vector{Float64}
    B0mag::Vector{Float64}
end

EnergyHistory() = EnergyHistory(
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
)

mutable struct ModeSpectrumAccumulator
    count::Int
    k::Vector{Float64}
    v_alfven::Vector{Float64}
    b_alfven::Vector{Float64}
    v_slow::Vector{Float64}
    b_slow::Vector{Float64}
    v_fast::Vector{Float64}
    b_fast::Vector{Float64}
end

ModeSpectrumAccumulator() = ModeSpectrumAccumulator(
    0,
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
    Float64[],
)

source_input_root(cfg::AnalysisConfig) = cfg.input_path
input_root(cfg::AnalysisConfig) = cfg.input_format == "athdf" ? cfg.athena_output_path : cfg.input_path
input_root() = input_root(load_config())
outputs_root(cfg::AnalysisConfig) = cfg.output_root
outputs_root() = outputs_root(load_config())
analysis_root(cfg::AnalysisConfig) = joinpath(outputs_root(cfg), "analysis")
analysis_root() = analysis_root(load_config())
figure_root(cfg::AnalysisConfig) = joinpath(outputs_root(cfg), "figures")
figure_root() = figure_root(load_config())
export_root(cfg::AnalysisConfig) = joinpath(outputs_root(cfg), "exported_modes")
export_root() = export_root(load_config())

function ensure_output_dirs!(cfg::AnalysisConfig)
    mkpath(analysis_root(cfg))
    mkpath(figure_root(cfg))
    mkpath(export_root(cfg))
    return nothing
end

ensure_output_dirs!() = ensure_output_dirs!(load_config())

function config_table(raw, name::String)
    table = get(raw, name, Dict{String,Any}())
    table isa AbstractDict || error("Expected `[$(name)]` to be a TOML table")
    return table
end

function config_value(raw, section::String, key::String, default; aliases = String[])
    table = config_table(raw, section)
    for candidate in (key, aliases...)
        haskey(table, candidate) && return table[candidate]
    end
    for candidate in (key, aliases...)
        haskey(raw, candidate) && return raw[candidate]
    end
    return default
end

function config_float(raw, section::String, key::String, default; aliases = String[])
    return Float64(config_value(raw, section, key, default; aliases = aliases))
end

function config_bool(raw, section::String, key::String, default; aliases = String[])
    value = config_value(raw, section, key, default; aliases = aliases)
    value isa Bool && return value
    if value isa AbstractString
        lowered = lowercase(strip(value))
        lowered == "true" && return true
        lowered == "false" && return false
    end
    error("Config value `$(section).$(key)` must be true or false")
end

function config_string(raw, section::String, key::String, default; aliases = String[])
    return String(config_value(raw, section, key, default; aliases = aliases))
end

function optional_config_int(value, label::String)
    value === nothing && return nothing
    value isa Integer && return Int(value)
    value isa AbstractString && return parse(Int, strip(value))
    error("Config value `$(label)` must be an integer")
end

function resolve_config_path(value; base::String = workspace_root())
    path = normpath(String(value))
    return isabspath(path) ? path : normpath(joinpath(base, path))
end

function load_config(path::String = config_path())
    if path == config_path() && isfile(local_config_path())
        path = local_config_path()
    end
    if !isfile(path) && path == config_path() && isfile(legacy_config_path())
        path = legacy_config_path()
    end
    isfile(path) || error("Analysis config not found: $(path)")
    raw = TOML.parsefile(path)
    device = lowercase(config_string(raw, "run", "device", "cpu"))
    device in ("cpu", "gpu") || error("Unsupported config device `$(device)`. Use `cpu` or `gpu`.")
    input_path = resolve_config_path(config_string(raw, "paths", "input", joinpath("data", "snapshots")))
    output_root = resolve_config_path(config_string(raw, "paths", "output", "results"))
    input_format = lowercase(config_string(raw, "input", "format", config_string(raw, "paths", "input_format", "h5"; aliases = ["format"])))
    input_format == "athena" && (input_format = "athdf")
    input_format in ("h5", "athdf") || error("Unsupported input format `$(input_format)`. Use `h5` or `athdf`.")

    athena_metadata = lowercase(config_string(raw, "athena", "metadata", "auto"))
    athena_metadata in ("auto", "required", "manual") ||
        error("Unsupported athena.metadata `$(athena_metadata)`. Use `auto`, `required`, or `manual`.")
    athena_eos = lowercase(config_string(raw, "athena", "eos", "isothermal"))
    athena_eos in ("auto", "isothermal", "adiabatic") ||
        error("Unsupported athena.eos `$(athena_eos)`. Use `auto`, `isothermal`, or `adiabatic`.")
    athena_table = config_table(raw, "athena")
    athena_grid = get(athena_table, "grid", Dict{String,Any}())
    athena_grid isa AbstractDict || error("Expected `[athena.grid]` to be a TOML table")

    return AnalysisConfig(;
        input_path = input_path,
        output_root = output_root,
        input_format = input_format,
        athena_metadata = athena_metadata,
        athena_eos = athena_eos,
        athena_magnetic = config_bool(raw, "athena", "magnetic", true),
        athena_gravity = config_bool(raw, "athena", "gravity", false),
        athena_output_path = resolve_config_path(config_string(raw, "athena", "converted_output", joinpath(output_root, "converted_h5"); aliases = ["output", "h5_output"])),
        athena_nx = optional_config_int(get(athena_grid, "nx", nothing), "athena.grid.nx"),
        athena_ny = optional_config_int(get(athena_grid, "ny", nothing), "athena.grid.ny"),
        athena_nz = optional_config_int(get(athena_grid, "nz", nothing), "athena.grid.nz"),
        athena_overwrite = config_bool(raw, "athena", "overwrite", false),
        run_analysis = config_bool(raw, "run", "analysis", true; aliases = ["run_analysis"]),
        write_h5 = config_bool(raw, "run", "h5_output", false; aliases = ["write_h5"]),
        device = device,
        export_fluctuation_only = config_bool(raw, "export", "fluctuation_only", false),
        export_include_mean_velocity = config_bool(raw, "export", "include_mean_velocity", false),
        export_float64 = config_bool(raw, "export", "float64", false),
        L = config_float(raw, "physical", "box_size", 2π),
        cₛ = config_float(raw, "physical", "sound_speed", sqrt(2.0)),
        kf = config_float(raw, "physical", "forcing_scale", 2.0),
        forcing_power = config_float(raw, "physical", "forcing_power", 8.0e3),
        ν = config_float(raw, "physical", "viscosity", 1.0e-2),
        η = config_float(raw, "physical", "resistivity", 1.0e-2),
        t_start_fraction = config_float(raw, "analysis", "late_time_fraction", 0.75),
        k_fit_min = config_float(raw, "analysis", "fit_k_min", 4.0),
        k_fit_max = config_float(raw, "analysis", "fit_k_max", 20.0),
        k_plot_max = config_float(raw, "analysis", "plot_k_max", 40.0),
    )
end

function option_value(args, name, default)
    idx = findfirst(==(name), args)
    idx === nothing && return default
    idx < length(args) || error("Missing value after $(name)")
    return args[idx + 1]
end

has_option(args, name) = any(==(name), args)

function positional_args(args; options_with_values = Set(["--config"]), flag_options = Set{String}())
    out = String[]
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in options_with_values
            i < length(args) || error("Missing value after $(arg)")
            i += 2
        elseif arg in flag_options
            i += 1
        elseif startswith(arg, "--")
            error("Unknown option: $(arg)")
        else
            push!(out, arg)
            i += 1
        end
    end
    return out
end

function list_snapshot_paths(root::String = input_root())
    source = abspath(normpath(root))
    if isfile(source)
        endswith(lowercase(source), ".h5") || return String[]
        return [source]
    end
    isdir(source) || return String[]
    files = filter(path -> endswith(lowercase(path), ".h5"), readdir(source; join = true))
    sort!(files)
    return files
end

function read_snapshot_time(path::String)
    return h5open(path, "r") do file
        return haskey(file, "time") ? Float64(read(file, "time")) : NaN
    end
end

function snapshot_times(paths)
    return [read_snapshot_time(path) for path in paths]
end

function default_analysis_start(times, cfg::AnalysisConfig)
    finite_times = filter(isfinite, times)
    isempty(finite_times) && return -Inf
    tmin, tmax = extrema(finite_times)
    return tmin + cfg.t_start_fraction * (tmax - tmin)
end

function read_snapshot(path::String)
    return h5open(path, "r") do file
        required = [
            "gas_density",
            "i_velocity",
            "j_velocity",
            "k_velocity",
            "i_mag_field",
            "j_mag_field",
            "k_mag_field",
        ]
        missing = filter(name -> !haskey(file, name), required)
        isempty(missing) || error("Missing HDF5 datasets in $(path): $(join(missing, ", "))")

        ρ = read(file, "gas_density")
        ux = read(file, "i_velocity")
        uy = read(file, "j_velocity")
        uz = read(file, "k_velocity")
        bx = read(file, "i_mag_field")
        by = read(file, "j_mag_field")
        bz = read(file, "k_mag_field")
        time = haskey(file, "time") ? Float64(read(file, "time")) : NaN

        shape = size(ρ)
        all(size(arr) == shape for arr in (ux, uy, uz, bx, by, bz)) ||
            error("Primitive HDF5 fields do not share one shape in $(path)")
        length(shape) == 3 || error("Expected 3D primitive fields in $(path), got shape $(shape)")
        shape[1] == shape[2] == shape[3] ||
            error("Only cubic snapshots are supported, got shape $(shape) in $(path)")

        return (time = time, ρ = ρ, ux = ux, uy = uy, uz = uz, bx = bx, by = by, bz = bz)
    end
end

function metadata_for_snapshot(snapshot, cfg::AnalysisConfig)
    return CaseMetadata(;
        nx = size(snapshot.ux, 1),
        L = cfg.L,
        cₛ = cfg.cₛ,
        kf = cfg.kf,
        forcing_power = cfg.forcing_power,
        ν = cfg.ν,
        η = cfg.η,
    )
end

function push_snapshot_energy!(history::EnergyHistory, snapshot)
    ρ = Float64.(snapshot.ρ)
    ux = Float64.(snapshot.ux)
    uy = Float64.(snapshot.uy)
    uz = Float64.(snapshot.uz)
    bx = Float64.(snapshot.bx)
    by = Float64.(snapshot.by)
    bz = Float64.(snapshot.bz)

    rho_mean = mean(ρ)
    bmx, bmy, bmz = mean(bx), mean(by), mean(bz)
    kinetic = 0.5 * mean(ρ .* (ux .^ 2 .+ uy .^ 2 .+ uz .^ 2))
    magnetic_total = 0.5 * mean(bx .^ 2 .+ by .^ 2 .+ bz .^ 2)
    magnetic_fluct = 0.5 * mean(
        (bx .- bmx) .^ 2 .+
        (by .- bmy) .^ 2 .+
        (bz .- bmz) .^ 2
    )

    push!(history.times, snapshot.time)
    push!(history.rho_mean, rho_mean)
    push!(history.kinetic, kinetic)
    push!(history.magnetic_total, magnetic_total)
    push!(history.magnetic_fluct, magnetic_fluct)
    push!(history.total_resolved, kinetic + magnetic_total)
    push!(history.fluct_total, kinetic + magnetic_fluct)
    push!(history.B0mag, norm((bmx, bmy, bmz)))
    return history
end

function write_energy_csv(path::String, history::EnergyHistory)
    open(path, "w") do io
        println(io, "time,rho_mean,kinetic,magnetic_total,magnetic_fluct,total_resolved,fluct_total,B0mag")
        for i in eachindex(history.times)
            println(io, join((
                history.times[i],
                history.rho_mean[i],
                history.kinetic[i],
                history.magnetic_total[i],
                history.magnetic_fluct[i],
                history.total_resolved[i],
                history.fluct_total[i],
                history.B0mag[i],
            ), ","))
        end
    end
    return path
end

function window_energy_stats(history::EnergyHistory, t0)
    sel = findall(t -> t >= t0, history.times)
    isempty(sel) && return nothing
    energies = history.fluct_total[sel]
    mean_total = mean(energies)
    mean_total > 0 || return nothing
    return (
        count = length(sel),
        t_start = history.times[sel[1]],
        t_end = history.times[sel[end]],
        total_mean = mean_total,
        kinetic_mean = mean(history.kinetic[sel]),
        magnetic_mean = mean(history.magnetic_fluct[sel]),
        band = (maximum(energies) - minimum(energies)) / mean_total,
        signed_change = (energies[end] - energies[1]) / mean_total,
    )
end

function characteristic_times(history::EnergyHistory, meta::CaseMetadata; t_start::Float64)
    sel = findall(t -> t >= t_start, history.times)
    isempty(sel) && return nothing
    rho_mean = mean(history.rho_mean[sel])
    kinetic_mean = mean(history.kinetic[sel])
    magnetic_total_mean = mean(history.magnetic_total[sel])
    magnetic_fluct_mean = mean(history.magnetic_fluct[sel])
    B0mag = mean(history.B0mag[sel])
    u_rms = (kinetic_mean > 0 && rho_mean > 0) ? sqrt(2 * kinetic_mean / rho_mean) : 0.0
    B_rms_total = magnetic_total_mean > 0 ? sqrt(2 * magnetic_total_mean) : 0.0
    B_rms_fluct = magnetic_fluct_mean > 0 ? sqrt(2 * magnetic_fluct_mean) : 0.0
    τA_B0 = B0mag > 0 ? meta.L / B0mag : Inf
    l_f = meta.kf > 0 ? meta.L / meta.kf : Inf
    τeddy = (u_rms > 0 && isfinite(l_f)) ? l_f / u_rms : Inf
    final_time = history.times[end]
    return (
        t_start = history.times[sel[1]],
        t_end = final_time,
        rho_mean = rho_mean,
        kinetic_mean = kinetic_mean,
        u_rms = u_rms,
        Mₛ = meta.cₛ > 0 ? u_rms / meta.cₛ : Inf,
        B0mag = B0mag,
        B_rms_total = B_rms_total,
        B_rms_fluct = B_rms_fluct,
        τA_B0 = τA_B0,
        l_f = l_f,
        τeddy = τeddy,
        β_B0 = B0mag > 0 ? 2 * rho_mean * meta.cₛ^2 / B0mag^2 : Inf,
        β_rms = B_rms_total > 0 ? 2 * rho_mean * meta.cₛ^2 / B_rms_total^2 : Inf,
        β_fluct = B_rms_fluct > 0 ? 2 * rho_mean * meta.cₛ^2 / B_rms_fluct^2 : Inf,
        final_over_τA_B0 = isfinite(τA_B0) ? final_time / τA_B0 : Inf,
        final_over_τeddy = isfinite(τeddy) ? final_time / τeddy : Inf,
    )
end

function spacing_stats(times)
    length(times) >= 2 || return nothing
    dt = diff(times)
    return (mean = mean(dt), median = median(dt), min = minimum(dt), max = maximum(dt))
end

@inline dot3(ax, ay, az, bx, by, bz) = ax * bx + ay * by + az * bz
@inline norm3(ax, ay, az) = sqrt(ax * ax + ay * ay + az * az)

@inline function cross3(ax, ay, az, bx, by, bz)
    return (ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)
end

function normalize3(ax, ay, az; tol = 1.0e-12)
    mag = norm3(ax, ay, az)
    mag <= tol && return (0.0, 0.0, 0.0)
    return (ax / mag, ay / mag, az / mag)
end

function choose_perp_axes(b0hat; tol = 1.0e-12)
    ref = abs(b0hat[1]) < 0.9 ? (1.0, 0.0, 0.0) : (0.0, 1.0, 0.0)
    e1 = normalize3(cross3(b0hat[1], b0hat[2], b0hat[3], ref[1], ref[2], ref[3])...; tol = tol)
    e2 = normalize3(cross3(e1[1], e1[2], e1[3], b0hat[1], b0hat[2], b0hat[3])...; tol = tol)
    return e1, e2
end

@inline project_complex(cx, cy, cz, ex, ey, ez) = cx * ex + cy * ey + cz * ez

@inline function wave_number_x(i::Int, nx::Int, L::Float64)
    return (i - 1) * (2π / L)
end

@inline function wave_number_wrapped(i::Int, n::Int, L::Float64)
    m = i - 1
    m > div(n, 2) && (m -= n)
    return m * (2π / L)
end

function mode_basis(kx, ky, kz, b0hat, α, VA, a; tol = 1.0e-12)
    k2 = kx^2 + ky^2 + kz^2
    k2 <= tol && return nothing

    b1, b2, b3 = b0hat
    kabs = sqrt(k2)
    kpar = dot3(kx, ky, kz, b1, b2, b3)
    kpar_abs = abs(kpar)
    kpx = kx - kpar * b1
    kpy = ky - kpar * b2
    kpz = kz - kpar * b3
    kperp = norm3(kpx, kpy, kpz)

    if kperp <= tol
        ξS, ξA = choose_perp_axes(b0hat; tol = tol)
        return (
            ξA = ξA,
            ξS = ξS,
            ξF = b0hat,
            cA = VA,
            cS = min(a, VA),
            cF = max(a, VA),
            khat = normalize3(kx, ky, kz),
        )
    end

    epar = b0hat
    eperp = normalize3(kpx, kpy, kpz)
    ξA = normalize3(cross3(eperp[1], eperp[2], eperp[3], epar[1], epar[2], epar[3])...; tol = tol)

    cosθ = kpar_abs / kabs
    D = sqrt(max((1 + α)^2 - 4 * α * cosθ^2, 0.0))
    s_par = (-1 + α - D) * kpar_abs
    s_perp = (1 + α - D) * kperp
    f_par = (-1 + α + D) * kpar_abs
    f_perp = (1 + α + D) * kperp

    ξS = normalize3(
        s_par * epar[1] + s_perp * eperp[1],
        s_par * epar[2] + s_perp * eperp[2],
        s_par * epar[3] + s_perp * eperp[3];
        tol = tol,
    )
    ξF = normalize3(
        f_par * epar[1] + f_perp * eperp[1],
        f_par * epar[2] + f_perp * eperp[2],
        f_par * epar[3] + f_perp * eperp[3];
        tol = tol,
    )

    return (
        ξA = ξA,
        ξS = ξS,
        ξF = ξF,
        cA = VA * cosθ,
        cS = sqrt(max(0.5 * VA^2 * ((1 + α) - D), 0.0)),
        cF = sqrt(max(0.5 * VA^2 * ((1 + α) + D), 0.0)),
        khat = normalize3(kx, ky, kz),
    )
end

function zero_hat_like(arr)
    out = similar(arr)
    fill!(out, zero(eltype(arr)))
    return out
end

function snapshot_fourier_state(snapshot, meta::CaseMetadata)
    ρ = Float64.(snapshot.ρ)
    ux = Float64.(snapshot.ux)
    uy = Float64.(snapshot.uy)
    uz = Float64.(snapshot.uz)
    bx = Float64.(snapshot.bx)
    by = Float64.(snapshot.by)
    bz = Float64.(snapshot.bz)
    nx, ny, nz = size(ux)

    rho_mean = mean(ρ)
    umx, umy, umz = mean(ux), mean(uy), mean(uz)
    bmx, bmy, bmz = mean(bx), mean(by), mean(bz)
    B0mag = norm((bmx, bmy, bmz))
    B0mag > 0 || error("Mode decomposition requires a non-zero mean magnetic field")
    b0hat = (bmx / B0mag, bmy / B0mag, bmz / B0mag)
    VA = B0mag / sqrt(rho_mean)

    return (
        ρ = ρ,
        ux = ux,
        uy = uy,
        uz = uz,
        bx = bx,
        by = by,
        bz = bz,
        nx = nx,
        ny = ny,
        nz = nz,
        rho_mean = rho_mean,
        velocity_mean = (umx, umy, umz),
        B0 = (bmx, bmy, bmz),
        B0mag = B0mag,
        b0hat = b0hat,
        VA = VA,
        α = meta.cₛ^2 / VA^2,
        uxh = rfft(ux .- umx),
        uyh = rfft(uy .- umy),
        uzh = rfft(uz .- umz),
        bxh = rfft(bx .- bmx),
        byh = rfft(by .- bmy),
        bzh = rfft(bz .- bmz),
    )
end

function decompose_snapshot_mode_hats(snapshot, meta::CaseMetadata)
    state = snapshot_fourier_state(snapshot, meta)
    uxh, uyh, uzh = state.uxh, state.uyh, state.uzh
    bxh, byh, bzh = state.bxh, state.byh, state.bzh

    uA1h = zero_hat_like(uxh); uA2h = zero_hat_like(uxh); uA3h = zero_hat_like(uxh)
    uS1h = zero_hat_like(uxh); uS2h = zero_hat_like(uxh); uS3h = zero_hat_like(uxh)
    uF1h = zero_hat_like(uxh); uF2h = zero_hat_like(uxh); uF3h = zero_hat_like(uxh)
    bA1h = zero_hat_like(bxh); bA2h = zero_hat_like(bxh); bA3h = zero_hat_like(bxh)
    bS1h = zero_hat_like(bxh); bS2h = zero_hat_like(bxh); bS3h = zero_hat_like(bxh)
    bF1h = zero_hat_like(bxh); bF2h = zero_hat_like(bxh); bF3h = zero_hat_like(bxh)
    rhoAh = zero_hat_like(uxh)
    rhoSh = zero_hat_like(uxh)
    rhoFh = zero_hat_like(uxh)

    for i in axes(uxh, 1), j in axes(uxh, 2), k in axes(uxh, 3)
        kx = wave_number_x(i, state.nx, meta.L)
        ky = wave_number_wrapped(j, state.ny, meta.L)
        kz = wave_number_wrapped(k, state.nz, meta.L)
        basis = mode_basis(kx, ky, kz, state.b0hat, state.α, state.VA, meta.cₛ)
        basis === nothing && continue

        ξA, ξS, ξF = basis.ξA, basis.ξS, basis.ξF
        aA = project_complex(uxh[i, j, k], uyh[i, j, k], uzh[i, j, k], ξA[1], ξA[2], ξA[3])
        aS = project_complex(uxh[i, j, k], uyh[i, j, k], uzh[i, j, k], ξS[1], ξS[2], ξS[3])
        aF = project_complex(uxh[i, j, k], uyh[i, j, k], uzh[i, j, k], ξF[1], ξF[2], ξF[3])

        uA1h[i, j, k] = aA * ξA[1]; uA2h[i, j, k] = aA * ξA[2]; uA3h[i, j, k] = aA * ξA[3]
        uS1h[i, j, k] = aS * ξS[1]; uS2h[i, j, k] = aS * ξS[2]; uS3h[i, j, k] = aS * ξS[3]
        uF1h[i, j, k] = aF * ξF[1]; uF2h[i, j, k] = aF * ξF[2]; uF3h[i, j, k] = aF * ξF[3]

        aBA = project_complex(bxh[i, j, k], byh[i, j, k], bzh[i, j, k], ξA[1], ξA[2], ξA[3])
        bA1h[i, j, k] = aBA * ξA[1]; bA2h[i, j, k] = aBA * ξA[2]; bA3h[i, j, k] = aBA * ξA[3]

        khat = basis.khat
        tmpS = cross3(state.b0hat[1], state.b0hat[2], state.b0hat[3], ξS[1], ξS[2], ξS[3])
        tmpF = cross3(state.b0hat[1], state.b0hat[2], state.b0hat[3], ξF[1], ξF[2], ξF[3])
        bdirS = cross3(khat[1], khat[2], khat[3], tmpS[1], tmpS[2], tmpS[3])
        bdirF = cross3(khat[1], khat[2], khat[3], tmpF[1], tmpF[2], tmpF[3])
        sscale = basis.cS > 0 ? state.B0mag / basis.cS : 0.0
        fscale = basis.cF > 0 ? state.B0mag / basis.cF : 0.0

        bS1h[i, j, k] = sscale * aS * bdirS[1]; bS2h[i, j, k] = sscale * aS * bdirS[2]; bS3h[i, j, k] = sscale * aS * bdirS[3]
        bF1h[i, j, k] = fscale * aF * bdirF[1]; bF2h[i, j, k] = fscale * aF * bdirF[2]; bF3h[i, j, k] = fscale * aF * bdirF[3]
        rhoSh[i, j, k] = basis.cS > 0 ? (state.rho_mean / basis.cS) * aS * dot3(khat[1], khat[2], khat[3], ξS[1], ξS[2], ξS[3]) : zero(aS)
        rhoFh[i, j, k] = basis.cF > 0 ? (state.rho_mean / basis.cF) * aF * dot3(khat[1], khat[2], khat[3], ξF[1], ξF[2], ξF[3]) : zero(aF)
    end

    return (
        state = state,
        velocity = (alfven = (uA1h, uA2h, uA3h), slow = (uS1h, uS2h, uS3h), fast = (uF1h, uF2h, uF3h)),
        magnetic_fluct = (alfven = (bA1h, bA2h, bA3h), slow = (bS1h, bS2h, bS3h), fast = (bF1h, bF2h, bF3h)),
        density_fluct = (alfven = rhoAh, slow = rhoSh, fast = rhoFh),
    )
end

inverse_scalar_field(h, nx::Int) = irfft(h, nx)
inverse_vector_field(h, nx::Int) = (irfft(h[1], nx), irfft(h[2], nx), irfft(h[3], nx))

function field_diagnostics(state, snapshot, meta)
    kinetic = 0.5 * mean(state.ρ .* (state.ux .^ 2 .+ state.uy .^ 2 .+ state.uz .^ 2))
    u_rms = kinetic > 0 ? sqrt(2 * kinetic / state.rho_mean) : 0.0
    return (
        rho_mean = state.rho_mean,
        velocity_mean = state.velocity_mean,
        B0 = state.B0,
        B0mag = state.B0mag,
        VA = state.VA,
        alpha = state.α,
        u_rms = u_rms,
        Mₛ = u_rms / meta.cₛ,
        beta = 2 * state.rho_mean * meta.cₛ^2 / state.B0mag^2,
        time = snapshot.time,
    )
end

function decompose_snapshot_mode_fields(snapshot, meta::CaseMetadata)
    hats = decompose_snapshot_mode_hats(snapshot, meta)
    nx = hats.state.nx
    diagnostics = field_diagnostics(hats.state, snapshot, meta)
    return merge(diagnostics, (
        velocity = (
            alfven = inverse_vector_field(hats.velocity.alfven, nx),
            slow = inverse_vector_field(hats.velocity.slow, nx),
            fast = inverse_vector_field(hats.velocity.fast, nx),
        ),
        magnetic_fluct = (
            alfven = inverse_vector_field(hats.magnetic_fluct.alfven, nx),
            slow = inverse_vector_field(hats.magnetic_fluct.slow, nx),
            fast = inverse_vector_field(hats.magnetic_fluct.fast, nx),
        ),
        density_fluct = (
            alfven = inverse_scalar_field(hats.density_fluct.alfven, nx),
            slow = inverse_scalar_field(hats.density_fluct.slow, nx),
            fast = inverse_scalar_field(hats.density_fluct.fast, nx),
        ),
    ))
end

function component_kmax(nx::Int, L::Float64)
    return (nx / 2) * (2π / L)
end

function mode_bin_limits(meta::CaseMetadata)
    kmax = component_kmax(meta.nx, meta.L)
    return (
        shell = ceil(Int, sqrt(3) * kmax),
        perp = ceil(Int, sqrt(2) * kmax),
        par = ceil(Int, kmax),
    )
end

function symmetry_weight(i, nx)
    nyquist_index = iseven(nx) ? div(nx, 2) + 1 : -1
    return (i == 1 || i == nyquist_index) ? 1.0 : 2.0
end

function add_bin!(acc, bin, value)
    0 <= bin <= length(acc) - 1 || return
    acc[bin + 1] += value
end

function raw_half_shell_spectrum(a; L::Float64)
    nx, ny, nz = size(a)
    ah = rfft(Float64.(a))
    shell = zeros(Float64, ceil(Int, sqrt(3) * component_kmax(nx, L)) + 1)
    for i in axes(ah, 1), j in axes(ah, 2), k in axes(ah, 3)
        kx = wave_number_x(i, nx, L)
        ky = wave_number_wrapped(j, ny, L)
        kz = wave_number_wrapped(k, nz, L)
        add_bin!(shell, round(Int, sqrt(kx^2 + ky^2 + kz^2)), abs2(ah[i, j, k]))
    end
    return shell
end

function pad_to_length(v::AbstractVector{<:Real}, n::Int)
    out = zeros(Float64, n)
    out[1:min(length(v), n)] .= Float64.(v[1:min(length(v), n)])
    return out
end

function vector_shell_spectrum(ax, ay, az; L::Float64)
    p1 = raw_half_shell_spectrum(ax; L = L)
    p2 = raw_half_shell_spectrum(ay; L = L)
    p3 = raw_half_shell_spectrum(az; L = L)
    n = maximum((length(p1), length(p2), length(p3)))
    spectrum = 0.5 .* (pad_to_length(p1, n) .+ pad_to_length(p2, n) .+ pad_to_length(p3, n))
    return collect(0.0:(n - 1)), spectrum
end

function decompose_snapshot_modes(snapshot, meta::CaseMetadata)
    fields = decompose_snapshot_mode_fields(snapshot, meta)
    k, vA = vector_shell_spectrum(fields.velocity.alfven...; L = meta.L)
    _, vS = vector_shell_spectrum(fields.velocity.slow...; L = meta.L)
    _, vF = vector_shell_spectrum(fields.velocity.fast...; L = meta.L)
    _, bA = vector_shell_spectrum(fields.magnetic_fluct.alfven...; L = meta.L)
    _, bS = vector_shell_spectrum(fields.magnetic_fluct.slow...; L = meta.L)
    _, bF = vector_shell_spectrum(fields.magnetic_fluct.fast...; L = meta.L)
    return merge(fields, (k = k, v_alfven = vA, b_alfven = bA, v_slow = vS, b_slow = bS, v_fast = vF, b_fast = bF))
end

new_mode_acc(n) = Dict(sym => zeros(Float64, n + 1) for sym in MODE_FIELDS)

function add_mode_acc!(dest, src)
    for sym in MODE_FIELDS
        dest[sym] .+= src[sym]
    end
    return dest
end

function avg_mode_acc(acc, count)
    count > 0 || error("No mode spectra accumulated")
    return Dict(sym => acc[sym] ./ count for sym in MODE_FIELDS)
end

function direct_mode_spectra(snapshot, meta::CaseMetadata)
    state = snapshot_fourier_state(snapshot, meta)
    limits = mode_bin_limits(meta)
    shell = new_mode_acc(limits.shell)
    perp = new_mode_acc(limits.perp)
    par = new_mode_acc(limits.par)
    undecomposed = Dict(:kinetic => zeros(limits.shell + 1), :magnetic_fluct => zeros(limits.shell + 1))

    for i in axes(state.uxh, 1), j in axes(state.uxh, 2), k in axes(state.uxh, 3)
        kx = wave_number_x(i, state.nx, meta.L)
        ky = wave_number_wrapped(j, state.ny, meta.L)
        kz = wave_number_wrapped(k, state.nz, meta.L)
        basis = mode_basis(kx, ky, kz, state.b0hat, state.α, state.VA, meta.cₛ)
        basis === nothing && continue

        ξA, ξS, ξF = basis.ξA, basis.ξS, basis.ξF
        khat = basis.khat
        kpar_signed = dot3(kx, ky, kz, state.b0hat[1], state.b0hat[2], state.b0hat[3])
        kpar_val = abs(kpar_signed)
        kperp_vec = (
            kx - kpar_signed * state.b0hat[1],
            ky - kpar_signed * state.b0hat[2],
            kz - kpar_signed * state.b0hat[3],
        )
        bins = (
            round(Int, sqrt(kx^2 + ky^2 + kz^2)),
            round(Int, norm3(kperp_vec[1], kperp_vec[2], kperp_vec[3])),
            round(Int, kpar_val),
        )
        w = symmetry_weight(i, state.nx)

        uxv, uyv, uzv = state.uxh[i, j, k], state.uyh[i, j, k], state.uzh[i, j, k]
        bxv, byv, bzv = state.bxh[i, j, k], state.byh[i, j, k], state.bzh[i, j, k]
        aA = project_complex(uxv, uyv, uzv, ξA[1], ξA[2], ξA[3])
        aS = project_complex(uxv, uyv, uzv, ξS[1], ξS[2], ξS[3])
        aF = project_complex(uxv, uyv, uzv, ξF[1], ξF[2], ξF[3])
        aBA = project_complex(bxv, byv, bzv, ξA[1], ξA[2], ξA[3])
        tmpS = cross3(state.b0hat[1], state.b0hat[2], state.b0hat[3], ξS[1], ξS[2], ξS[3])
        tmpF = cross3(state.b0hat[1], state.b0hat[2], state.b0hat[3], ξF[1], ξF[2], ξF[3])
        bdirS = cross3(khat[1], khat[2], khat[3], tmpS[1], tmpS[2], tmpS[3])
        bdirF = cross3(khat[1], khat[2], khat[3], tmpF[1], tmpF[2], tmpF[3])
        sscale = basis.cS > 0 ? state.B0mag / basis.cS : 0.0
        fscale = basis.cF > 0 ? state.B0mag / basis.cF : 0.0
        rhoS = basis.cS > 0 ? (state.rho_mean / basis.cS) * aS * dot3(khat[1], khat[2], khat[3], ξS[1], ξS[2], ξS[3]) : zero(aS)
        rhoF = basis.cF > 0 ? (state.rho_mean / basis.cF) * aF * dot3(khat[1], khat[2], khat[3], ξF[1], ξF[2], ξF[3]) : zero(aF)

        values = (
            0.5 * w * abs2(aA),
            0.5 * w * abs2(aBA),
            0.5 * w * abs2(aS),
            0.5 * w * (abs2(sscale * aS * bdirS[1]) + abs2(sscale * aS * bdirS[2]) + abs2(sscale * aS * bdirS[3])),
            w * abs2(rhoS),
            0.5 * w * abs2(aF),
            0.5 * w * (abs2(fscale * aF * bdirF[1]) + abs2(fscale * aF * bdirF[2]) + abs2(fscale * aF * bdirF[3])),
            w * abs2(rhoF),
        )
        for (sym, value) in zip(MODE_FIELDS, values)
            add_bin!(shell[sym], bins[1], value)
            add_bin!(perp[sym], bins[2], value)
            add_bin!(par[sym], bins[3], value)
        end
        add_bin!(undecomposed[:kinetic], bins[1], 0.5 * w * (abs2(uxv) + abs2(uyv) + abs2(uzv)))
        add_bin!(undecomposed[:magnetic_fluct], bins[1], 0.5 * w * (abs2(bxv) + abs2(byv) + abs2(bzv)))
    end

    diagnostics = field_diagnostics(state, snapshot, meta)
    return merge(diagnostics, (shell = shell, perp = perp, par = par, undecomposed = undecomposed))
end

function write_dict_spectra_csv(path, k, spectra)
    open(path, "w") do io
        println(io, "k,v_alfven,b_alfven,v_slow,b_slow,rho_slow,v_fast,b_fast,rho_fast")
        for i in eachindex(k)
            println(io, join((k[i], (spectra[sym][i] for sym in MODE_FIELDS)...), ","))
        end
    end
    return path
end

function write_undecomposed_spectra_csv(path, k, spectra)
    open(path, "w") do io
        println(io, "k,kinetic_spectrum,magnetic_fluct_spectrum")
        for i in eachindex(k)
            println(io, "$(k[i]),$(spectra[:kinetic][i]),$(spectra[:magnetic_fluct][i])")
        end
    end
    return path
end

function read_direct_shell_csv(path::String)
    spectra = Dict(sym => Float64[] for sym in MODE_FIELDS)
    k = Int[]
    open(path, "r") do io
        header = readline(io)
        expected = "k,v_alfven,b_alfven,v_slow,b_slow,rho_slow,v_fast,b_fast,rho_fast"
        header == expected || error("Unexpected direct-shell header in $(path): $(header)")
        for line in eachline(io)
            isempty(strip(line)) && continue
            cols = split(line, ",")
            length(cols) == 9 || error("Expected 9 columns in $(path), got $(length(cols))")
            push!(k, parse(Int, cols[1]))
            for (sym, idx) in zip(MODE_FIELDS, 2:9)
                push!(spectra[sym], parse(Float64, cols[idx]))
            end
        end
    end
    return (k = k, spectra = spectra)
end

function read_spectra_csv(path::String)
    k = Float64[]
    kinetic = Float64[]
    magnetic = Float64[]
    open(path, "r") do io
        header = readline(io)
        header == "k,kinetic_spectrum,magnetic_fluct_spectrum" ||
            error("Unexpected spectra CSV header in $(path): $(header)")
        for line in eachline(io)
            isempty(strip(line)) && continue
            cols = split(line, ",")
            length(cols) == 3 || error("Expected 3 columns in $(path), got $(length(cols))")
            push!(k, parse(Float64, cols[1]))
            push!(kinetic, parse(Float64, cols[2]))
            push!(magnetic, parse(Float64, cols[3]))
        end
    end
    return (k = k, kinetic = kinetic, magnetic_fluct = magnetic)
end

function add_mode_spectrum!(acc::ModeSpectrumAccumulator, spectra)
    if isempty(acc.k)
        acc.k = copy(spectra.k)
        acc.v_alfven = copy(spectra.v_alfven)
        acc.b_alfven = copy(spectra.b_alfven)
        acc.v_slow = copy(spectra.v_slow)
        acc.b_slow = copy(spectra.b_slow)
        acc.v_fast = copy(spectra.v_fast)
        acc.b_fast = copy(spectra.b_fast)
    else
        n = maximum((length(acc.k), length(spectra.k)))
        acc.k = pad_to_length(acc.k, n)
        acc.k[1:length(spectra.k)] .= spectra.k
        for sym in (:v_alfven, :b_alfven, :v_slow, :b_slow, :v_fast, :b_fast)
            setfield!(acc, sym, pad_to_length(getfield(acc, sym), n) .+ pad_to_length(getproperty(spectra, sym), n))
        end
    end
    acc.count += 1
    return acc
end

function averaged_mode_spectra(acc::ModeSpectrumAccumulator)
    acc.count > 0 || error("No mode spectra accumulated")
    return (
        k = acc.k,
        v_alfven = acc.v_alfven ./ acc.count,
        b_alfven = acc.b_alfven ./ acc.count,
        v_slow = acc.v_slow ./ acc.count,
        b_slow = acc.b_slow ./ acc.count,
        v_fast = acc.v_fast ./ acc.count,
        b_fast = acc.b_fast ./ acc.count,
    )
end

function write_mode_spectra_csv(path::String, spectra)
    open(path, "w") do io
        println(io, "k,v_alfven,b_alfven,v_slow,b_slow,v_fast,b_fast")
        for i in eachindex(spectra.k)
            println(io, "$(spectra.k[i]),$(spectra.v_alfven[i]),$(spectra.b_alfven[i]),$(spectra.v_slow[i]),$(spectra.b_slow[i]),$(spectra.v_fast[i]),$(spectra.b_fast[i])")
        end
    end
    return path
end

function fit_log_slope(k::AbstractVector, e::AbstractVector; kmin::Float64 = 4.0, kmax::Float64 = 20.0)
    sel = findall(i -> k[i] >= kmin && k[i] <= kmax && k[i] > 0 && e[i] > 0, eachindex(k))
    length(sel) >= 3 || return nothing
    x = log10.(Float64.(k[sel]))
    y = log10.(Float64.(e[sel]))
    x̄, ȳ = mean(x), mean(y)
    slope = sum((x .- x̄) .* (y .- ȳ)) / sum((x .- x̄) .^ 2)
    intercept = ȳ - slope * x̄
    ss_tot = sum((y .- ȳ) .^ 2)
    ss_res = sum((y .- (intercept .+ slope .* x)) .^ 2)
    return (slope = slope, intercept = intercept, r2 = ss_tot > 0 ? 1 - ss_res / ss_tot : 1.0, n = length(sel))
end

function ref_curve(k, e, slope; anchor_k = 8.0)
    positive = findall(i -> k[i] > 0 && e[i] > 0, eachindex(k))
    isempty(positive) && return nothing
    idx = positive[argmin(abs.(Float64.(k[positive]) .- anchor_k))]
    scale = e[idx] / (k[idx]^slope)
    return scale .* (Float64.(k) .^ slope)
end

function mask_to_plot(k, vals, xcut)
    return findall(i -> k[i] > 0 && k[i] <= xcut && vals[i] > 0, eachindex(k))
end
