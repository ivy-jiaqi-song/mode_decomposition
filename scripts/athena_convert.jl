Base.@kwdef struct AthenaDatasetLayout
    kind::Symbol
    block_size::NTuple{3,Int}
    nblocks::Int
    nvars::Int
end

function list_athdf_paths(root::String)
    source = abspath(normpath(root))
    if isfile(source)
        endswith(lowercase(source), ".athdf") || return String[]
        return [source]
    end
    isdir(source) || return String[]
    files = filter(path -> endswith(lowercase(path), ".athdf"), readdir(source; join = true))
    sort!(files)
    return files
end

function attr_value(obj, name::String)
    a = attrs(obj)
    haskey(a, name) || return nothing
    raw = a[name]
    try
        return read(raw)
    catch
        return raw
    end
end

function first_attr_value(obj, names)
    for name in names
        value = attr_value(obj, name)
        value === nothing || return value
    end
    return nothing
end

function attr_string_vector(value)
    value === nothing && return String[]
    if value isa AbstractString
        return [String(strip(value))]
    elseif value isa AbstractVector || value isa Tuple
        return [String(strip(String(item))) for item in vec(collect(value))]
    end
    return [String(strip(String(value)))]
end

function attr_int_vector(value)
    value === nothing && return Int[]
    if value isa Number
        return [Int(value)]
    elseif value isa AbstractVector || value isa Tuple
        return [Int(item) for item in vec(collect(value))]
    end
    return Int[]
end

function logical_locations_3xn(raw)
    ndims(raw) == 2 || error("Expected Athena `LogicalLocations` to be a 2D dataset")
    loc = Int.(raw)
    if size(loc, 1) == 3
        return loc
    elseif size(loc, 2) == 3
        return permutedims(loc)
    end
    error("Expected Athena `LogicalLocations` shape to be 3 x nblocks or nblocks x 3, got $(size(raw))")
end

function infer_athena_layout(data, locations, dataset_name::String)
    ndims(data) == 5 || error("Expected Athena dataset `$(dataset_name)` to be 5D, got shape $(size(data))")
    nblocks = size(locations, 2)
    candidates = AthenaDatasetLayout[]

    if size(data, 4) == nblocks
        push!(candidates, AthenaDatasetLayout(
            kind = :legacy_xyz_block_var,
            block_size = (size(data, 1), size(data, 2), size(data, 3)),
            nblocks = nblocks,
            nvars = size(data, 5),
        ))
    end
    if size(data, 1) == nblocks
        push!(candidates, AthenaDatasetLayout(
            kind = :block_var_zyx,
            block_size = (size(data, 5), size(data, 4), size(data, 3)),
            nblocks = nblocks,
            nvars = size(data, 2),
        ))
    end
    if size(data, 2) == nblocks
        push!(candidates, AthenaDatasetLayout(
            kind = :var_block_zyx,
            block_size = (size(data, 5), size(data, 4), size(data, 3)),
            nblocks = nblocks,
            nvars = size(data, 1),
        ))
    end

    plausible = filter(c -> 1 <= c.nvars <= 64 && all(>(0), c.block_size), candidates)
    isempty(plausible) && error("Could not infer Athena layout for `$(dataset_name)` with shape $(size(data)) and $(nblocks) mesh blocks")
    return plausible[1]
end

function athena_block_variable(data, layout::AthenaDatasetLayout, block_index::Int, variable_index::Int)
    1 <= variable_index <= layout.nvars || error("Variable index $(variable_index) is outside 1:$(layout.nvars)")
    if layout.kind == :legacy_xyz_block_var
        return data[:, :, :, block_index, variable_index]
    elseif layout.kind == :block_var_zyx
        return permutedims(data[block_index, variable_index, :, :, :], (3, 2, 1))
    elseif layout.kind == :var_block_zyx
        return permutedims(data[variable_index, block_index, :, :, :], (3, 2, 1))
    end
    error("Unsupported Athena dataset layout `$(layout.kind)`")
end

function derived_grid_size(layout::AthenaDatasetLayout, locations)
    return ntuple(dim -> (maximum(locations[dim, :]) + 1) * layout.block_size[dim], 3)
end

function root_grid_size(file)
    value = first_attr_value(file, ["RootGridSize", "root_grid_size"])
    ints = attr_int_vector(value)
    length(ints) >= 3 || return nothing
    return (ints[1], ints[2], ints[3])
end

function manual_grid_size(cfg::AnalysisConfig)
    values = (cfg.athena_nx, cfg.athena_ny, cfg.athena_nz)
    any(v -> v !== nothing, values) || return nothing
    all(v -> v !== nothing, values) ||
        error("Manual Athena grid requires all of athena.grid.nx, athena.grid.ny, and athena.grid.nz")
    return (values[1]::Int, values[2]::Int, values[3]::Int)
end

function resolve_athena_grid_size(file, cfg::AnalysisConfig, layout::AthenaDatasetLayout, locations)
    manual = manual_grid_size(cfg)
    if cfg.athena_metadata == "manual"
        manual === nothing && error("athena.metadata = \"manual\" requires [athena.grid] nx, ny, and nz")
        println("Using manual Athena grid from config: $(manual[1])x$(manual[2])x$(manual[3])")
        return manual
    end

    root = root_grid_size(file)
    derived = derived_grid_size(layout, locations)
    if root !== nothing && root != derived
        println("Athena RootGridSize $(root[1])x$(root[2])x$(root[3]) differs from mesh-block layout $(derived[1])x$(derived[2])x$(derived[3]); using mesh-block layout.")
    end
    if root !== nothing || derived !== nothing
        println("Athena metadata inferred grid: $(derived[1])x$(derived[2])x$(derived[3])")
        return derived
    end

    cfg.athena_metadata == "required" && error("Athena metadata is required but no grid metadata could be inferred")
    manual === nothing && error("Could not infer Athena grid size; configure [athena.grid] nx, ny, and nz")
    println("Using manual Athena grid from config: $(manual[1])x$(manual[2])x$(manual[3])")
    return manual
end

function variable_names_for_dataset(file, dataset_name::String, nvars::Int)
    names = attr_string_vector(first_attr_value(file, ["VariableNames", "variable_names"]))
    isempty(names) && return String[]

    dataset_names = attr_string_vector(first_attr_value(file, ["DatasetNames", "dataset_names"]))
    counts = attr_int_vector(first_attr_value(file, ["NumVariables", "num_variables"]))
    if !isempty(dataset_names) && !isempty(counts) && length(counts) == length(dataset_names)
        idx = findfirst(==(dataset_name), dataset_names)
        if idx !== nothing
            start = sum(counts[1:idx - 1]) + 1
            stop = start + counts[idx] - 1
            stop <= length(names) && return names[start:stop]
        end
    end

    length(names) == nvars && return names
    length(names) >= nvars && return names[1:nvars]
    return String[]
end

normalize_var_name(name::AbstractString) = lowercase(replace(String(strip(name)), r"[^A-Za-z0-9]" => ""))

function find_variable_index(names, candidates)
    normalized = normalize_var_name.(names)
    wanted = normalize_var_name.(candidates)
    for candidate in wanted
        idx = findfirst(==(candidate), normalized)
        idx === nothing || return idx
    end
    return nothing
end

function primitive_variable_indices(file, layout::AthenaDatasetLayout, cfg::AnalysisConfig)
    names = variable_names_for_dataset(file, "prim", layout.nvars)
    gravity = nothing
    if !isempty(names)
        density = find_variable_index(names, ["rho", "dens", "density", "d"])
        pressure = find_variable_index(names, ["press", "pressure", "pres", "p"])
        gravity = find_variable_index(names, ["gravpot", "gravpoten", "gravity", "phi", "g"])
        vx = find_variable_index(names, ["vel1", "v1", "vx", "iv", "xvelocity"])
        vy = find_variable_index(names, ["vel2", "v2", "vy", "jv", "yvelocity"])
        vz = find_variable_index(names, ["vel3", "v3", "vz", "kv", "zvelocity"])
        if density !== nothing && vx !== nothing && vy !== nothing && vz !== nothing
            return (density = density, pressure = pressure, gravity = gravity, vx = vx, vy = vy, vz = vz, names = names)
        end
    end

    eos = cfg.athena_eos
    eos == "auto" && (eos = layout.nvars >= 5 ? "adiabatic" : "isothermal")
    if eos == "adiabatic"
        layout.nvars >= 5 || error("Adiabatic Athena primitive data needs at least 5 variables")
        gravity = cfg.athena_gravity && layout.nvars > 5 ? layout.nvars : nothing
        return (density = 1, pressure = 2, gravity = gravity, vx = 3, vy = 4, vz = 5, names = names)
    end
    layout.nvars >= 4 || error("Isothermal Athena primitive data needs at least 4 variables")
    gravity = cfg.athena_gravity && layout.nvars > 4 ? layout.nvars : nothing
    return (density = 1, pressure = nothing, gravity = gravity, vx = 2, vy = 3, vz = 4, names = names)
end

function magnetic_variable_indices(file, prim_layout::AthenaDatasetLayout)
    if haskey(file, "B")
        bdata = read(file, "B")
        blocations = logical_locations_3xn(read(file, "LogicalLocations"))
        blayout = infer_athena_layout(bdata, blocations, "B")
        blayout.nvars >= 3 || error("Athena `B` dataset needs at least 3 variables")
        return (dataset = "B", layout = blayout, data = bdata, bx = 1, by = 2, bz = 3)
    end

    names = variable_names_for_dataset(file, "prim", prim_layout.nvars)
    bx = find_variable_index(names, ["bcc1", "b1", "bx", "ib", "bfield1"])
    by = find_variable_index(names, ["bcc2", "b2", "by", "jb", "bfield2"])
    bz = find_variable_index(names, ["bcc3", "b3", "bz", "kb", "bfield3"])
    if bx !== nothing && by !== nothing && bz !== nothing
        return (dataset = "prim", layout = prim_layout, data = nothing, bx = bx, by = by, bz = bz)
    end
    error("Could not find Athena magnetic fields. Expected dataset `B` or Bcc variables in `prim`.")
end

function athena_time(file)
    value = first_attr_value(file, ["Time", "time"])
    if value !== nothing
        value isa Number && return Float64(value)
        value isa AbstractVector && !isempty(value) && return Float64(first(vec(collect(value))))
    end
    if haskey(file, "time")
        return Float64(read(file, "time"))
    elseif haskey(file, "Time")
        return Float64(read(file, "Time"))
    end
    return NaN
end

function check_uniform_levels(file)
    haskey(file, "Levels") || return nothing
    levels = Int.(read(file, "Levels"))
    isempty(levels) && return nothing
    minimum(levels) == maximum(levels) ||
        error("AMR Athena outputs with mixed refinement levels are not supported by this converter")
    return nothing
end

function assemble_athena_variable(data, layout::AthenaDatasetLayout, locations, variable_index::Int, dims::NTuple{3,Int})
    out = zeros(eltype(data), dims)
    bs = layout.block_size
    for block_index in 1:layout.nblocks
        ranges = ntuple(dim -> begin
            first_cell = locations[dim, block_index] * bs[dim] + 1
            last_cell = first_cell + bs[dim] - 1
            last_cell <= dims[dim] || error("Athena block $(block_index) exceeds configured grid in dimension $(dim)")
            first_cell:last_cell
        end, 3)
        out[ranges...] .= athena_block_variable(data, layout, block_index, variable_index)
    end
    return out
end

function converted_athena_output_path(input_path::String, output_root::String, count::Int)
    root = abspath(normpath(output_root))
    if count == 1 && endswith(lowercase(root), ".h5")
        return root
    end
    return joinpath(root, splitext(basename(input_path))[1] * ".h5")
end

function convert_athdf_file(input_path::String, output_path::String, cfg::AnalysisConfig; count::Int = 1)
    if isfile(output_path) && !cfg.athena_overwrite
        println("Athena conversion exists, skipping: $(output_path)")
        return output_path
    end

    mkpath(dirname(output_path))
    h5open(input_path, "r") do file
        haskey(file, "prim") || error("Athena file is missing required dataset `prim`: $(input_path)")
        haskey(file, "LogicalLocations") || error("Athena file is missing required dataset `LogicalLocations`: $(input_path)")
        check_uniform_levels(file)

        locations = logical_locations_3xn(read(file, "LogicalLocations"))
        prim = read(file, "prim")
        prim_layout = infer_athena_layout(prim, locations, "prim")
        dims = resolve_athena_grid_size(file, cfg, prim_layout, locations)
        vars = primitive_variable_indices(file, prim_layout, cfg)

        rho = assemble_athena_variable(prim, prim_layout, locations, vars.density, dims)
        vx = assemble_athena_variable(prim, prim_layout, locations, vars.vx, dims)
        vy = assemble_athena_variable(prim, prim_layout, locations, vars.vy, dims)
        vz = assemble_athena_variable(prim, prim_layout, locations, vars.vz, dims)

        pressure = vars.pressure === nothing ? nothing :
            assemble_athena_variable(prim, prim_layout, locations, vars.pressure, dims)
        gravity = vars.gravity === nothing ? nothing :
            assemble_athena_variable(prim, prim_layout, locations, vars.gravity, dims)

        if cfg.athena_magnetic
            magnetic = magnetic_variable_indices(file, prim_layout)
            magnetic_data = magnetic.dataset == "prim" ? prim : magnetic.data
            bx = assemble_athena_variable(magnetic_data, magnetic.layout, locations, magnetic.bx, dims)
            by = assemble_athena_variable(magnetic_data, magnetic.layout, locations, magnetic.by, dims)
            bz = assemble_athena_variable(magnetic_data, magnetic.layout, locations, magnetic.bz, dims)
        else
            bx = zeros(eltype(rho), dims)
            by = zeros(eltype(rho), dims)
            bz = zeros(eltype(rho), dims)
        end

        time = athena_time(file)
        h5open(output_path, "w") do out
            write(out, "gas_density", rho)
            write(out, "i_velocity", vx)
            write(out, "j_velocity", vy)
            write(out, "k_velocity", vz)
            write(out, "i_mag_field", bx)
            write(out, "j_mag_field", by)
            write(out, "k_mag_field", bz)
            pressure === nothing || write(out, "gas_pressure", pressure)
            if cfg.athena_gravity && gravity !== nothing
                write(out, "grav_pot", gravity)
            elseif cfg.athena_gravity && haskey(file, "grav_pot")
                write(out, "grav_pot", read(file, "grav_pot"))
            end
            isfinite(time) && write(out, "time", time)
            attrs(out)["source_file"] = input_path
            attrs(out)["source_format"] = "athdf"
            attrs(out)["athena_dataset_layout"] = string(prim_layout.kind)
            attrs(out)["athena_grid"] = collect(dims)
            attrs(out)["athena_metadata_mode"] = cfg.athena_metadata
        end
    end

    println("Converted Athena snapshot: $(input_path) -> $(output_path)")
    return output_path
end

function convert_athena_inputs!(cfg::AnalysisConfig)
    cfg.input_format == "athdf" || return input_root(cfg)
    paths = list_athdf_paths(source_input_root(cfg))
    isempty(paths) && error("No Athena .athdf snapshots found at $(source_input_root(cfg))")

    output_root = cfg.athena_output_path
    if length(paths) > 1 && endswith(lowercase(output_root), ".h5")
        error("athena.converted_output cannot be a single .h5 file when converting multiple Athena snapshots")
    end

    println("Preparing Athena .athdf input: $(length(paths)) snapshot(s)")
    outputs = String[]
    for path in paths
        out = converted_athena_output_path(path, output_root, length(paths))
        push!(outputs, convert_athdf_file(path, out, cfg; count = length(paths)))
    end
    println("Athena conversion output: $(input_root(cfg))")
    return input_root(cfg)
end
