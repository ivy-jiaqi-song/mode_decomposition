using PyPlot

include(joinpath(@__DIR__, "standalone_common.jl"))

function usage()
    println("Usage:")
    println("  julia --project=. scripts/compare_exported_mode_spectra.jl [--config PATH] [export_root] [k_fit_min] [k_fit_max] [k_plot_max]")
    println()
    println("Defaults:")
    println("  export_root ANALYSIS_OUTPUT/exported_modes")
    println("  fit and plot ranges from config/config.toml")
end

if !isempty(ARGS) && ARGS[1] in ["-h", "--help"]
    usage()
    exit(0)
end

cfg = load_config(option_value(ARGS, "--config", config_path()))
args = positional_args(ARGS)
ensure_output_dirs!(cfg)
paths = list_snapshot_paths(input_root(cfg))
isempty(paths) && error("No source HDF5 snapshots found at $(input_root(cfg))")
meta = metadata_for_snapshot(read_snapshot(paths[1]), cfg)
root = abspath(normpath(length(args) >= 1 ? args[1] : export_root(cfg)))
k_fit_min = length(args) >= 2 ? parse(Float64, args[2]) : cfg.k_fit_min
k_fit_max = length(args) >= 3 ? parse(Float64, args[3]) : cfg.k_fit_max
k_plot_max = length(args) >= 4 ? parse(Float64, args[4]) : cfg.k_plot_max
reference_csv = joinpath(analysis_root(cfg), "mode_spectra_direct_shell.csv")
isfile(reference_csv) || error("Run analyze_directional_modes.jl first. Reference CSV not found: $(reference_csv)")
isdir(root) || error("Export root not found: $(root)")

limits = mode_bin_limits(meta)
new_acc() = Dict(sym => zeros(Float64, limits.shell + 1) for sym in MODE_FIELDS)

function list_export_sets(root)
    dirs = filter(isdir, readdir(root; join = true))
    sort!(dirs)
    return filter(dir -> any(endswith(name, "_alfven.h5") for name in readdir(dir)), dirs)
end

function find_mode_file(dir, suffix)
    matches = filter(name -> endswith(name, suffix), readdir(dir; join = true))
    length(matches) == 1 || error("Expected exactly one `$(suffix)` file in $(dir), found $(length(matches))")
    return matches[1]
end

function shell_vector_power(ax, ay, az; L::Float64)
    nx, ny, nz = size(ax)
    axh = rfft(Float64.(ax .- mean(ax)))
    ayh = rfft(Float64.(ay .- mean(ay)))
    azh = rfft(Float64.(az .- mean(az)))
    shell = zeros(Float64, limits.shell + 1)
    for i in axes(axh, 1), j in axes(axh, 2), k in axes(axh, 3)
        bin = round(Int, norm3(wave_number_x(i, nx, L), wave_number_wrapped(j, ny, L), wave_number_wrapped(k, nz, L)))
        add_bin!(shell, bin, 0.5 * symmetry_weight(i, nx) * (abs2(axh[i, j, k]) + abs2(ayh[i, j, k]) + abs2(azh[i, j, k])))
    end
    return shell
end

function shell_scalar_power(a; L::Float64)
    nx, ny, nz = size(a)
    ah = rfft(Float64.(a .- mean(a)))
    shell = zeros(Float64, limits.shell + 1)
    for i in axes(ah, 1), j in axes(ah, 2), k in axes(ah, 3)
        bin = round(Int, norm3(wave_number_x(i, nx, L), wave_number_wrapped(j, ny, L), wave_number_wrapped(k, nz, L)))
        add_bin!(shell, bin, symmetry_weight(i, nx) * abs2(ah[i, j, k]))
    end
    return shell
end

function compare_stats(k, actual, reference; kmax)
    sel = findall(i -> k[i] > 0 && k[i] <= kmax && reference[i] > 0, eachindex(k))
    isempty(sel) && return (median = NaN, mean = NaN, max = NaN)
    errs = [abs(actual[i] - reference[i]) / reference[i] for i in sel]
    return (median = median(errs), mean = mean(errs), max = maximum(errs))
end

export_sets = list_export_sets(root)
isempty(export_sets) && error("No exported mode directories found in $(root)")
acc = new_acc()
selected_times = Float64[]

for dir in export_sets
    alfven = read_snapshot(find_mode_file(dir, "_alfven.h5"))
    slow = read_snapshot(find_mode_file(dir, "_slow.h5"))
    fast = read_snapshot(find_mode_file(dir, "_fast.h5"))
    acc[:v_alfven] .+= shell_vector_power(alfven.ux, alfven.uy, alfven.uz; L = meta.L)
    acc[:b_alfven] .+= shell_vector_power(alfven.bx, alfven.by, alfven.bz; L = meta.L)
    acc[:v_slow] .+= shell_vector_power(slow.ux, slow.uy, slow.uz; L = meta.L)
    acc[:b_slow] .+= shell_vector_power(slow.bx, slow.by, slow.bz; L = meta.L)
    acc[:rho_slow] .+= shell_scalar_power(slow.ρ; L = meta.L)
    acc[:v_fast] .+= shell_vector_power(fast.ux, fast.uy, fast.uz; L = meta.L)
    acc[:b_fast] .+= shell_vector_power(fast.bx, fast.by, fast.bz; L = meta.L)
    acc[:rho_fast] .+= shell_scalar_power(fast.ρ; L = meta.L)
    push!(selected_times, fast.time)
end

k = collect(0:limits.shell)
avg = Dict(sym => acc[sym] ./ length(export_sets) for sym in MODE_FIELDS)
reference = read_direct_shell_csv(reference_csv)
reference.k == k || error("Reference k-grid does not match exported k-grid")
compare_kmax = min(k_plot_max, component_kmax(meta.nx, meta.L) * 2 / 3)
comparison = Dict(sym => compare_stats(k, avg[sym], reference.spectra[sym]; kmax = compare_kmax) for sym in MODE_FIELDS)

csv_path = write_dict_spectra_csv(joinpath(analysis_root(cfg), "exported_mode_spectra_direct_shell.csv"), k, avg)
figure_path = joinpath(figure_root(cfg), "exported_mode_spectra_compare.png")
fig, axes = subplots(1, 3, figsize = (15.2, 4.6), constrained_layout = true)
panels = [
    ("Alfven", [:v_alfven, :b_alfven]),
    ("Slow", [:v_slow, :b_slow, :rho_slow]),
    ("Fast", [:v_fast, :b_fast, :rho_fast]),
]
colors = ["#1f77b4", "#d62728", "#2ca02c"]
styles = ["-", "--", ":"]
for (ax, (title, syms)) in zip(axes, panels)
    for (sym, color, style) in zip(syms, colors, styles)
        mask = mask_to_plot(k, avg[sym], compare_kmax)
        !isempty(mask) && ax.loglog(k[mask], avg[sym][mask], color = color, linestyle = style, linewidth = 1.8, label = "$(sym) export")
        mask_ref = mask_to_plot(k, reference.spectra[sym], compare_kmax)
        !isempty(mask_ref) && ax.loglog(k[mask_ref], reference.spectra[sym][mask_ref], color = color, linestyle = (0, (2, 2)), linewidth = 1.2, label = "$(sym) direct")
    end
    ax.set_xlim(1.0, compare_kmax)
    ax.set_title(title)
    ax.set_xlabel("k")
    ax.legend(frameon = false, fontsize = 7)
    ax.grid(true, which = "both", alpha = 0.15)
end
axes[1].set_ylabel("Shell-summed mode power")
fig.suptitle("Exported real-space mode fields vs direct Fourier projection", fontsize = 12)
savefig(figure_path, dpi = 180)
close(fig)

summary_path = joinpath(analysis_root(cfg), "exported_mode_spectra_compare_summary.md")
open(summary_path, "w") do io
    println(io, "# Exported mode-spectrum validation")
    println(io)
    println(io, "- export root: `$(root)`")
    println(io, "- exported snapshots: `$(join([@sprintf("%.3f", t) for t in selected_times], ", "))`")
    println(io, "- comparison range: `1 <= k <= $(round(compare_kmax, digits = 3))`")
    println(io)
    println(io, "## Relative errors against direct projection")
    println(io)
    for sym in MODE_FIELDS
        stats = comparison[sym]
        println(io, "- `$(sym)`: median `$(round(stats.median, sigdigits = 4))`, mean `$(round(stats.mean, sigdigits = 4))`, max `$(round(stats.max, sigdigits = 4))`")
    end
    println(io)
    println(io, "This round-trip check recomputes shell spectra from exported real-space mode files using the same symmetry-restored Fourier-energy convention as `analyze_directional_modes.jl`.")
end

println("Exported snapshot count: $(length(export_sets))")
println("Exported direct-shell CSV: $(csv_path)")
println("Comparison figure: $(figure_path)")
println("Summary: $(summary_path)")
