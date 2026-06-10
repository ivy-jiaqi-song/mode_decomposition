using PyPlot

include(joinpath(@__DIR__, "standalone_common.jl"))

function usage()
    println("Usage:")
    println("  julia --project=. scripts/analyze_directional_modes.jl [--config PATH] [t_start] [k_fit_min] [k_fit_max] [k_plot_max]")
    println()
    println("Reads:    configured HDF5 file or directory")
    println("Writes:   ANALYSIS_OUTPUT/analysis/*.csv")
    println("          ANALYSIS_OUTPUT/figures/*.png")
end

if !isempty(ARGS) && ARGS[1] in ["-h", "--help"]
    usage()
    exit(0)
end

cfg = load_config(option_value(ARGS, "--config", config_path()))
args = positional_args(ARGS)
if !cfg.run_analysis
    println("Analysis disabled by config run.analysis = false")
    exit(0)
end

ensure_output_dirs!(cfg)
paths = list_snapshot_paths(input_root(cfg))
isempty(paths) && error("No HDF5 snapshots found at $(input_root(cfg))")
times = snapshot_times(paths)
t_start = length(args) >= 1 ? parse(Float64, args[1]) : default_analysis_start(times, cfg)
k_fit_min = length(args) >= 2 ? parse(Float64, args[2]) : cfg.k_fit_min
k_fit_max = length(args) >= 3 ? parse(Float64, args[3]) : cfg.k_fit_max

first_snapshot = read_snapshot(paths[1])
meta = metadata_for_snapshot(first_snapshot, cfg)
limits = mode_bin_limits(meta)
component_cutoff = component_kmax(meta.nx, meta.L) * 2 / 3
k_plot_max = length(args) >= 4 ? parse(Float64, args[4]) : cfg.k_plot_max
k_plot_max = min(k_plot_max, component_cutoff)

shell_acc = new_mode_acc(limits.shell)
perp_acc = new_mode_acc(limits.perp)
par_acc = new_mode_acc(limits.par)
undecomp_acc = Dict(:kinetic => zeros(limits.shell + 1), :magnetic_fluct => zeros(limits.shell + 1))
history = EnergyHistory()
selected_times = Float64[]
u_rms_vals = Float64[]
ms_vals = Float64[]
beta_vals = Float64[]

for path in paths
    snapshot = path == paths[1] ? first_snapshot : read_snapshot(path)
    push_snapshot_energy!(history, snapshot)
    snapshot.time < t_start && continue
    spectra = direct_mode_spectra(snapshot, meta)
    add_mode_acc!(shell_acc, spectra.shell)
    add_mode_acc!(perp_acc, spectra.perp)
    add_mode_acc!(par_acc, spectra.par)
    undecomp_acc[:kinetic] .+= spectra.undecomposed[:kinetic]
    undecomp_acc[:magnetic_fluct] .+= spectra.undecomposed[:magnetic_fluct]
    push!(selected_times, spectra.time)
    push!(u_rms_vals, spectra.u_rms)
    push!(ms_vals, spectra.Mₛ)
    push!(beta_vals, spectra.beta)
end

count = length(selected_times)
count > 0 || error("No snapshots found at or after t = $(t_start)")
shell_avg = avg_mode_acc(shell_acc, count)
perp_avg = avg_mode_acc(perp_acc, count)
par_avg = avg_mode_acc(par_acc, count)
undecomp_avg = Dict(sym => undecomp_acc[sym] ./ count for sym in keys(undecomp_acc))
kshell = collect(0:limits.shell)
kperp = collect(0:limits.perp)
kpar = collect(0:limits.par)

shell_csv = write_dict_spectra_csv(joinpath(analysis_root(cfg), "mode_spectra_direct_shell.csv"), kshell, shell_avg)
perp_csv = write_dict_spectra_csv(joinpath(analysis_root(cfg), "mode_spectra_kperp.csv"), kperp, perp_avg)
par_csv = write_dict_spectra_csv(joinpath(analysis_root(cfg), "mode_spectra_kpar.csv"), kpar, par_avg)
undecomp_csv = write_undecomposed_spectra_csv(joinpath(analysis_root(cfg), "undecomposed_spectra_direct_shell.csv"), kshell, undecomp_avg)
energy_csv = write_energy_csv(joinpath(analysis_root(cfg), "energy_history.csv"), history)

function plot_triplet(path, k, spectra, xcut, title)
    fig, axes = subplots(1, 3, figsize = (14.8, 4.4), constrained_layout = true)
    panels = [
        ("Alfven", [:v_alfven, :b_alfven], [raw"$E_v$", raw"$E_b$"], -5 / 3),
        ("Slow", [:v_slow, :b_slow, :rho_slow], [raw"$E_v$", raw"$E_b$", raw"$E_{\rho}$"], -5 / 3),
        ("Fast", [:v_fast, :b_fast, :rho_fast], [raw"$E_v$", raw"$E_b$", raw"$E_{\rho}$"], -3 / 2),
    ]
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    styles = ["-", "--", ":"]
    for (ax, (name, syms, labels, slope)) in zip(axes, panels)
        for (sym, label, color, style) in zip(syms, labels, colors, styles)
            mask = mask_to_plot(k, spectra[sym], xcut)
            !isempty(mask) && ax.loglog(k[mask], spectra[sym][mask], color = color, linestyle = style, linewidth = 1.8, label = label)
        end
        ref = ref_curve(k, spectra[syms[1]], slope)
        if ref !== nothing
            mask = mask_to_plot(k, ref, xcut)
            ax.loglog(k[mask], ref[mask], color = "0.4", linestyle = (0, (3, 2)), linewidth = 1.2, label = @sprintf("k^{%.2f}", slope))
        end
        ax.set_xlim(1.0, xcut)
        ax.set_title(name)
        ax.set_xlabel("k")
        ax.legend(frameon = false, fontsize = 9)
        ax.grid(true, which = "both", alpha = 0.15)
    end
    axes[1].set_ylabel("Shell-summed mode power")
    fig.suptitle(title, fontsize = 12)
    savefig(path, dpi = 180)
    close(fig)
end

shell_fig = joinpath(figure_root(cfg), "fig4_upper_mode_spectra_direct.png")
plot_triplet(shell_fig, kshell, shell_avg, k_plot_max, @sprintf("Direct Fourier mode spectra | N=%d | snapshots t >= %.2f", meta.nx, t_start))

direction_fig = joinpath(figure_root(cfg), "mode_directional_spectra.png")
fig, axes = subplots(2, 3, figsize = (15.0, 8.4), constrained_layout = true)
rows = [("Perpendicular", kperp, perp_avg), ("Parallel", kpar, par_avg)]
panels = [
    ("Alfven", [:v_alfven, :b_alfven], [raw"$E_v$", raw"$E_b$"], -5 / 3),
    ("Slow", [:v_slow, :b_slow, :rho_slow], [raw"$E_v$", raw"$E_b$", raw"$E_{\rho}$"], -5 / 3),
    ("Fast", [:v_fast, :b_fast, :rho_fast], [raw"$E_v$", raw"$E_b$", raw"$E_{\rho}$"], -3 / 2),
]
colors = ["#1f77b4", "#d62728", "#2ca02c"]
styles = ["-", "--", ":"]
for row in 1:2, col in 1:3
    row_name, kvals, spectra = rows[row]
    name, syms, labels, slope = panels[col]
    ax = axes[row, col]
    for (sym, label, color, style) in zip(syms, labels, colors, styles)
        mask = mask_to_plot(kvals, spectra[sym], k_plot_max)
        !isempty(mask) && ax.loglog(kvals[mask], spectra[sym][mask], color = color, linestyle = style, linewidth = 1.8, label = label)
    end
    ref = ref_curve(kvals, spectra[syms[1]], slope)
    if ref !== nothing
        mask = mask_to_plot(kvals, ref, k_plot_max)
        ax.loglog(kvals[mask], ref[mask], color = "0.4", linestyle = (0, (3, 2)), linewidth = 1.2, label = @sprintf("k^{%.2f}", slope))
    end
    ax.set_xlim(1.0, k_plot_max)
    ax.set_title(row == 1 ? name : "")
    ax.set_xlabel(row_name == "Perpendicular" ? raw"$k_{\perp}$" : raw"$k_{\parallel}$")
    col == 1 && ax.set_ylabel("$(row_name) power")
    ax.legend(frameon = false, fontsize = 8)
    ax.grid(true, which = "both", alpha = 0.15)
end
fig.suptitle(@sprintf("Directional mode spectra | N=%d | snapshots t >= %.2f", meta.nx, t_start), fontsize = 12)
savefig(direction_fig, dpi = 180)
close(fig)

late_stats = window_energy_stats(history, t_start)
run_stats = characteristic_times(history, meta; t_start = t_start)
spacing = spacing_stats(times)
shell_slopes = Dict(
    sym => something(fit_log_slope(kshell, shell_avg[sym]; kmin = k_fit_min, kmax = k_fit_max), (slope = NaN, r2 = NaN))
    for sym in (:v_alfven, :v_slow, :v_fast)
)
summary_path = joinpath(analysis_root(cfg), "directional_mode_summary.md")
open(summary_path, "w") do io
    println(io, "# Directional mode-spectrum summary")
    println(io)
    println(io, "- input path: `$(input_root(cfg))`")
    println(io, "- analyzed snapshots: `$(join([@sprintf("%.3f", t) for t in selected_times], ", "))`")
    println(io, "- HDF5 datasets: `gas_density`, velocity components, magnetic-field components, and `time`")
    println(io, "- late-time window starts at `t = $(round(t_start, digits = 4))`")
    println(io, "- plot window is clipped to `k <= $(round(k_plot_max, digits = 4))`")
    println(io, "- conservative component-wise 2/3 cutoff: `k <= $(round(component_cutoff, digits = 4))`")
    println(io, "- snapshot spacing median: `$(spacing === nothing ? "n/a" : string(round(spacing.median, digits = 4)))`")
    println(io, "- late-window fluctuation-energy band: `$(round(late_stats.band, digits = 4))`")
    println(io, "- late-time mean `u_rms`: `$(round(mean(u_rms_vals), digits = 4))`")
    println(io, "- late-time mean `M_s`: `$(round(mean(ms_vals), digits = 4))`")
    println(io, "- late-time mean `beta(B0)`: `$(round(mean(beta_vals), digits = 4))`")
    println(io, "- Alfven time `tau_A = L / |B_0|`: `$(round(run_stats.τA_B0, digits = 4))`")
    println(io, "- eddy time `tau_eddy = (L / k_f) / u_rms`: `$(round(run_stats.τeddy, digits = 4))`")
    println(io)
    println(io, "## Shell-fit velocity slopes")
    println(io)
    for sym in (:v_alfven, :v_slow, :v_fast)
        println(io, "- `$(sym)`: `$(round(shell_slopes[sym].slope, digits = 3))`")
    end
    println(io)
    println(io, "The spectra are binned directly in `k`, `k_perp`, and `k_parallel`. Slow and fast magnetic and density spectra are reconstructed from the linear induction and continuity relations.")
end

println("Selected snapshots: $(count)")
println("Direct shell CSV: $(shell_csv)")
println("Perpendicular CSV: $(perp_csv)")
println("Parallel CSV: $(par_csv)")
println("Undecomposed CSV: $(undecomp_csv)")
println("Energy history CSV: $(energy_csv)")
println("Direct shell figure: $(shell_fig)")
println("Directional figure: $(direction_fig)")
println("Summary: $(summary_path)")
