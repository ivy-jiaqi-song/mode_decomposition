using PyPlot

include(joinpath(@__DIR__, "standalone_common.jl"))

function usage()
    println("Usage:")
    println("  julia --project=. scripts/analyze_modes.jl [--config PATH] [t_start] [k_fit_min] [k_fit_max]")
    println()
    println("Reads:    configured HDF5 file or directory")
    println("Writes:   ANALYSIS_OUTPUT/analysis/mode_spectra.csv")
    println("          ANALYSIS_OUTPUT/analysis/fig4_mode_summary.md")
    println("          ANALYSIS_OUTPUT/figures/fig4_upper_mode_spectra.png")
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
history = EnergyHistory()
acc = ModeSpectrumAccumulator()
selected_times = Float64[]

for path in paths
    snapshot = path == paths[1] ? first_snapshot : read_snapshot(path)
    push_snapshot_energy!(history, snapshot)
    snapshot.time < t_start && continue
    spectra = decompose_snapshot_modes(snapshot, meta)
    add_mode_spectrum!(acc, spectra)
    push!(selected_times, snapshot.time)
end

isempty(selected_times) && error("No snapshots found at or after t = $(t_start)")
write_energy_csv(joinpath(analysis_root(cfg), "energy_history.csv"), history)
avg = averaged_mode_spectra(acc)
slopes = Dict(
    sym => something(fit_log_slope(avg.k, getproperty(avg, sym); kmin = k_fit_min, kmax = k_fit_max), (slope = NaN, r2 = NaN))
    for sym in (:v_alfven, :b_alfven, :v_slow, :b_slow, :v_fast, :b_fast)
)

fig, axes = subplots(1, 3, figsize = (14.5, 4.4), constrained_layout = true)
panels = [
    ("Alfven", avg.v_alfven, avg.b_alfven, -5 / 3),
    ("Slow", avg.v_slow, avg.b_slow, -5 / 3),
    ("Fast", avg.v_fast, avg.b_fast, -3 / 2),
]
cutoff = component_kmax(meta.nx, meta.L) * 2 / 3

for (ax, (title, vspec, bspec, ref_slope)) in zip(axes, panels)
    mask_v = mask_to_plot(avg.k, vspec, cutoff)
    mask_b = mask_to_plot(avg.k, bspec, cutoff)
    !isempty(mask_v) && ax.loglog(avg.k[mask_v], vspec[mask_v], color = "#1f77b4", linewidth = 1.8, label = "Velocity")
    !isempty(mask_b) && ax.loglog(avg.k[mask_b], bspec[mask_b], color = "#d62728", linestyle = "--", linewidth = 1.6, label = "Magnetic")
    ref = ref_curve(avg.k, vspec, ref_slope)
    if ref !== nothing
        mask_ref = mask_to_plot(avg.k, ref, cutoff)
        ax.loglog(avg.k[mask_ref], ref[mask_ref], color = "0.4", linestyle = ":", linewidth = 1.2, label = @sprintf("k^{%.2f}", ref_slope))
    end
    ax.axvline(cutoff, color = "0.6", linestyle = ":", linewidth = 1.0)
    ax.set_xlim(1.0, cutoff)
    ax.set_title(title)
    ax.set_xlabel("k")
    ax.grid(true, which = "both", alpha = 0.15)
end

axes[1].set_ylabel("Raw half-spectrum shell sum")
axes[1].legend(frameon = false, fontsize = 9)
fig.suptitle(@sprintf("Cho-Lazarian mode spectra | N=%d | snapshots t >= %.2f", meta.nx, t_start), fontsize = 12)
figure_path = joinpath(figure_root(cfg), "fig4_upper_mode_spectra.png")
savefig(figure_path, dpi = 180)
close(fig)

csv_path = joinpath(analysis_root(cfg), "mode_spectra.csv")
write_mode_spectra_csv(csv_path, avg)
run_stats = characteristic_times(history, meta; t_start = t_start)
energy_stats = window_energy_stats(history, t_start)
summary_path = joinpath(analysis_root(cfg), "fig4_mode_summary.md")
open(summary_path, "w") do io
    println(io, "# Fig. 4 mode-spectrum comparison")
    println(io)
    println(io, "- input path: `$(input_root(cfg))`")
    println(io, "- analyzed snapshots: `$(join([@sprintf("%.3f", t) for t in selected_times], ", "))`")
    println(io, "- spectrum convention: raw shell sum on the stored real-FFT half-spectrum")
    println(io, "- late-time `u_rms`: `$(round(run_stats.u_rms, digits = 4))`")
    println(io, "- late-time sonic Mach number `M_s`: `$(round(run_stats.Mₛ, digits = 4))`")
    println(io, "- guide-field beta `beta(B0)`: `$(round(run_stats.β_B0, digits = 4))`")
    println(io, "- late-window fluctuation-energy band: `$(round(energy_stats.band, digits = 4))`")
    println(io)
    println(io, "## Fitted slopes")
    println(io)
    println(io, "- fit range: `k = $(k_fit_min)` to `$(k_fit_max)`")
    for sym in (:v_alfven, :b_alfven, :v_slow, :b_slow, :v_fast, :b_fast)
        fit = slopes[sym]
        println(io, "- `$(sym)`: `$(round(fit.slope, digits = 3))` with `R^2 = $(round(fit.r2, digits = 3))`")
    end
    println(io)
    println(io, "The velocity decomposition uses Cho-Lazarian slow, fast, and Alfven eigenvectors. The slow and fast magnetic spectra are reconstructed from the linear induction relation.")
end

println("Selected snapshots: $(length(selected_times))")
println("Mode spectra CSV: $(csv_path)")
println("Figure: $(figure_path)")
println("Summary: $(summary_path)")
