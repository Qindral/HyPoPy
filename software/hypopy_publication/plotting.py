"""Publication figures only; no segmentation or quantitative recalculation."""

from pathlib import Path
import numpy as np
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib import font_manager
from skimage.segmentation import find_boundaries
from .measurements import shape_columns


STYLE = {"font.family": "sans-serif", "font.size": 9, "axes.labelsize": 10,
         "axes.linewidth": 1, "lines.linewidth": 1.6, "legend.fontsize": 8,
         "legend.frameon": False, "xtick.direction": "in", "ytick.direction": "in",
         "xtick.top": True, "ytick.right": True, "pdf.fonttype": 42, "svg.fonttype": "none"}
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]


def _figure(width=7.15, height=5):
    fig = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def save_figure(fig, destination):
    """Vector PDF/SVG plus 600 dpi PNG, with no pyplot/backend mutation."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(str(destination) + "." + extension, dpi=600)
    fig.clear()


def _replication_label(group):
    known = group.Sample.dropna()
    known = known[known.astype(str).str.strip().ne("")]
    samples = str(known.nunique()) if len(known) else "unknown"
    if 0 < len(known) < len(group):
        samples += " known (partial)"
    return f"N_pores={group.N_pores.sum():g}; n_images={len(group)}; n_samples={samples}"


def _points(images, metric, ylabel, destination):
    fig = _figure(max(7.15, images.Condition.nunique() * 1.7), 5)
    ax = fig.subplots()
    rng = np.random.default_rng(0)
    labels = []
    for i, (condition, group) in enumerate(images.groupby("Condition", sort=True)):
        values = group[metric].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        labels.append(f"{condition}\n" + _replication_label(group).replace("; ", "\n"))
        if not len(values):
            continue
        ax.scatter(i + rng.uniform(-0.14, 0.14, len(values)), values, s=26,
                   alpha=0.75, color=COLORS[i % 4], zorder=3)
        q25, med, q75 = np.quantile(values, [0.25, 0.5, 0.75])
        ax.errorbar(i + 0.23, med, yerr=[[med - q25], [q75 - med]], fmt="_",
                    color="black", markersize=12, capsize=4, elinewidth=1.2)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    # Fixed categorical limits keep a singleton image and its summary together.
    ax.set_xlim(-0.5, max(0.5, len(labels) - 0.5))
    ax.set_ylabel(ylabel)
    ax.minorticks_on()
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    fig.supxlabel("Points: SEM images; black mark: median and IQR; missing values omitted", fontsize=8)
    save_figure(fig, destination)


def comparison_figures(pores, images, output):
    output = Path(output)
    captions = []
    metrics = [("pore_density_um2", "Pore density [pores µm$^{-2}$]", "Pore_Density"),
               ("median_equivalent_diameter_nm", "Median equivalent pore diameter [nm]", "Pore_Size_Image_Level")]
    # Pixel-space plots are additional, separately labelled results, never mixed.
    if images.calibration_source.eq("missing").any():
        metrics.append(("median_equivalent_diameter_px", "Median equivalent pore diameter [px]",
                        "Pore_Size_Image_Level_Pixels"))
    shapes = shape_columns(pores)
    main_shape = next((s for s in ("circularity", "aspect_ratio") if s in shapes), shapes[0] if shapes else None)
    if main_shape:
        metrics.append((f"median_{main_shape}", f"Median {main_shape.replace('_', ' ')}", "Pore_Shape"))
    with mpl.rc_context(STYLE):
        installed = {font.name for font in font_manager.fontManager.ttflist}
        mpl.rcParams["font.sans-serif"] = ["Open Sans", "DejaVu Sans"] if "Open Sans" in installed else ["DejaVu Sans"]
        for metric, ylabel, name in metrics:
            if metric in images and np.isfinite(images[metric]).any():
                _points(images, metric, ylabel, output / name)
                captions.append(f"{name}: Each point is one SEM image; black marks show the median and IQR across images. "
                                "Images may share samples and are not assumed independent. Counts include all retained pores; "
                                "only finite values contribute to the plotted metric.")
            else:
                captions.append(f"{name}: Not generated: no finite values (check calibration and QC).")
        retained = pores[pores.retained]
        size_modes = [("equivalent_diameter_nm", "nm", "")]
        if images.calibration_source.eq("missing").any():
            size_modes.append(("equivalent_diameter_px", "px", "_Pixels"))
        for size_col, unit, suffix in size_modes:
            data = retained[np.isfinite(retained[size_col])]
            if data.empty:
                continue
            groups = list(data.groupby("Condition", sort=True))
            # Shared histogram edges and facets above four conditions avoid crowded overlays.
            bins = np.histogram_bin_edges(data[size_col], bins=min(40, max(5, int(np.sqrt(len(data))))))
            for name, ecdf in (("Pore_Size_Distribution", False), ("Pore_Size_ECDF", True)):
                nrows = max(1, (len(groups) + 3) // 4)
                fig = _figure(7.15, 4 * nrows)
                axes = np.atleast_1d(fig.subplots(nrows, 1, sharex=True))
                for i, (condition, group) in enumerate(groups):
                    ax = axes[i // 4]
                    values = np.sort(group[size_col].to_numpy())
                    label = f"{condition}: " + _replication_label(images[images.Condition == condition])
                    label += f"; N_plotted={len(values)}"
                    if ecdf:
                        ax.step(np.r_[values[0], values], np.r_[0, np.arange(1, len(values) + 1) / len(values)],
                                where="post", label=label, color=COLORS[i % 4])
                        ax.set_ylim(0, 1.02)
                    else:
                        ax.hist(values, bins=bins, density=True, histtype="step", label=label, color=COLORS[i % 4])
                    ax.set_ylabel("Cumulative fraction" if ecdf else "Probability density")
                    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.24), fontsize=7)
                axes[-1].set_xlabel(f"Equivalent pore diameter [{unit}]")
                fig.supxlabel("Pooled pores: descriptive distribution; pores are nested within images and samples", fontsize=8)
                save_figure(fig, output / (name + suffix))
                captions.append(f"{name + suffix}: Pooled retained pores, weighted equally per pore; "
                                "larger images or pore-rich images contribute more. This is descriptive, not experimental replication. "
                                "Histogram conditions share bins and each integrates to one; ECDF is bin-free.")
            if main_shape:
                nrows = max(1, (len(groups) + 3) // 4)
                fig = _figure(7.15, 4 * nrows)
                axes = np.atleast_1d(fig.subplots(nrows, 1, sharex=True, sharey=True))
                for i, (condition, group) in enumerate(groups):
                    ax = axes[i // 4]
                    valid = group[np.isfinite(group[main_shape])]
                    label = f"{condition}: " + _replication_label(images[images.Condition == condition])
                    ax.scatter(valid[size_col], valid[main_shape], alpha=0.2, s=9, linewidths=0,
                               label=label, color=COLORS[i % 4], rasterized=True)
                    ax.set_ylabel(main_shape.replace("_", " ").capitalize())
                    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.24), fontsize=7)
                axes[-1].set_xlabel(f"Equivalent pore diameter [{unit}]")
                fig.supxlabel("Each point is a retained pore; descriptive morphology map", fontsize=8)
                save_figure(fig, output / ("Pore_Morphology_Map" + suffix))
                captions.append(f"Pore_Morphology_Map{suffix}: Descriptive pore-level scatter; nested pores are not independent replicates.")
    return captions


def _scale_bar(ax, shape, pixel_size):
    if pixel_size is None:
        ax.text(0.98, 0.02, "Uncalibrated", ha="right", color="white", transform=ax.transAxes,
                bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none"}, fontsize=8)
        return
    height, width = shape
    target = width * pixel_size[0] * 0.2
    power = 10 ** np.floor(np.log10(target))
    length_um = max(v * power for v in (0.1, 0.2, 0.5, 1, 2, 5, 10) if v * power <= target)
    length_px = length_um / pixel_size[0]
    x, y = width * 0.94 - length_px, height * 0.92
    ax.plot([x, x + length_px], [y, y], color="white", linewidth=3)
    label = f"{length_um * 1000:g} nm" if length_um < 1 else f"{length_um:g} µm"
    ax.text(x + length_px / 2, y - height * 0.03, label, ha="center", color="white", fontsize=9,
            bbox={"facecolor": "black", "alpha": 0.5, "edgecolor": "none", "pad": 1})


def segmentation_figure(result, destination, representative=False, overlay_only=False):
    """Exact analyzed crop, masks and all detected boundaries, including exclusions."""
    with mpl.rc_context(STYLE):
        fig = _figure(7.15, 5)
        axes = np.atleast_1d(fig.subplots(1, 1) if overlay_only else fig.subplots(2, 2)).ravel()
        raw = result.image
        lo, hi = np.percentile(raw, [1, 99])
        if hi <= lo:
            lo, hi = float(raw.min()), float(raw.max()) + 1
        if not overlay_only:
            axes[0].imshow(raw, cmap="gray", vmin=lo, vmax=hi)
            axes[1].imshow(result.threshold_mask, cmap="gray", vmin=0, vmax=1)
            retained_ids = result.pores.loc[result.pores.retained, "Pore_ID"]
            axes[2].imshow(np.isin(result.labels, retained_ids), cmap="gray", vmin=0, vmax=1)
        ax = axes[-1]
        ax.imshow(raw, cmap="gray", vmin=lo, vmax=hi)
        boundaries = find_boundaries(np.pad(result.labels, 1), mode="inner")[1:-1, 1:-1]
        retained_ids = result.pores.loc[result.pores.retained, "Pore_ID"]
        kept = np.isin(result.labels, retained_ids)
        rgba = np.zeros((*raw.shape, 4))
        rgba[boundaries & kept] = [0, 0.9, 0.9, 1]
        rgba[boundaries & ~kept] = [1, 0.45, 0, 1]
        ax.imshow(rgba)
        for i, panel in enumerate(axes):
            panel.set_axis_off()
            _scale_bar(panel, raw.shape, result.pixel_size)
            if not overlay_only:
                panel.text(0.02, 0.98, "ABCD"[i], transform=panel.transAxes, va="top", weight="bold",
                           color="white", bbox={"facecolor": "black", "edgecolor": "none", "pad": 2})
        fig.supxlabel(("Representative image. " if representative else "") +
                      "Cyan: retained boundaries; orange: excluded boundaries", fontsize=8)
        if destination is not None:
            save_figure(fig, destination)
        return fig


def sensitivity_figures(table, output):
    with mpl.rc_context(STYLE):
        metrics = [("N_pores", "Retained pore number"), ("pore_density_um2", "Pore density [pores µm$^{-2}$]"),
                   ("median_equivalent_diameter_nm", "Median equivalent pore diameter [nm]"),
                   ("median_circularity", "Median circularity")]
        for metric, ylabel in metrics:
            if metric not in table or not np.isfinite(table[metric]).any():
                continue
            fig = _figure()
            ax = fig.subplots()
            for _, group in table.groupby("Image_ID"):
                group = group.sort_values("threshold_variation_percent")
                ax.plot(group.threshold_variation_percent, group[metric], "o-", markersize=3,
                        label=f"{group.Condition.iloc[0]} / {group.Image.iloc[0]}")
            ax.set(xlabel="Relative change of both threshold bounds [%]", ylabel=ylabel)
            if table.Image_ID.nunique() <= 8:
                ax.legend(fontsize=7)
            fig.supxlabel("Each line is one SEM image; threshold variants are not replicates", fontsize=8)
            save_figure(fig, Path(output) / metric)
