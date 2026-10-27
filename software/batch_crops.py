"""Two segmented cutouts per image of a batch_unthresholded.py run.

For every analysed image: the central third of the analysed field, original SEM
image with the pore segmentation overlaid, once at threshold 1 (loose, "low")
and once at threshold 2 (restrictive, "high"), each with a calibrated scale bar.
The segmentation is the cleaned binary pore mask on which both pore-size
methods (HyPoPy EDM and local thickness) are computed; no watershed.

Output: RESULT/Ausschnitte_Segmentierung/<Gruppe>/<Bild>_Schwelle1_lose.(png|pdf|svg)
                                                  <Bild>_Schwelle2_restriktiv.(png|pdf|svg)

examples() additionally writes, for the cases in ZOOMS (CPT 20 mg), a three-step zoom-in
(same sample position at increasing magnification, last panel cut to 400 x 400 nm):
        RESULT/Beispiele/<Fall>/<Fall>_5_Zoom.(png|pdf|svg)

dissertation_examples() (Abb42-44; user, 2026-10-14) writes, for EXAMPLES["CPT_20mg"] of
DISSERTATION_RUN, the same three images at the dissertation size: one common cutout
(centre of the analysed field, width = central third, aspect 1.42 : 1), 50 nm scale bar lower
right on a grey box, PNG 600 dpi, to DISSERTATION_OUT:
        sem_cpd_20mg_raw.png            (width class half)   -> Abb42
        sem_cpd_20mg_preprocessed.png   (width class half)   -> Abb43
        sem_cpd_20mg_thresholds.png     (width class narrow) -> Abb44: A contours (loose yellow,
                                        restrictive blue, unchanged), B schematic cross-section
                                        (loose = gaps of the top fibril layer, restrictive = only
                                        pores that go through all layers), drawn as vector shapes
Nothing is recalculated: thresholds and preprocessing parameters come from the run table.

Run: start the file directly (VS Code "Run", double-click) -> newest Porenanalyse_* result folder
     and the default image folder (manual_thresholds.DEFAULT_SOURCE);
     or .venv\\Scripts\\python.exe software\\batch_crops.py RESULT_FOLDER SOURCE_FOLDER;
     .venv\\Scripts\\python.exe software\\batch_crops.py --dissertation  -> dissertation_examples()
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.patches  # noqa: F401  (mpl.patches.Circle)
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from skimage.segmentation import find_boundaries
from hypopy_publication.plotting import STYLE, save_figure
from hypopy_publication.calibration import read_calibration
from batch_unthresholded import prepare, prepare_processed, pore_mask, PORES_BRIGHT
from batch_figure import EXCLUDE, concentration

PORE_COLOR = np.array([0.0, 0.70, 1.0])   # pore fill (cyan)
EDGE_COLOR = np.array([1.0, 0.85, 0.0])   # pore outline (yellow)
# Analysis_neu globally switches on constrained layout and tight bounding boxes (white margin);
# borderless images need both off.
NO_LAYOUT = {"figure.constrained_layout.use": False, "savefig.bbox": "standard"}


def scale_bar(ax, width_px, height_px, px_um, fontsize=8):
    """Calibrated bar (about 1/4 of the width) with its label, both on one dark background box."""
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
    target = width_px * px_um * 0.25
    power = 10 ** np.floor(np.log10(target))
    bar = max(v * power for v in (1, 2, 5) if v * power <= target)
    box = AnchoredSizeBar(ax.transData, bar / px_um, f"{bar * 1000:g} nm" if bar < 1 else f"{bar:g} µm",
                          "lower right", pad=0.35, borderpad=0.6, sep=3, color="white", frameon=True,
                          label_top=True, size_vertical=height_px * 0.012, fontproperties={"size": fontsize})
    box.patch.set(facecolor="black", alpha=0.6, edgecolor="none")
    ax.add_artist(box)


def segmentation_overlay(gray, mask):
    rgb = np.stack([gray] * 3, -1)
    rgb[mask] = 0.55 * rgb[mask] + 0.45 * PORE_COLOR
    rgb[find_boundaries(mask, mode="inner")] = EDGE_COLOR
    return rgb


EXAMPLE = "20mg_50nm_350kx_011.tif"  # example image shown with both thresholds

# One example per case for examples(): 4 PNGs each.
EXAMPLES = {"Lyophilisation_20mg": "20mg_50nm_inj_1500x_001.tif",
            "CPT_20mg": "20mg_50nm_350kx_011.tif",
            "CPT_42mg": "42mg_50nm_200kx_003.tif"}
LOOSE_COLOR = np.array([1.0, 0.85, 0.0])    # yellow, as in the threshold window
STRICT_COLOR = np.array([0.0, 0.55, 1.0])   # blue
CIRCLE_COLOR = "red"


def outline(mask, width):
    """Inner boundary of a binary mask, `width` pixels thick."""
    from scipy import ndimage as ndi
    return mask & ~ndi.binary_erosion(mask, iterations=width, border_value=1)


def circle_position(mask, diameter_px):
    """Pore pixel nearest the centre where a disk of the given diameter fits (else widest pore)."""
    from scipy import ndimage as ndi
    edm = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    h, w = mask.shape
    yy, xx = np.indices(mask.shape)
    fits = edm >= 1.2 * diameter_px / 2  # 20 % margin so the circle visibly sits inside the pore
    if not fits.any():
        y, x = np.unravel_index(np.argmax(edm), edm.shape)
        return y, x
    dist = np.where(fits, (yy - h / 2) ** 2 + (xx - w / 2) ** 2, np.inf)
    return np.unravel_index(np.argmin(dist), dist.shape)


def save_png(rgb, px_um, path, circle=None):
    """Image only (no title), calibrated scale bar, PNG at 600 dpi."""
    h, w = rgb.shape[:2]
    with mpl.rc_context({**STYLE, **NO_LAYOUT}):
        fig = Figure(figsize=(3.5, 3.5 * h / w), layout="none")  # borderless image, no layout engine
        FigureCanvasAgg(fig)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(rgb, cmap="gray" if rgb.ndim == 2 else None, vmin=0, vmax=1, interpolation="nearest")
        ax.set_axis_off()
        if circle:
            (y, x), diameter_px = circle
            ax.add_patch(mpl.patches.Circle((x, y), diameter_px / 2, fill=False, color=CIRCLE_COLOR, lw=1.5))
        scale_bar(ax, w, h, px_um)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=600)


def examples(result, source, examples=EXAMPLES):
    """Per case: 1 without preprocessing, 2 with preprocessing, 3 + both threshold contours,
    4 + contours and a circle of the image's HyPoPy pore diameter. PNG only."""
    result, source = Path(result), Path(source)
    table = pd.read_csv(result / "Zusammenfassung_unthresholded.csv")
    out = result / "Beispiele"
    for case, name in examples.items():
        row = table[table.Bild.map(lambda n: Path(n).name) == name]
        if row.empty:
            print(f"Beispiel {name} nicht in den Ergebnissen – übersprungen", flush=True)
            continue
        row = row.iloc[0]
        path = source / row.Bild
        raw, _ = prepare(path)
        processed = prepare_processed(path, row)
        (px_um, _), _ = read_calibration(path)
        bright = bool(row.pores_bright) if "pores_bright" in row and pd.notna(row.pores_bright) else PORES_BRIGHT
        h, w = raw.shape
        sl = (slice(h // 3, h // 3 + h // 3), slice(w // 3, w // 3 + w // 3))

        def gray(image):
            crop = image[sl].astype(float)
            lo, hi = np.percentile(crop, [1, 99])
            return np.clip((crop - lo) / max(hi - lo, 1e-9), 0, 1)

        g_raw, g_pre = gray(raw), gray(processed)
        width = max(1, round(g_pre.shape[1] / 400))  # contour thickness relative to crop size
        rgb = np.stack([g_pre] * 3, -1)
        rgb[outline(pore_mask(processed, row.low, bright)[sl], width)] = LOOSE_COLOR
        rgb[outline(pore_mask(processed, row.high, bright)[sl], width)] = STRICT_COLOR
        diameter_px = row.pore_diameter_um / px_um  # HyPoPy value of this image (mean of both thresholds)
        mid = pore_mask(processed, (row.low + row.high) / 2.0, bright)[sl]
        stem = f"{case}_{path.stem}"
        save_png(g_raw, px_um, out / case / f"{stem}_1_ohne_Vorverarbeitung.png")
        save_png(g_pre, px_um, out / case / f"{stem}_2_mit_Vorverarbeitung.png")
        save_png(rgb, px_um, out / case / f"{stem}_3_Konturen.png")
        save_png(rgb, px_um, out / case / f"{stem}_4_Konturen_Porengroesse.png",
                 circle=(circle_position(mid, diameter_px), diameter_px))
        print(f"{case:20s} {name}   HyPoPy-Durchmesser {row.pore_diameter_um * 1000:.1f} nm", flush=True)
        if case in ZOOMS:
            zoom_figure(out / case / f"{case}_5_Zoom", **ZOOMS[case])
    print("Exported:", out)
    return out


# Zoom-in series per case. "series": same sample position (FEI stage X/Y), increasing magnification,
# same detector (T1), registered to each other; the last panel is cut to ZOOM_FINAL_NM.
# "overview": optional low-magnification image from another session; it is NOT registered, its
# marker shows the field of the next panel at true size in the image centre.
ZOOM_SOURCE = Path(r"E:\Daten Promotion Sicherung\SEM Hydrogel\CPT")
ZOOMS = {"CPT_20mg": {"source": ZOOM_SOURCE, "overview": "20_0_250x_01.tif",
                      "series": ("20mg_50nm_20kx_017.tif", "20mg_50nm_80kx_015.tif", "20mg_50nm_350kx_011.tif")}}
ZOOM_FINAL_NM = 400
ZOOM_COLOR = "#E41A1C"


def locate(low, px_low, high, px_high, fraction=0.35):
    """Centre of image `high` in pixel coordinates of image `low` (same scene, lower magnification):
    the central part of `high`, resampled to the pixel size of `low`, is template-matched in `low`."""
    import cv2
    f = px_high / px_low
    small = cv2.resize(high.astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    ch, cw = max(8, int(h * fraction)), max(8, int(w * fraction))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    score = cv2.matchTemplate(low.astype(np.float32), small[y0:y0 + ch, x0:x0 + cw], cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(score)
    return np.array([y - y0 + h / 2, x - x0 + w / 2]), best


def concentric_squares(frames, caps, final, steps=80):
    """Common centre P and side of every square (all centred on P): square i lies in frame i
    (y0, x0, y1, x1) and is at most caps[i]; the last one has side `final`. P is searched on a grid
    over the last frame and maximises the smallest zoom step s[i] / s[i + 1]."""
    last = frames[-1]
    best = None
    for y in np.linspace(last[0], last[2], steps):
        for x in np.linspace(last[1], last[3], steps):
            room = [2 * min(y - f[0], x - f[1], f[2] - y, f[3] - x) for f in frames]
            sides = [min(c, r) for c, r in zip(caps[:-1], room[:-1])] + [final]
            if room[-1] < final or min(sides) <= 0:
                continue
            step = min(a / b for a, b in zip(sides[:-1], sides[1:]))
            if step > 1 and (best is None or step > best[0]):
                best = (step, np.array([y, x]), sides)
    if best is None:
        raise ValueError("Keine konzentrischen Zoom-Ausschnitte möglich")
    return best[1], best[2]


def magnification(path):
    """'20kx' / '250x' in the file name -> '20.000×' / '250×'."""
    token = next(t.lower() for t in Path(path).stem.split("_")
                 if t.lower().endswith("x") and t.lower().rstrip("x").rstrip("k").isdigit())
    value = int(token.rstrip("x").rstrip("k")) * (1000 if token.endswith("kx") else 1)
    return f"{value:,}".replace(",", ".") + "×"


def field(um):
    if um >= 1000:
        return f"{um / 1000:.1f} mm".replace(".", ",")
    return f"{um:.1f} µm".replace(".", ",") if um >= 1 else f"{um * 1000:.0f} nm"


def zoom_figure(destination, source, series, overview=None, final_nm=ZOOM_FINAL_NM):
    """Square panels A, B, C, ... in a 2-column grid, each zoom step centred: the red square in a panel
    is the field of the next panel. Magnifications and fields go into <destination>_Bildunterschrift.txt."""
    from matplotlib.patches import Rectangle
    paths = [Path(source) / n for n in ((overview,) if overview else ()) + tuple(series)]
    if not all(p.exists() for p in paths):
        print(f"Zoom-Serie übersprungen, Bilder fehlen in {source}", flush=True)
        return
    images = [prepare(p)[0].astype(float) for p in paths]
    px = [read_calibration(p)[0][0] for p in paths]  # µm/px
    first = 1 if overview else 0  # first registered image; its pixels are the common coordinates
    # pixel (y, x) of image i corresponds to offset[i] + (y, x) * scale[i] in pixels of image `first`
    scale = [p / px[first] for p in px]
    offset = {first: np.zeros(2)}
    for i in range(first + 1, len(images)):
        centre, score = locate(images[i - 1], px[i - 1], images[i], px[i])
        offset[i] = offset[i - 1] + centre * scale[i - 1] - np.array(images[i].shape) / 2 * scale[i]
        print(f"      {paths[i].name} in {paths[i - 1].name}: Korrelation {score:.2f}", flush=True)
    chain = range(first, len(images))
    frames = [np.r_[offset[i], offset[i] + np.array(images[i].shape) * scale[i]] for i in chain]
    centre, sides = concentric_squares(frames, [min(images[i].shape) * scale[i] for i in chain],
                                       final_nm / 1000 / px[first])
    # per panel: top-left (y, x) and side of the cut, in its own pixels
    cuts = [((centre - offset[i]) / scale[i] - s / scale[i] / 2, s / scale[i]) for i, s in zip(chain, sides)]
    if overview:
        side = min(images[0].shape)
        cuts.insert(0, ((np.array(images[0].shape) - side) / 2, side))
    fields_um = [s * p for (_, s), p in zip(cuts, px)]

    with mpl.rc_context({**STYLE, **NO_LAYOUT}):  # panels are placed by hand
        size, gap, cols = 3.0, 0.06, 2
        rows = -(-len(paths) // cols)
        width, height = cols * size + (cols - 1) * gap, rows * size + (rows - 1) * gap
        fig = Figure(figsize=(width, height), layout="none")
        FigureCanvasAgg(fig)
        for i, path in enumerate(paths):
            r, c = divmod(i, cols)
            ax = fig.add_axes([c * (size + gap) / width, 1 - ((r + 1) * size + r * gap) / height,
                               size / width, size / height])
            k = int(round(cuts[i][1]))
            ys, xs = np.clip(np.round(cuts[i][0]).astype(int), 0, np.array(images[i].shape) - k)
            crop = images[i][ys:ys + k, xs:xs + k]
            lo, hi = np.percentile(crop, [1, 99])
            ax.imshow(np.clip((crop - lo) / max(hi - lo, 1e-9), 0, 1), cmap="gray", vmin=0, vmax=1,
                      interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if i + 1 < len(paths):  # field of the next panel, centred
                inner = fields_um[i + 1] / px[i]
                ax.add_patch(Rectangle(((k - inner) / 2 - 0.5, (k - inner) / 2 - 0.5), inner, inner, fill=False,
                                       color=ZOOM_COLOR, lw=1.2))
            ax.set_xlim(-0.5, k - 0.5); ax.set_ylim(k - 0.5, -0.5)
            scale_bar(ax, k, k, px[i])
            ax.text(0.03, 0.97, "ABCDEFGH"[i], transform=ax.transAxes, ha="left", va="top", color="white",
                    fontsize=11, fontweight="bold",
                    bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none", "pad": 2})
        save_figure(fig, destination)

    lines = ["Zoom-Serie (REM). Rote Rahmen: Bildausschnitt des jeweils nächsten Panels, konzentrisch."]
    for i, path in enumerate(paths):
        note = ("; andere Aufnahmesitzung, Lage von B in A nicht registriert: Rahmen = "
                "Größe von B in der Bildmitte") if overview and i == 0 else ""
        lines.append(f"{'ABCDEFGH'[i]}: {magnification(path)}, Bildausschnitt {field(fields_um[i])} "
                     f"({path.name}{note})")
    Path(str(destination) + "_Bildunterschrift.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join("      " + line for line in lines), flush=True)
    print(f"      Zoom-Serie: {destination}", flush=True)


# ── Dissertation versions of the CPD example (Abb42-44) ────────────────────────
DISSERTATION_RUN = Path(r"E:\PhD Data Analysis\SPT 2025 II\Visualizations\PhD Dis Bilder\Experiments and Results - Data"
                        r"\HyPoPy Results\Porenanalyse_Auswertungsbilder_20261008_205336")
DISSERTATION_OUT = Path(r"E:\PhD Data Analysis\SPT 2025 II\Visualizations\PhD Dis Bilder\Experiments and Results - Data"
                        r"\SEM_Pore_Analysis")
DISSERTATION_CASE = "CPT_20mg"
CUTOUT_RATIO = 1.42                 # width : height (Styleguide v2, section 9)
SCALEBAR_NM = 50.0                  # user, 2026-10-14
WIDTH_HALF_IN, WIDTH_NARROW_IN = 3.07, 4.72
SCHEMATIC_WIDTH_IN = 1.65           # panel B of Abb44; panel A takes the rest of the narrow width
FONT = {"font.family": "sans-serif", "font.sans-serif": ["Open Sans", "Arial", "DejaVu Sans"]}


def _grey_scale_bar(ax, px_um, height_px, fontsize=8):
    """SCALEBAR_NM bar, label above, white on a grey box, lower right."""
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
    box = AnchoredSizeBar(ax.transData, SCALEBAR_NM / 1000 / px_um, f"{SCALEBAR_NM:g} nm", "lower right",
                          pad=0.35, borderpad=0.5, sep=2, color="white", frameon=True, label_top=True,
                          size_vertical=height_px * 0.015, fontproperties={"size": fontsize})
    box.patch.set(facecolor="#555555", alpha=0.85, edgecolor="none")
    ax.add_artist(box)


def _panel_label(ax, letter, color="white"):
    ax.text(0.03, 0.97, letter, transform=ax.transAxes, ha="left", va="top", color=color,
            fontsize=10, fontweight="bold")


def draw_threshold_schematic(ax):
    """Cross-section through three fibril layers (top = brightest in SEM). Loose threshold: every gap of
    the top layer is a pore (yellow); restrictive threshold: only the pore open through all layers (blue)."""
    from matplotlib.patches import Circle, Rectangle
    r = 0.36
    layers = [(5.0, [0.8, 2.6, 4.0, 6.6, 8.4, 9.9], "0.92"),    # top layer
              (3.6, [0.3, 2.9, 7.0, 9.3], "0.62"),
              (2.2, [1.2, 4.3, 6.4, 8.2], "0.38")]
    ax.add_patch(Rectangle((-0.6, 1.2), 11.2, 4.8, facecolor="0.12", edgecolor="none", zorder=0))
    for y, xs, grey in layers:
        for x in xs:
            ax.add_patch(Circle((x, y), r, facecolor=grey, edgecolor="none", zorder=2))
    top = sorted(layers[0][1])
    for a, b in zip(top[:-1], top[1:]):            # loose: gaps of the top layer
        ax.plot([a + r, b - r], [5.75, 5.75], color=tuple(LOOSE_COLOR), lw=1.6, solid_capstyle="butt", zorder=3)
    lo, hi = 4.3 + r, 6.4 - r                       # restrictive: open through all layers
    ax.add_patch(Rectangle((lo, 1.45), hi - lo, 4.05, fill=False, edgecolor=tuple(STRICT_COLOR), lw=1.2,
                           ls=(0, (3, 2)), zorder=3))
    ax.annotate("", xy=(5.35, 6.3), xytext=(5.35, 7.2),
                arrowprops={"arrowstyle": "-|>", "mutation_scale": 9, "lw": 1.0, "color": "black"})
    ax.text(5.6, 6.75, "SEM", ha="left", va="center", fontsize=7)
    ax.plot([-0.5, 0.9], [0.15, 0.15], color=tuple(LOOSE_COLOR), lw=1.6, solid_capstyle="butt")
    ax.text(1.3, 0.15, "Loose threshold:\ngaps in the top layer", ha="left", va="center", fontsize=7,
            linespacing=1.1)
    ax.plot([-0.5, 0.9], [-2.0, -2.0], color=tuple(STRICT_COLOR), lw=1.2, ls=(0, (3, 2)))
    ax.text(1.3, -2.0, "Restrictive threshold:\nthrough-going pores", ha="left", va="center", fontsize=7,
            linespacing=1.1)
    ax.set_xlim(-0.7, 10.7)
    ax.set_ylim(-3.0, 7.4)
    ax.set_aspect("equal")
    ax.set_axis_off()


def dissertation_examples(result=DISSERTATION_RUN, source=None, case=DISSERTATION_CASE):
    """Abb42-44: raw, preprocessed and contour image of one example at one common 1.42 : 1 cutout."""
    from manual_thresholds import resolve_source
    result, source = Path(result), resolve_source(source)
    name = EXAMPLES[case]
    table = pd.read_csv(result / "Zusammenfassung_unthresholded.csv")
    row = table[table.Bild.map(lambda n: Path(n).name) == name]
    if row.empty:
        raise ValueError(f"{name} not in {result}")
    row = row.iloc[0]
    path = source / row.Bild
    raw, _ = prepare(path)
    processed = prepare_processed(path, row)
    (px_um, _), _ = read_calibration(path)
    bright = bool(row.pores_bright) if "pores_bright" in row and pd.notna(row.pores_bright) else PORES_BRIGHT
    h, w = raw.shape
    cw = w // 3                                     # width of the former central-third cutout
    ch = int(round(cw / CUTOUT_RATIO))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    sl = (slice(y0, y0 + ch), slice(x0, x0 + cw))

    def gray(image):
        crop = image[sl].astype(float)
        lo, hi = np.percentile(crop, [1, 99])
        return np.clip((crop - lo) / max(hi - lo, 1e-9), 0, 1)

    g_raw, g_pre = gray(raw), gray(processed)
    width = max(1, round(g_pre.shape[1] / 400))
    rgb = np.stack([g_pre] * 3, -1)
    rgb[outline(pore_mask(processed, row.low, bright)[sl], width)] = LOOSE_COLOR
    rgb[outline(pore_mask(processed, row.high, bright)[sl], width)] = STRICT_COLOR
    DISSERTATION_OUT.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({**STYLE, **NO_LAYOUT, **FONT}):
        for image, stem in ((g_raw, "sem_cpd_20mg_raw"), (g_pre, "sem_cpd_20mg_preprocessed")):
            fig = Figure(figsize=(WIDTH_HALF_IN, WIDTH_HALF_IN / CUTOUT_RATIO), layout="none")
            FigureCanvasAgg(fig)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_axis_off()
            _grey_scale_bar(ax, px_um, ch)
            fig.savefig(DISSERTATION_OUT / f"{stem}.png", dpi=600)
        wa = WIDTH_NARROW_IN - SCHEMATIC_WIDTH_IN
        ha = wa / CUTOUT_RATIO
        fig = Figure(figsize=(WIDTH_NARROW_IN, ha), layout="none")
        FigureCanvasAgg(fig)
        ax = fig.add_axes([0, 0, wa / WIDTH_NARROW_IN, 1])
        ax.imshow(rgb, interpolation="nearest")
        ax.set_axis_off()
        _grey_scale_bar(ax, px_um, ch)
        _panel_label(ax, "A")
        ax_b = fig.add_axes([(wa + 0.05) / WIDTH_NARROW_IN, 0, (SCHEMATIC_WIDTH_IN - 0.05) / WIDTH_NARROW_IN, 1])
        draw_threshold_schematic(ax_b)
        _panel_label(ax_b, "B", color="black")
        fig.savefig(DISSERTATION_OUT / "sem_cpd_20mg_thresholds.png", dpi=600)
    print(f"{name}: cutout {cw} x {ch} px = {cw * px_um * 1000:.0f} x {ch * px_um * 1000:.0f} nm "
          f"(x {x0}-{x0 + cw}, y {y0}-{y0 + ch} of {w} x {h} px), pixel {px_um * 1000:.3f} nm; "
          f"thresholds low {row.low:g}, high {row.high:g}; display percentiles 1-99 per image")
    print("Exported:", DISSERTATION_OUT)


def main(result, source, example=EXAMPLE):
    """Two cutouts (threshold 1 and 2) of one example image, or of every image if example=None."""
    result, source = Path(result), Path(source)
    table = pd.read_csv(result / "Zusammenfassung_unthresholded.csv")
    table = table[table.Gruppe != "ausgeschlossen"]
    if example:
        table = table[table.Bild.map(lambda n: Path(n).name) == example]
        if table.empty:
            raise ValueError(f"Beispielbild {example} nicht in den Ergebnissen")
    out = result / ("Beispiel_Segmentierung" if example else "Ausschnitte_Segmentierung")
    for _, row in table.iterrows():
        path = source / row.Bild
        image = prepare_processed(path, row)
        (px_um, _), _ = read_calibration(path)
        bright = bool(row.pores_bright) if "pores_bright" in row and pd.notna(row.pores_bright) else PORES_BRIGHT
        h, w = image.shape
        sl = (slice(h // 3, h // 3 + h // 3), slice(w // 3, w // 3 + w // 3))
        crop = image[sl].astype(float)
        lo, hi = np.percentile(crop, [1, 99])
        gray = np.clip((crop - lo) / max(hi - lo, 1e-9), 0, 1)
        qc = row.QC if "QC" in row and pd.notna(row.QC) else EXCLUDE.get(path.name, "ok")
        group = f"{row.Gruppe} {concentration(path.name)}"
        for index, label, threshold in ((1, "lose", row.low), (2, "restriktiv", row.high)):
            mask = pore_mask(image, threshold, bright)
            with mpl.rc_context(STYLE):
                fig = Figure(figsize=(3.5, 2.7), layout="constrained")
                FigureCanvasAgg(fig)
                ax = fig.subplots()
                ax.imshow(segmentation_overlay(gray, mask[sl]), interpolation="nearest")
                ax.set_axis_off()
                scale_bar(ax, gray.shape[1], gray.shape[0], px_um)
                status = "" if qc == "ok" else "  (nicht belastbar)"
                ax.set_title(f"{path.stem}{status}\nSchwelle {index} ({label}) = {threshold:.0f}   |   "
                             f"Porenanteil {mask.mean() * 100:.0f} %", fontsize=6.5, loc="left")
                folder = out if example else out / group.replace(" ", "_")
                save_figure(fig, folder / f"{path.stem}_Schwelle{index}_{label}")
        print(f"{group:12s} {path.name}", flush=True)
    print("Exported:", out)


if __name__ == "__main__":
    if sys.argv[1:] == ["--dissertation"]:
        dissertation_examples()
        sys.exit(0)
    from batch_unthresholded import latest_result
    from manual_thresholds import resolve_source
    args = sys.argv[1:]
    result = Path(args[0]) if args else latest_result()
    source = resolve_source(args[1] if len(args) > 1 else None)
    print(f"Ergebnisordner: {result}\nBildordner:     {source}", flush=True)
    main(result, source)
    examples(result, source)
