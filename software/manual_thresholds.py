"""Manual threshold selection for every image of a folder (Tkinter).

For each image the user sets the loose and the restrictive threshold (same
meaning as UI2's ThresholdDialog: low = "zu lose", high = "zu restriktiv"),
the pore polarity and whether the image is usable ("belastbar"). The preview
shows the prepared image (grayscale, FEI data bar removed) either as a whole or
as a 1:1 crop from the centre, with the pore masks overlaid:
  blue   = pore at both thresholds (restrictive mask)
  yellow = pore only at the loose threshold
Every decision is written immediately to a CSV file, so the work can be
interrupted and resumed. The pipeline uses only these stored thresholds.

Run: .venv\\Scripts\\python.exe software\\manual_thresholds.py SOURCE_FOLDER [--store FILE] [--all]
"""
from datetime import datetime
from pathlib import Path
import argparse
import sys
import tkinter as tk
from tkinter import ttk, messagebox

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from PIL import Image, ImageTk
from skimage.filters import threshold_otsu
from hypopy_publication.calibration import read_calibration
from hypopy_publication.results_path import DEFAULT_RESULTS_ROOT
from batch_unthresholded import prepare, discover, LOOSE_RATIO, STRICT_RATIO

DEFAULT_SOURCE = Path(r"E:\Daten Promotion Sicherung\SEM\Auswertungsbilder")
STATUS_OK, STATUS_BAD = "belastbar", "nicht belastbar"


def resolve_source(source=None):
    """Folder given on the command line, else DEFAULT_SOURCE, else ask with a folder dialog."""
    if source:
        return Path(source)
    if DEFAULT_SOURCE.is_dir():
        return DEFAULT_SOURCE
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    chosen = filedialog.askdirectory(title="Ordner mit SEM-TIFFs wählen")
    root.destroy()
    if not chosen:
        sys.exit("Kein Ordner gewählt.")
    return Path(chosen)
COLUMNS = ["Bild", "low", "high", "pores_bright", "Status", "Grund", "Bearbeitet"]
VIEW_W, VIEW_H = 960, 640


def default_store(source):
    return DEFAULT_RESULTS_ROOT / f"Schwellen_{Path(source).name}.csv"


def load(store):
    """{relative image path: {low, high, pores_bright, Status, Grund, Bearbeitet}}"""
    store = Path(store)
    if not store.exists():
        return {}
    table = pd.read_csv(store, dtype={"Grund": str}, keep_default_na=False)
    return {row.Bild: {"low": float(row.low), "high": float(row.high),
                       "pores_bright": str(row.pores_bright).lower() == "true",
                       "Status": row.Status, "Grund": row.Grund, "Bearbeitet": row.Bearbeitet}
            for row in table.itertuples()}


def save(store, entries):
    store = Path(store)
    store.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"Bild": name, **values} for name, values in sorted(entries.items())]
    pd.DataFrame(rows, columns=COLUMNS).to_csv(store, index=False, encoding="utf-8-sig")


def proposal(image):
    """Starting values only: the earlier Otsu-ratio rule (loose 1.249x, restrictive 0.941x Otsu)."""
    otsu = float(threshold_otsu(image.astype(float)))
    return round(LOOSE_RATIO * otsu), round(STRICT_RATIO * otsu)


class ThresholdTool(tk.Tk):
    def __init__(self, source, names, store, entries, start=0, prefill_qc=None):
        super().__init__()
        self.title("HyPoPy – manuelle Schwellen")
        self.source, self.names, self.store, self.entries = Path(source), list(names), Path(store), entries
        self.prefill_qc = prefill_qc or {}
        self.index = start
        self.low, self.high = tk.DoubleVar(), tk.DoubleVar()
        self.bright = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value=STATUS_OK)
        self.reason = tk.StringVar()
        self.view = tk.StringVar(value="gesamt")
        self.show_mask = tk.BooleanVar(value=True)
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.finish)
        self.load_image()
        # Bring the window in front of the editor/terminal it was started from.
        self.lift()
        self.attributes("-topmost", True)
        self.after(800, lambda: self.attributes("-topmost", False))
        self.focus_force()

    # ---------------------------------------------------------------- layout
    def _build(self):
        self.header = ttk.Label(self, font=("Segoe UI", 11, "bold"))
        self.header.pack(fill="x", padx=10, pady=(8, 2))
        self.subheader = ttk.Label(self)
        self.subheader.pack(fill="x", padx=10)
        self.canvas = ttk.Label(self)
        self.canvas.pack(padx=10, pady=6)
        views = ttk.Frame(self)
        views.pack(fill="x", padx=10)
        ttk.Radiobutton(views, text="Gesamtbild", variable=self.view, value="gesamt",
                        command=self.render).pack(side="left")
        ttk.Radiobutton(views, text="Ausschnitt 1:1 (Bildmitte)", variable=self.view, value="crop",
                        command=self.render).pack(side="left", padx=10)
        ttk.Checkbutton(views, text="Masken einblenden (blau: restriktiv, gelb: nur lose)",
                        variable=self.show_mask, command=self.render).pack(side="left", padx=10)
        ttk.Radiobutton(views, text="Poren dunkel", variable=self.bright, value=False,
                        command=self.render).pack(side="right")
        ttk.Radiobutton(views, text="Poren hell", variable=self.bright, value=True,
                        command=self.render).pack(side="right", padx=10)
        sliders = ttk.Frame(self)
        sliders.pack(fill="x", padx=10, pady=4)
        sliders.columnconfigure(1, weight=1)
        self.scales = []
        for row, (text, var) in enumerate((("Lose Schwelle", self.low), ("Restriktive Schwelle", self.high))):
            ttk.Label(sliders, text=text, width=20).grid(row=row, column=0, sticky="w")
            scale = tk.Scale(sliders, variable=var, orient="horizontal", showvalue=True, length=700,
                             command=lambda _=None: self.render())
            scale.grid(row=row, column=1, sticky="ew")
            self.scales.append(scale)
        self.info = ttk.Label(self)
        self.info.pack(fill="x", padx=10)
        qc = ttk.Frame(self)
        qc.pack(fill="x", padx=10, pady=4)
        ttk.Radiobutton(qc, text="belastbar", variable=self.status, value=STATUS_OK).pack(side="left")
        ttk.Radiobutton(qc, text="nicht belastbar, Grund:", variable=self.status,
                        value=STATUS_BAD).pack(side="left", padx=(10, 4))
        ttk.Entry(qc, textvariable=self.reason, width=70).pack(side="left", fill="x", expand=True)
        buttons = ttk.Frame(self)
        buttons.pack(fill="x", padx=10, pady=(4, 10))
        ttk.Button(buttons, text="◀ Zurück", command=lambda: self.step(-1)).pack(side="left")
        ttk.Button(buttons, text="Vorschlag (Otsu-Regel)", command=self.reset_proposal).pack(side="left", padx=10)
        ttk.Button(buttons, text="Speichern & beenden", command=self.finish).pack(side="right")
        ttk.Button(buttons, text="Übernehmen & weiter ▶", command=lambda: self.step(+1)).pack(side="right", padx=10)
        self.bind("<Return>", lambda _: self.step(+1))

    # ---------------------------------------------------------------- data
    def load_image(self):
        name = self.names[self.index]
        path = self.source / name
        self.image, _ = prepare(path)
        scale, _ = read_calibration(path)
        lo, hi = float(self.image.min()), float(self.image.max())
        for s in self.scales:
            s.configure(from_=lo, to=hi, resolution=1 if hi - lo > 255 else 0.5)
        # Display arrays: whole image scaled to the view, and a 1:1 centre crop.
        h, w = self.image.shape
        factor = min(VIEW_W / w, VIEW_H / h, 1.0)
        full = Image.fromarray(self.image.astype(np.float32)).resize(
            (int(w * factor), int(h * factor)), Image.BILINEAR)
        self.full = np.array(full)
        ch, cw = min(h, VIEW_H), min(w, VIEW_W)
        self.crop = self.image[(h - ch) // 2:(h - ch) // 2 + ch, (w - cw) // 2:(w - cw) // 2 + cw].astype(np.float32)
        p1, p99 = np.percentile(self.image, [1, 99])
        self.display_range = (float(p1), float(max(p99, p1 + 1)))
        entry = self.entries.get(name)
        if entry:
            self.low.set(entry["low"]); self.high.set(entry["high"])
            self.bright.set(entry["pores_bright"]); self.status.set(entry["Status"]); self.reason.set(entry["Grund"])
            origin = f"gespeichert am {entry['Bearbeitet']}"
        else:
            low, high = proposal(self.image)
            self.low.set(low); self.high.set(high); self.bright.set(False)
            qc = self.prefill_qc.get(Path(name).name)
            self.status.set(STATUS_BAD if qc else STATUS_OK); self.reason.set(qc or "")
            origin = "Vorschlag (Otsu-Regel), noch nicht bestätigt"
        done = sum(n in self.entries for n in self.names)
        self.header.configure(text=f"Bild {self.index + 1}/{len(self.names)}:  {name}")
        pixel = f"{scale[0] * 1000:.3g} nm/px" if scale else "keine Kalibrierung"
        self.subheader.configure(text=f"{pixel}  |  {self.image.shape[1]}×{self.image.shape[0]} px  |  "
                                      f"Werte {origin}  |  bestätigt: {done}/{len(self.names)}")
        self.render()

    def masks(self, array):
        low, high = self.low.get(), self.high.get()
        if self.bright.get():
            return array >= low, array >= high
        return array <= low, array <= high

    def render(self):
        array = self.full if self.view.get() == "gesamt" else self.crop
        lo, hi = self.display_range
        gray = np.clip((array - lo) / (hi - lo), 0, 1)
        rgb = np.stack([gray] * 3, -1)
        if self.show_mask.get():
            loose, strict = self.masks(array)
            rgb[strict] = 0.5 * rgb[strict] + 0.5 * np.array([0.0, 0.45, 1.0])
            only_loose = loose & ~strict
            rgb[only_loose] = 0.5 * rgb[only_loose] + 0.5 * np.array([1.0, 0.85, 0.0])
        self.photo = ImageTk.PhotoImage(Image.fromarray((rgb * 255).astype(np.uint8)))
        self.canvas.configure(image=self.photo)
        loose, strict = self.masks(self.image)
        text = (f"Porenanteil: lose {loose.mean() * 100:.1f} %   |   restriktiv {strict.mean() * 100:.1f} %"
                f"   |   Mittelschwelle {(self.low.get() + self.high.get()) / 2:.0f}")
        if loose.mean() < strict.mean():
            text += "   ⚠ lose Schwelle erfasst weniger Poren als die restriktive"
        self.info.configure(text=text)

    def store_current(self):
        if self.status.get() == STATUS_BAD and not self.reason.get().strip():
            messagebox.showwarning("Grund fehlt", "Bitte einen Grund für 'nicht belastbar' angeben.", parent=self)
            return False
        self.entries[self.names[self.index]] = {
            "low": self.low.get(), "high": self.high.get(), "pores_bright": self.bright.get(),
            "Status": self.status.get(), "Grund": self.reason.get().strip(),
            "Bearbeitet": datetime.now().strftime("%Y-%m-%d %H:%M")}
        save(self.store, self.entries)
        return True

    # ---------------------------------------------------------------- navigation
    def reset_proposal(self):
        low, high = proposal(self.image)
        self.low.set(low); self.high.set(high)
        self.render()

    def step(self, delta):
        if delta > 0 and not self.store_current():
            return
        new = self.index + delta
        if new >= len(self.names):
            missing = [n for n in self.names if n not in self.entries]
            if not missing:
                messagebox.showinfo("Fertig", "Alle Bilder haben bestätigte Schwellen.", parent=self)
                self.destroy()
                return
            new = self.names.index(missing[0])
        self.index = max(0, new)
        self.load_image()

    def finish(self):
        name = self.names[self.index]
        if name not in self.entries and messagebox.askyesno(
                "Beenden", "Aktuelles Bild übernehmen und speichern?", parent=self):
            if not self.store_current():
                return
        save(self.store, self.entries)
        self.destroy()


def edit(source, store=None, edit_all=False, prefill_qc=None):
    """Open the tool for images without stored thresholds (or all); return the stored entries."""
    source = Path(source)
    store = Path(store) if store else default_store(source)
    images = discover(source)
    names = [name for name, (group, _) in images.items() if group]  # calibrated images only
    entries = {n: e for n, e in load(store).items() if n in names}
    missing = [n for n in names if n not in entries]
    if not names:
        sys.exit(f"Keine kalibrierten TIFFs in {source}")
    if edit_all or missing:
        start = 0 if edit_all or not missing else names.index(missing[0])
        print(f"Schwellen-Fenster geöffnet: {len(missing)} von {len(names)} Bildern offen "
              f"(Speicherort {store}).", flush=True)
        ThresholdTool(source, names, store, entries, start, prefill_qc).mainloop()
    else:
        print(f"Alle {len(names)} Bilder haben bereits Schwellen ({store}). "
              "Mit --all bzw. --edit-thresholds erneut bearbeiten.", flush=True)
        entries = {n: e for n, e in load(store).items() if n in names}
    return entries, store


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, nargs="?",
                        help=f"Ordner mit SEM-TIFFs (Standard: {DEFAULT_SOURCE})")
    parser.add_argument("--store", type=Path, help="CSV file (default: HyPoPy Results/Schwellen_<Ordner>.csv)")
    parser.add_argument("--all", action="store_true", help="Also revisit images that already have thresholds")
    args = parser.parse_args()
    from batch_figure import EXCLUDE
    entries, store = edit(resolve_source(args.source), args.store, args.all, EXCLUDE)
    print(f"{len(entries)} Bilder mit Schwellen in {store}")
