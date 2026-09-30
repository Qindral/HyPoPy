"""Tkinter publication workflow embedded in the existing HyPoPy interface."""

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import json
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from .settings import AnalysisSettings
from .workflow import analyze_image, load_image, run_batch


class PublicationWindow(tk.Toplevel):
    def __init__(self, master, initial_paths=(), busy_callback=None):
        super().__init__(master)
        self.title("HyPoPy — Publication analysis")
        self.geometry("1150x850")
        self.entries = {}
        self.selected = None
        self.busy = False
        self.busy_callback = busy_callback
        self.messages = queue.Queue()
        self.canvas = None
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._build()
        self.add_paths(initial_paths)
        self.after(100, self.poll)

    def _build(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=8, pady=5)
        self.controls = []
        for text, command in (("Add SEM images", self.add_files), ("Load manifest", self.load_manifest),
                              ("Save manifest", self.save_manifest), ("Remove selected", self.remove_selected)):
            button = ttk.Button(bar, text=text, command=command)
            button.pack(side="left", padx=3)
            self.controls.append(button)
        self.tree = ttk.Treeview(self, columns=("image", "condition", "sample", "threshold"), show="headings", height=6, selectmode="browse")
        for name, width in (("image", 380), ("condition", 180), ("sample", 180), ("threshold", 250)):
            self.tree.heading(name, text=name.capitalize())
            self.tree.column(name, width=width)
        self.tree.pack(fill="x", padx=8)
        self.tree.bind("<<TreeviewSelect>>", self.select)
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=5)
        edit = ttk.Frame(self.notebook)
        self.preview = ttk.Frame(self.notebook)
        summary = ttk.Frame(self.notebook)
        self.notebook.add(edit, text="Image settings")
        self.notebook.add(self.preview, text="Segmentation validation")
        self.notebook.add(summary, text="Image summaries / QC")
        self.summary_text = tk.Text(summary, wrap="none")
        yscroll = ttk.Scrollbar(summary, orient="vertical", command=self.summary_text.yview)
        xscroll = ttk.Scrollbar(summary, orient="horizontal", command=self.summary_text.xview)
        self.summary_text.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        yscroll.pack(side="right", fill="y")
        xscroll.pack(side="bottom", fill="x")
        self.summary_text.pack(fill="both", expand=True)
        self.vars = {}
        fields = [("condition", "Condition"), ("sample", "Sample ID (optional)"),
                  ("threshold_min", "Threshold min"), ("threshold_max", "Threshold max"),
                  ("pixel_size_x_um", "X µm/px (blank: metadata)"), ("pixel_size_y_um", "Y µm/px (blank: metadata)"),
                  ("min_area_px", "Minimum pore area [px²]"), ("max_area_px", "Maximum area [px²] (optional)"),
                  ("peak_footprint_px", "Peak footprint [px] (blank: auto)"), ("gaussian_sigma_px", "Gaussian sigma [px]"),
                  ("crop_bottom_px", "Crop bottom rows [px]"), ("excluded_pore_ids", "Exclude pore IDs (comma separated)")]
        for i, (name, label) in enumerate(fields):
            row, col = divmod(i, 2)
            ttk.Label(edit, text=label).grid(row=row, column=col * 2, sticky="w", padx=7, pady=5)
            self.vars[name] = tk.StringVar()
            widget = ttk.Entry(edit, textvariable=self.vars[name], width=27)
            widget.grid(row=row, column=col * 2 + 1, sticky="ew", padx=7)
            self.controls.append(widget)
        row = len(fields) // 2
        ttk.Label(edit, text="Threshold semantics").grid(row=row, column=0, sticky="w", padx=7)
        self.vars["threshold_mode"] = tk.StringVar(value="range")
        mode = ttk.Combobox(edit, textvariable=self.vars["threshold_mode"], values=("range", "midpoint", "binary"), state="readonly")
        mode.grid(row=row, column=1, sticky="w", padx=7)
        self.controls.append(mode)
        for i, (name, label, default) in enumerate([
            ("pores_bright", "Bright pores (midpoint mode only)", False),
            ("exclude_border", "Exclude border pores", True),
            ("cleanup", "Legacy 3×3 close/open cleanup", False),
            ("representative", "Use as representative image (manual)", False),
            ("sensitivity", "Sensitivity: −10, −5, 0, +5, +10%", False),
        ]):
            self.vars[name] = tk.BooleanVar(value=default)
            check = ttk.Checkbutton(edit, text=label, variable=self.vars[name])
            check.grid(row=row + 1 + i // 2, column=(i % 2) * 2, columnspan=2, sticky="w", padx=7, pady=5)
            self.controls.append(check)
        ttk.Label(edit, text="Range selects min ≤ intensity ≤ max. Midpoint matches the legacy dark/bright threshold.\n"
                  "No calibration: physical measurements remain unavailable. Crop any SEM annotation strip before analysis.\n"
                  "Pores are nested within images and samples; no inferential tests are performed.",
                  wraplength=1000).grid(row=row + 5, column=0, columnspan=4, sticky="w", padx=7, pady=10)
        self.status = tk.StringVar(value="Add images, inspect settings, preview segmentation, then export.")
        ttk.Label(self, textvariable=self.status, wraplength=1100).pack(fill="x", padx=8, pady=5)
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=8, pady=8)
        for text, command in (("Apply settings to selected", self.apply),
                              ("Preview selected image", self.preview_selected),
                              ("Analyze all + export tables and figures", self.export)):
            button = ttk.Button(bar, text=text, command=command)
            button.pack(side="left", padx=4)
            self.controls.append(button)

    def add_files(self):
        self.add_paths(filedialog.askopenfilenames(parent=self, filetypes=[("SEM images", "*.tif *.tiff *.png *.jpg *.jpeg"), ("All files", "*.*")]))

    def add_paths(self, paths):
        for path in paths:
            path = str(Path(path).resolve())
            if path in self.entries:
                continue
            try:
                raw, _, _ = load_image(path)
                settings = AnalysisSettings(threshold_min=float(raw.min()), threshold_max=float(np.percentile(raw, 30)))
                self.entries[path] = {"path": path, "condition": "Unspecified", "sample": None, "settings": asdict(settings)}
                self.tree.insert("", "end", iid=path, values=(Path(path).name, "Unspecified", "", f"{settings.threshold_min:g} .. {settings.threshold_max:g}"))
            except Exception as exc:
                messagebox.showerror("Image could not be loaded", f"{path}\n{exc}", parent=self)
        if self.entries and not self.selected:
            self.tree.selection_set(next(iter(self.entries)))

    def select(self, event=None):
        if self.busy:
            return
        selected = self.tree.selection()
        if not selected or selected[0] == self.selected:
            return
        if self.selected and not self.apply():
            self.tree.selection_set(self.selected)
            return
        self.selected = selected[0]
        entry = self.entries[self.selected]
        values = {**entry["settings"], "condition": entry["condition"], "sample": entry.get("sample")}
        for name, variable in self.vars.items():
            if name == "sensitivity":
                variable.set(bool(values.get("sensitivity_percent")))
            elif name == "excluded_pore_ids":
                variable.set(",".join(map(str, values.get(name, []))))
            else:
                value = values.get(name)
                variable.set("" if value is None else value)

    def apply(self):
        if not self.selected:
            return True
        try:
            settings = dict(self.entries[self.selected]["settings"])
            for name in ("threshold_min", "threshold_max", "gaussian_sigma_px"):
                settings[name] = float(self.vars[name].get())
            for name in ("min_area_px", "crop_bottom_px"):
                settings[name] = int(self.vars[name].get())
            for name in ("max_area_px", "peak_footprint_px", "pixel_size_x_um", "pixel_size_y_um"):
                text = self.vars[name].get().strip()
                settings[name] = (float(text) if name.startswith("pixel") else int(text)) if text else None
            for name in ("exclude_border", "pores_bright", "cleanup", "representative", "threshold_mode"):
                settings[name] = self.vars[name].get()
            settings["excluded_pore_ids"] = [int(v.strip()) for v in self.vars["excluded_pore_ids"].get().split(",") if v.strip()]
            # Preserve custom manifest variations unless the checkbox is toggled off.
            settings["sensitivity_percent"] = (settings.get("sensitivity_percent") or [-10, -5, 0, 5, 10]) if self.vars["sensitivity"].get() else []
            AnalysisSettings(**settings).validate()
            entry = self.entries[self.selected]
            entry.update(condition=self.vars["condition"].get().strip() or "Unspecified",
                         sample=self.vars["sample"].get().strip() or None, settings=settings)
            self.tree.item(self.selected, values=(Path(self.selected).name, entry["condition"], entry["sample"] or "",
                                                 f"{settings['threshold_min']:g} .. {settings['threshold_max']:g} ({settings['threshold_mode']})"))
            return True
        except Exception as exc:
            messagebox.showerror("Invalid settings", str(exc), parent=self)
            return False

    def remove_selected(self):
        if self.selected:
            self.tree.delete(self.selected)
            del self.entries[self.selected]
            self.selected = None
            if self.entries:
                self.tree.selection_set(next(iter(self.entries)))

    def load_manifest(self):
        path = filedialog.askopenfilename(parent=self, filetypes=[("JSON manifest", "*.json")])
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            entries = data["images"] if isinstance(data, dict) else data
            for entry in entries:
                image_path = Path(entry["path"])
                if not image_path.is_absolute():
                    image_path = Path(path).resolve().parent / image_path
                image_path = str(image_path.resolve())
                settings = asdict(AnalysisSettings(**entry.get("settings", {})).validate())
                self.add_paths([image_path])
                if image_path in self.entries:
                    self.entries[image_path] = {"path": image_path, "condition": entry.get("condition", "Unspecified"), "sample": entry.get("sample"), "settings": settings}
                    self.tree.item(image_path, values=(Path(image_path).name, entry.get("condition", "Unspecified"), entry.get("sample") or "", f"{settings['threshold_min']} .. {settings['threshold_max']}"))
            self.selected = None
            self.select()
        except Exception as exc:
            messagebox.showerror("Manifest error", str(exc), parent=self)

    def save_manifest(self):
        if not self.apply():
            return
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".json", initialfile="images.json")
        if path:
            Path(path).write_text(json.dumps({"images": list(self.entries.values())}, indent=2), encoding="utf-8")

    def start_job(self, function, kind):
        self.busy = True
        if self.busy_callback:
            self.busy_callback(True)
        for widget in self.controls:
            widget.configure(state="disabled")
        self.status.set("Analyzing…")

        def worker():
            try:
                self.messages.put((kind, function()))
            except Exception as exc:
                self.messages.put(("error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def preview_selected(self):
        if not self.selected or not self.apply():
            return
        entry = json.loads(json.dumps(self.entries[self.selected]))
        self.start_job(lambda: analyze_image(entry["path"], AnalysisSettings(**entry["settings"]), entry["condition"], entry["sample"]), "preview")

    def export(self):
        if not self.entries or not self.apply():
            return
        parent = filedialog.askdirectory(parent=self, title="Select parent folder for a new HyPoPy_Results folder")
        if not parent:
            return
        output = Path(parent) / ("HyPoPy_Results_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        entries = json.loads(json.dumps(list(self.entries.values())))
        self.start_job(lambda: run_batch(entries, output, progress=lambda msg: self.messages.put(("progress", msg))), "export")

    def poll(self):
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "progress":
                    self.status.set(value)
                    continue
                self.busy = False
                if self.busy_callback:
                    self.busy_callback(False)
                for widget in self.controls:
                    widget.configure(state="readonly" if isinstance(widget, ttk.Combobox) else "normal")
                if kind == "error":
                    self.status.set("Analysis failed; inspect the error and settings.")
                    messagebox.showerror("Publication analysis failed", value, parent=self)
                elif kind == "preview":
                    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
                    from .plotting import segmentation_figure
                    if self.canvas:
                        self.canvas.get_tk_widget().destroy()
                        self.canvas.figure.clear()
                    fig = segmentation_figure(value, None)
                    self.canvas = FigureCanvasTkAgg(fig, master=self.preview)
                    self.canvas.draw()
                    self.canvas.get_tk_widget().pack(fill="both", expand=True)
                    self.notebook.select(self.preview)
                    s = value.summary
                    self.status.set(f"Detected {s['N_detected']}; excluded {s['N_excluded']}; retained {s['N_pores']}. "
                                    f"Calibration: {s['calibration_source']}. QC: {s['QC_flags'] or 'no flags'}")
                    self.summary_text.delete("1.0", "end")
                    self.summary_text.insert("end", "\n".join(f"{key}: {val}" for key, val in s.items()))
                else:
                    self.status.set(f"Export complete: {value['output']}")
                    self.summary_text.delete("1.0", "end")
                    columns = ["Condition", "Sample", "Image", "N_detected", "N_excluded", "N_pores", "pore_density_um2", "median_equivalent_diameter_nm", "QC_flags"]
                    self.summary_text.insert("end", value["images"][columns].to_string(index=False))
                    self.notebook.select(2)
        except queue.Empty:
            pass
        self.after(100, self.poll)

    def close(self):
        if self.busy:
            self.status.set("Please let the running analysis finish before closing this window.")
            return
        self.destroy()
