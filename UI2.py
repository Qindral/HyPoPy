# -*- coding: utf-8 -*-
"""
Created on Wed Mar 20 13:19:31 2024

@author: jhahn
"""
import os
import os
import tkinter as tk
<<<<<<< Updated upstream
from tkinter import filedialog
# from tkinter import ttk
=======
from tkinter import filedialog, messagebox
>>>>>>> Stashed changes
import threading
import numpy as np
from PIL import Image, ImageTk
import numpy as np
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
import Analysis_neu

class ThresholdDialog(tk.Toplevel):
    def __init__(self, master, image_array):
        super().__init__(master)
        self.title("Threshold Auswahl")
        self.resizable(False, False)
        self.result = None

        self.image_array = image_array
        self.min_val = int(np.min(image_array))
        self.max_val = int(np.max(image_array))

        p30, p70 = np.percentile(image_array, [30, 70])
        self.low_var = tk.IntVar(value=int(p30))
        self.high_var = tk.IntVar(value=int(p70))
        # Default background = white (pores dark)
        self.pores_bright = tk.BooleanVar(value=False)

        self.preview_array = self._make_preview_array(image_array)
        self._build_ui()
        self.update_preview()

    def _make_preview_array(self, image_array, max_side=256):
        h, w = image_array.shape[:2]
        scale = min(1.0, float(max_side) / float(max(h, w)))
        if scale >= 1.0:
            return image_array
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = Image.fromarray(image_array)
        img = img.resize((new_w, new_h), Image.BILINEAR)
        return np.array(img)

    def _build_ui(self):
        controls = tk.Frame(self)
        controls.pack(padx=10, pady=10, fill=tk.X)

        tk.Label(controls, text="Threshold (zu lose)").grid(row=0, column=0, sticky="w")
        self.low_scale = tk.Scale(
            controls, from_=self.min_val, to=self.max_val,
            orient=tk.HORIZONTAL, variable=self.low_var, command=lambda _=None: self.update_preview()
        )
        self.low_scale.grid(row=1, column=0, sticky="we", padx=5)

        tk.Label(controls, text="Threshold (zu restriktiv)").grid(row=0, column=1, sticky="w")
        self.high_scale = tk.Scale(
            controls, from_=self.min_val, to=self.max_val,
            orient=tk.HORIZONTAL, variable=self.high_var, command=lambda _=None: self.update_preview()
        )
        self.high_scale.grid(row=1, column=1, sticky="we", padx=5)

        bg_frame = tk.Frame(self)
        bg_frame.pack(padx=10, pady=(0, 10), fill=tk.X)
        tk.Label(bg_frame, text="Hintergrund:").pack(side=tk.LEFT)
        tk.Radiobutton(bg_frame, text="Pores bright (white)", variable=self.pores_bright, value=True, command=self.update_preview).pack(side=tk.LEFT, padx=5)
        tk.Radiobutton(bg_frame, text="Pores dark (black)", variable=self.pores_bright, value=False, command=self.update_preview).pack(side=tk.LEFT, padx=5)

        self.info_label = tk.Label(self, text="")
        self.info_label.pack(padx=10, pady=(0, 10))

        previews = tk.Frame(self)
        previews.pack(padx=10, pady=(0, 10))

        self.preview_loose = tk.Label(previews, text="zu lose", compound=tk.TOP, fg="green")
        self.preview_current = tk.Label(previews, text="original", compound=tk.TOP)
        self.preview_strict = tk.Label(previews, text="zu restriktiv", compound=tk.TOP, fg="red")

        self.preview_loose.grid(row=0, column=0, padx=5)
        self.preview_current.grid(row=0, column=1, padx=5)
        self.preview_strict.grid(row=0, column=2, padx=5)

        buttons = tk.Frame(self)
        buttons.pack(padx=10, pady=10)
        tk.Button(buttons, text="OK", command=self.on_ok).pack(side=tk.LEFT, padx=5)
        tk.Button(buttons, text="Abbrechen", command=self.on_cancel).pack(side=tk.LEFT, padx=5)

    def _make_mask_image(self, threshold):
        if self.pores_bright.get():
            mask = self.preview_array >= threshold
        else:
            mask = self.preview_array <= threshold
        mask_img = (mask.astype(np.uint8) * 255)
        img = Image.fromarray(mask_img).convert("L")
        return ImageTk.PhotoImage(img)

    def _make_original_image(self):
        arr = self.preview_array.astype(np.float32)
        p1, p99 = np.percentile(arr, [1, 99])
        if p99 <= p1:
            p1, p99 = float(np.min(arr)), float(np.max(arr))
        arr = np.clip(arr, p1, p99)
        if p99 > p1:
            arr = (arr - p1) / (p99 - p1)
        arr = (arr * 255.0).astype(np.uint8)
        img = Image.fromarray(arr, mode="L")
        return ImageTk.PhotoImage(img)

    def update_preview(self):
        loose = int(self.low_var.get())
        strict = int(self.high_var.get())
        mid = int((loose + strict) / 2)
        self.info_label.config(text=f"Aktuell: {loose} .. {strict} (mid={mid})")

        self._img_loose = self._make_mask_image(loose)
        self._img_original = self._make_original_image()
        self._img_strict = self._make_mask_image(strict)

        self.preview_loose.configure(image=self._img_loose)
        self.preview_current.configure(image=self._img_original)
        self.preview_strict.configure(image=self._img_strict)

    def on_ok(self):
        self.result = {
            "low": int(self.low_var.get()),
            "high": int(self.high_var.get()),
            "pores_bright": bool(self.pores_bright.get())
        }
        self.destroy()

    def on_cancel(self):
        self.result = None
        self.destroy()

class ThresholdDialog(tk.Toplevel):
    def __init__(self, master, image_array):
        super().__init__(master)
        self.title("Threshold Auswahl")
        self.resizable(False, False)
        self.result = None

        self.image_array = image_array
        self.min_val = int(np.min(image_array))
        self.max_val = int(np.max(image_array))

        p30, p70 = np.percentile(image_array, [30, 70])
        self.low_var = tk.IntVar(value=int(p30))
        self.high_var = tk.IntVar(value=int(p70))
        # Default background = white (pores dark)
        self.pores_bright = tk.BooleanVar(value=False)

        self.preview_array = self._make_preview_array(image_array)
        self._build_ui()
        self.update_preview()

    def _make_preview_array(self, image_array, max_side=256):
        h, w = image_array.shape[:2]
        scale = min(1.0, float(max_side) / float(max(h, w)))
        if scale >= 1.0:
            return image_array
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = Image.fromarray(image_array)
        img = img.resize((new_w, new_h), Image.BILINEAR)
        return np.array(img)

    def _build_ui(self):
        controls = tk.Frame(self)
        controls.pack(padx=10, pady=10, fill=tk.X)

        tk.Label(controls, text="Threshold (zu lose)").grid(row=0, column=0, sticky="w")
        self.low_scale = tk.Scale(
            controls, from_=self.min_val, to=self.max_val,
            orient=tk.HORIZONTAL, variable=self.low_var, command=lambda _=None: self.update_preview()
        )
        self.low_scale.grid(row=1, column=0, sticky="we", padx=5)

        tk.Label(controls, text="Threshold (zu restriktiv)").grid(row=0, column=1, sticky="w")
        self.high_scale = tk.Scale(
            controls, from_=self.min_val, to=self.max_val,
            orient=tk.HORIZONTAL, variable=self.high_var, command=lambda _=None: self.update_preview()
        )
        self.high_scale.grid(row=1, column=1, sticky="we", padx=5)

        bg_frame = tk.Frame(self)
        bg_frame.pack(padx=10, pady=(0, 10), fill=tk.X)
        tk.Label(bg_frame, text="Hintergrund:").pack(side=tk.LEFT)
        tk.Radiobutton(bg_frame, text="Pores bright (white)", variable=self.pores_bright, value=True, command=self.update_preview).pack(side=tk.LEFT, padx=5)
        tk.Radiobutton(bg_frame, text="Pores dark (black)", variable=self.pores_bright, value=False, command=self.update_preview).pack(side=tk.LEFT, padx=5)

        self.info_label = tk.Label(self, text="")
        self.info_label.pack(padx=10, pady=(0, 10))

        previews = tk.Frame(self)
        previews.pack(padx=10, pady=(0, 10))

        self.preview_loose = tk.Label(previews, text="zu lose", compound=tk.TOP, fg="green")
        self.preview_current = tk.Label(previews, text="original", compound=tk.TOP)
        self.preview_strict = tk.Label(previews, text="zu restriktiv", compound=tk.TOP, fg="red")

        self.preview_loose.grid(row=0, column=0, padx=5)
        self.preview_current.grid(row=0, column=1, padx=5)
        self.preview_strict.grid(row=0, column=2, padx=5)

        buttons = tk.Frame(self)
        buttons.pack(padx=10, pady=10)
        tk.Button(buttons, text="OK", command=self.on_ok).pack(side=tk.LEFT, padx=5)
        tk.Button(buttons, text="Abbrechen", command=self.on_cancel).pack(side=tk.LEFT, padx=5)

    def _make_mask_image(self, threshold):
        if self.pores_bright.get():
            mask = self.preview_array >= threshold
        else:
            mask = self.preview_array <= threshold
        mask_img = (mask.astype(np.uint8) * 255)
        img = Image.fromarray(mask_img).convert("L")
        return ImageTk.PhotoImage(img)

    def _make_original_image(self):
        arr = self.preview_array.astype(np.float32)
        p1, p99 = np.percentile(arr, [1, 99])
        if p99 <= p1:
            p1, p99 = float(np.min(arr)), float(np.max(arr))
        arr = np.clip(arr, p1, p99)
        if p99 > p1:
            arr = (arr - p1) / (p99 - p1)
        arr = (arr * 255.0).astype(np.uint8)
        img = Image.fromarray(arr, mode="L")
        return ImageTk.PhotoImage(img)

    def update_preview(self):
        loose = int(self.low_var.get())
        strict = int(self.high_var.get())
        mid = int((loose + strict) / 2)
        self.info_label.config(text=f"Aktuell: {loose} .. {strict} (mid={mid})")

        self._img_loose = self._make_mask_image(loose)
        self._img_original = self._make_original_image()
        self._img_strict = self._make_mask_image(strict)

        self.preview_loose.configure(image=self._img_loose)
        self.preview_current.configure(image=self._img_original)
        self.preview_strict.configure(image=self._img_strict)

    def on_ok(self):
        self.result = {
            "low": int(self.low_var.get()),
            "high": int(self.high_var.get()),
            "pores_bright": bool(self.pores_bright.get())
        }
        self.destroy()

    def on_cancel(self):
        self.result = None
        self.destroy()

class AnalysisApp:
    def __init__(self, master):
        # super().__init__()
        self.master = master
        self.master.geometry('900x700')
        self.master.geometry('900x700')
        master.title("Analysis Tool")
        self.setup_widgets()
        # Setup the message and table areas
        self.message_area = tk.Text(master, height=10, width=100)
        self.message_area.pack(pady=(5, 5))
        self.message_area.insert(tk.END, "Choose your file and folder!\nThis version is alpha, not very fast not many options.\nHandle with care! Cheers Jonas\n")
        # Setup the message and table areas
        self.message_area = tk.Text(master, height=10, width=100)
        self.message_area.pack(pady=(5, 5))
        self.message_area.insert(tk.END, "Choose your file and folder!\nThis version is alpha, not very fast not many options.\nHandle with care! Cheers Jonas\n")
        self.message_area.config(state=tk.DISABLED)  # Make the text area read-only

        self.table_area = tk.Text(master, height=12, width=100)
        self.table_area.pack(pady=(0, 10))
        self.table_area.config(state=tk.DISABLED)

        self.table_area = tk.Text(master, height=12, width=100)
        self.table_area.pack(pady=(0, 10))
        self.table_area.config(state=tk.DISABLED)
        
    def display_message(self, message):
        """
        Display a message in the message area.
        """
        self.message_area.config(state=tk.NORMAL)  # Enable text area to modify it
        self.message_area.insert(tk.END, message + "\n")  # Add message
        self.message_area.config(state=tk.DISABLED)  # Disable editing again
        self.message_area.see(tk.END)  # Auto-scroll to the end

    def display_result_text(self, result, title="Result"):
        if not result:
            return
        unit = result.get("pore_diameter_unit", "µm")
        mean_val = result.get("pore_diameter_value", result.get("pore_diameter_um", 0.0))
        std_val = result.get("pore_diameter_std_value", 0.0)
        min_val = result.get("pore_diameter_min_value", 0.0)
        max_val = result.get("pore_diameter_max_value", 0.0)
        max_pore = result.get("max_pore_diameter_value", result.get("max_pore_diameter_um", 0.0))
        max_unit = result.get("max_pore_diameter_unit", unit)
        pores_ws = result.get("num_pores_ws", 0)
        porosity = result.get("porosity_percent", 0.0)

        self.message_area.config(state=tk.NORMAL)
        self.message_area.insert(tk.END, f"\n[{title}]\n")
        self.message_area.insert(
            tk.END,
            f"Mean pore diameter: {mean_val:.4g} {unit} ± {std_val:.4g} {unit}\n"
            f"Range (min..max): {min_val:.4g} .. {max_val:.4g} {unit}\n"
            f"Max pore diameter: {max_pore:.4g} {max_unit}\n"
            f"Porosity: {porosity} %\n"
            f"Pores (watershed): {pores_ws}\n"
        )
        self.message_area.config(state=tk.DISABLED)
        self.message_area.see(tk.END)

    def display_result_text(self, result, title="Result"):
        if not result:
            return
        unit = result.get("pore_diameter_unit", "µm")
        mean_val = result.get("pore_diameter_value", result.get("pore_diameter_um", 0.0))
        std_val = result.get("pore_diameter_std_value", 0.0)
        min_val = result.get("pore_diameter_min_value", 0.0)
        max_val = result.get("pore_diameter_max_value", 0.0)
        max_pore = result.get("max_pore_diameter_value", result.get("max_pore_diameter_um", 0.0))
        max_unit = result.get("max_pore_diameter_unit", unit)
        pores_ws = result.get("num_pores_ws", 0)
        porosity = result.get("porosity_percent", 0.0)

        self.message_area.config(state=tk.NORMAL)
        self.message_area.insert(tk.END, f"\n[{title}]\n")
        self.message_area.insert(
            tk.END,
            f"Mean pore diameter: {mean_val:.4g} {unit} ± {std_val:.4g} {unit}\n"
            f"Range (min..max): {min_val:.4g} .. {max_val:.4g} {unit}\n"
            f"Max pore diameter: {max_pore:.4g} {max_unit}\n"
            f"Porosity: {porosity} %\n"
            f"Pores (watershed): {pores_ws}\n"
        )
        self.message_area.config(state=tk.DISABLED)
        self.message_area.see(tk.END)
    def setup_widgets(self):
        self.file_path = tk.StringVar()
<<<<<<< Updated upstream
        tk.Button(self.master, text="Choose File", command=self.choose_file).pack()
        
        # self.dest_folder_path = tk.StringVar()
        # tk.Button(self.master, text="Destination Folder", command=self.destination_folder).pack()
=======
        self.folder_path = tk.StringVar()
        self.buttons = []
>>>>>>> Stashed changes

        select_frame = tk.Frame(self.master)
        select_frame.pack(pady=5, fill=tk.X)
        self.choose_btn = tk.Button(select_frame, text="Choose File", command=self.choose_file)
        self.choose_btn.pack(side=tk.LEFT, padx=5)
        self.buttons.append(self.choose_btn)
        self.folder_btn = tk.Button(select_frame, text="Choose Folder", command=self.choose_folder)
        self.folder_btn.pack(side=tk.LEFT, padx=5)
        self.buttons.append(self.folder_btn)

<<<<<<< Updated upstream
        # Trigger analysis
        #start_button = 
        tk.Button(self.master, text="Start Analysis", command=self.analyze).pack()
        # start_button.pack(pady=50)
=======
        action_frame = tk.Frame(self.master)
        action_frame.pack(pady=5, fill=tk.X)
        self.single_btn = tk.Button(action_frame, text="Single File (thresholded)", command=self.analyze_single_thresholded)
        self.single_btn.pack(side=tk.LEFT, padx=5)
        self.buttons.append(self.single_btn)
        self.folder_analyze_btn = tk.Button(action_frame, text="Folder (thresholded)", command=self.analyze_folder_thresholded)
        self.folder_analyze_btn.pack(side=tk.LEFT, padx=5)
        self.buttons.append(self.folder_analyze_btn)
        self.unthreshold_btn = tk.Button(action_frame, text="Single File (unthresholded)", command=self.analyze_unthresholded)
        self.unthreshold_btn.pack(side=tk.LEFT, padx=5)
        self.buttons.append(self.unthreshold_btn)
>>>>>>> Stashed changes

    # def choose_folder(self):
    #     folder_selected = filedialog.askdirectory()
    #     self.folder_path.set(folder_selected)

    def choose_file(self):
        file_selected = filedialog.askopenfilename()
        self.file_path.set(file_selected)
        if file_selected:
            self.display_message(f"Selected file: {file_selected}")

    def choose_folder(self):
        folder_selected = filedialog.askdirectory()
        self.folder_path.set(folder_selected)
        if folder_selected:
            self.display_message(f"Selected folder: {folder_selected}")
        if file_selected:
            self.display_message(f"Selected file: {file_selected}")

    def choose_folder(self):
        folder_selected = filedialog.askdirectory()
        self.folder_path.set(folder_selected)
        if folder_selected:
            self.display_message(f"Selected folder: {folder_selected}")

    # def destination_folder(self):
    #     dest_folder_selected = filedialog.askdirectory()
    #     self.dest_folder_path.set(dest_folder_selected)
        
    def on_close(self, *args, **kwargs):
        plt.close('all')
        self.master.destroy()
<<<<<<< Updated upstream
  
    def analyze(self):
        parameters = {"paths": {"file":self.file_path.get(), "folder":'',"dest": ''},"methods":{"singleimage": self.single_image.get()}}
        Analysis_neu.analyze(parameters)
=======

    def set_buttons_state(self, state):
        for btn in self.buttons:
            btn.config(state=state)

    def display_table(self, results):
        self.table_area.config(state=tk.NORMAL)
        self.table_area.delete("1.0", tk.END)
        header = "File\tMean Diameter\tMax Diameter\tPores (WS)\n"
        self.table_area.insert(tk.END, header)
        for res in results:
            name = os.path.basename(res.get("file", ""))
            mean_val = res.get("pore_diameter_value", res.get("pore_diameter_um", 0))
            mean_unit = res.get("pore_diameter_unit", "µm")
            max_val = res.get("max_pore_diameter_value", res.get("max_pore_diameter_um", 0))
            max_unit = res.get("max_pore_diameter_unit", "µm")
            pores_ws = res.get("num_pores_ws", 0)
            row = f"{name}\t{mean_val:.4g} {mean_unit}\t{max_val:.4g} {max_unit}\t{pores_ws}\n"
            self.table_area.insert(tk.END, row)
        self.table_area.config(state=tk.DISABLED)

    def analyze_single_thresholded(self):
        file_path = self.file_path.get()
        if not file_path:
            messagebox.showerror("No File!", "Error! no file selected")
            return
        self.display_message(f"Starting single-file analysis: {file_path}")
        self.set_buttons_state(tk.DISABLED)
        try:
            parameters = {"paths": {"file": file_path}, "methods": {"mode": "single_thresholded"}}
            result = Analysis_neu.analyze(parameters)
            self.display_message("Analysis completed.")
            self.display_result_text(result, title="Single File (thresholded)")
        except Exception as e:
            messagebox.showerror("Analysis failed", str(e))
        finally:
            self.set_buttons_state(tk.NORMAL)

    def analyze_folder_thresholded(self):
        folder_path = self.folder_path.get()
        if not folder_path:
            messagebox.showerror("No Folder!", "Error! no folder selected")
            messagebox.showerror("No File!", "Error! no file selected")
            return
        self.display_message(f"Starting single-file analysis: {file_path}")
        self.set_buttons_state(tk.DISABLED)
        try:
            parameters = {"paths": {"file": file_path}, "methods": {"mode": "single_thresholded"}}
            result = Analysis_neu.analyze(parameters)
            self.display_message("Analysis completed.")
            self.display_result_text(result, title="Single File (thresholded)")
        except Exception as e:
            messagebox.showerror("Analysis failed", str(e))
        finally:
            self.set_buttons_state(tk.NORMAL)

    def analyze_folder_thresholded(self):
        folder_path = self.folder_path.get()
        if not folder_path:
            messagebox.showerror("No Folder!", "Error! no folder selected")
            return
        self.display_message(f"Starting folder analysis: {folder_path}")
        self.set_buttons_state(tk.DISABLED)

        self.display_message(f"Starting folder analysis: {folder_path}")
        self.set_buttons_state(tk.DISABLED)

        def worker():
            try:
                parameters = {"paths": {"folder": folder_path}, "methods": {"mode": "folder_thresholded"}}
                results = Analysis_neu.analyze(parameters, plot=False)
                parameters = {"paths": {"folder": folder_path}, "methods": {"mode": "folder_thresholded"}}
                results = Analysis_neu.analyze(parameters, plot=False)
                def on_done():
                    self.display_message("Folder analysis completed.")
                    if results:
                        self.display_table(results)
                    self.set_buttons_state(tk.NORMAL)
                    self.display_message("Folder analysis completed.")
                    if results:
                        self.display_table(results)
                    self.set_buttons_state(tk.NORMAL)
                self.master.after(0, on_done)
            except Exception as e:
                def on_err():
                    messagebox.showerror("Analysis failed", str(e))
                    self.set_buttons_state(tk.NORMAL)
                    self.set_buttons_state(tk.NORMAL)
                self.master.after(0, on_err)
        threading.Thread(target=worker, daemon=True).start()
>>>>>>> Stashed changes

    def analyze_unthresholded(self):
        file_path = self.file_path.get()
        if not file_path:
            messagebox.showerror("No File!", "Error! no file selected")
            return
        try:
            with Image.open(file_path) as img:
                raw = np.array(img)
        except Exception as e:
            messagebox.showerror("Failed to load image", str(e))
            return

        dialog = ThresholdDialog(self.master, raw)
        self.master.wait_window(dialog)
        if not dialog.result:
            return

        threshold_params = dialog.result
        self.display_message(f"Starting unthresholded analysis: {file_path} (low={threshold_params['low']} high={threshold_params['high']})")
        self.set_buttons_state(tk.DISABLED)
        try:
            parameters = {
                "paths": {"file": file_path},
                "methods": {"mode": "single_unthresholded"},
                "threshold": threshold_params
            }
            result = Analysis_neu.analyze(parameters)
            self.display_message("Unthresholded analysis completed.")
            self.display_result_text(result, title="Single File (unthresholded)")
        except Exception as e:
            messagebox.showerror("Analysis failed", str(e))
        finally:
            self.set_buttons_state(tk.NORMAL)

if __name__ == "__main__":
    root = tk.Tk()
    app = AnalysisApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
