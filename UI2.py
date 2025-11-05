# -*- coding: utf-8 -*-
"""
Created on Wed Mar 20 13:19:31 2024

@author: jhahn
"""
import tkinter as tk
from tkinter import filedialog, messagebox
# from tkinter import ttk
import threading
import matplotlib.pyplot as plt
import Analysis_neu

class AnalysisApp:
    def __init__(self, master):
        # super().__init__()
        self.master = master
        self.master.geometry('700x500')
        master.title("Analysis Tool")
        self.setup_widgets()
        # Setup the message area
        self.message_area = tk.Text(master, height=40, width=50)
        self.message_area.pack(pady=10)
        self.message_area.insert(tk.END, "Choose your file and folder!\n This version is alpha, not very fast not many options. \n Handle with care!  Cheers Jonas")
        self.message_area.config(state=tk.DISABLED)  # Make the text area read-only
        
    def display_message(self, message):
        """
        Display a message in the message area.
        """
        self.message_area.config(state=tk.NORMAL)  # Enable text area to modify it
        self.message_area.insert(tk.END, message + "\n")  # Add message
        self.message_area.config(state=tk.DISABLED)  # Disable editing again
        self.message_area.see(tk.END)  # Auto-scroll to the end
    def setup_widgets(self):
        # Setup buttons and labels for folder and file selection
        # self.folder_path = tk.StringVar()
        # tk.Button(self.master, text="Choose Folder", command=self.choose_folder).pack()
        
        self.file_path = tk.StringVar()
        self.choose_btn = tk.Button(self.master, text="Choose File", command=self.choose_file)
        self.choose_btn.pack()
        
        # self.dest_folder_path = tk.StringVar()
        # tk.Button(self.master, text="Destination Folder", command=self.destination_folder).pack()

        # Setup analysis options
        self.single_image = tk.BooleanVar(value=True)
        tk.Checkbutton(self.master, text="Single Image", variable=self.single_image).pack()

        # Trigger analysis
        #start_button = 
        self.start_btn = tk.Button(self.master, text="Start Analysis", command=self.analyze)
        self.start_btn.pack()
        # start_button.pack(pady=50)

    # def choose_folder(self):
    #     folder_selected = filedialog.askdirectory()
    #     self.folder_path.set(folder_selected)

    def choose_file(self):
        file_selected = filedialog.askopenfilename(filetypes=[('TIFF files','*.tif *.tiff'), ('All files','*.*')])
        self.file_path.set(file_selected)

    # def destination_folder(self):
    #     dest_folder_selected = filedialog.askdirectory()
    #     self.dest_folder_path.set(dest_folder_selected)
        
    def on_close(self, *args, **kwargs):
        plt.close('all')
        self.master.destroy()
  
    def analyze(self):
        file_path = self.file_path.get()
        if not file_path:
            messagebox.showerror("No File!","Error! no file selected")
            return
        self.start_btn.config(state=tk.DISABLED)
        self.choose_btn.config(state=tk.DISABLED)
        self.display_message(f"Starting analysis for: {file_path}")
        def worker():
            try:
                parameters = {"paths": {"file":file_path, "folder":'',"dest": ''},"methods":{"singleimage": self.single_image.get()}}
                result = Analysis_neu.analyze(parameters)
                def on_done():
                    self.display_message("Analysis completed.")
                    if result:
                        messagebox.showinfo('Result:', f"Pore diameter {result['pore_diameter_um']} µm\nMax_Pore {result['max_pore_diameter_um']} µm\nPorosity {result['porosity_percent']} %")
                    self.start_btn.config(state=tk.NORMAL)
                    self.choose_btn.config(state=tk.NORMAL)
                self.master.after(0, on_done)
            except Exception as e:
                def on_err():
                    messagebox.showerror("Analysis failed", str(e))
                    self.start_btn.config(state=tk.NORMAL)
                    self.choose_btn.config(state=tk.NORMAL)
                self.master.after(0, on_err)
        threading.Thread(target=worker, daemon=True).start()

if __name__ == "__main__":
    root = tk.Tk()
    app = AnalysisApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
