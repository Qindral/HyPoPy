# -*- coding: utf-8 -*-
"""
Created on Wed Mar 20 13:19:31 2024

@author: jhahn
"""
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
import threading
import matplotlib.pyplot as plt
import Analysis_neu

class AnalysisApp:
    def __init__(self, master):
        # super().__init__()
        self.master = master
        self.master.geometry('700x500')
        master.title("Analysis Tool")
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(master, variable=self.progress_var, maximum=100)
        self.progress_bar.pack()
        self.setup_widgets()
        # Setup the message area
        self.message_area = tk.Text(master, height=4, width=50)
        self.message_area.pack(pady=10)
        self.message_area.insert(tk.END, "Choose your file and folder!\n")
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
        self.folder_path = tk.StringVar()
        tk.Button(self.master, text="Choose Folder", command=self.choose_folder).pack()
        
        self.file_path = tk.StringVar()
        tk.Button(self.master, text="Choose File", command=self.choose_file).pack()
        
        # self.dest_folder_path = tk.StringVar()
        # tk.Button(self.master, text="Destination Folder", command=self.destination_folder).pack()

        # Setup analysis options
        self.single_image = tk.BooleanVar()
        tk.Checkbutton(self.master, text="Single Image", variable=self.single_image).pack()

        # Trigger analysis
        start_button = tk.Button(self.master, text="Start Analysis", command=self.analyze).pack()
        # start_button.pack(pady=50)

    def choose_folder(self):
        folder_selected = filedialog.askdirectory()
        self.folder_path.set(folder_selected)

    def choose_file(self):
        file_selected = filedialog.askopenfilename()
        self.file_path.set(file_selected)

    def destination_folder(self):
        dest_folder_selected = filedialog.askdirectory()
        self.dest_folder_path.set(dest_folder_selected)
        
    def on_close(self, *args, **kwargs):
        plt.close('all')
        self.master.destroy()
    def run_analysis(self, parameters):
            def progress_callback(value):
                self.update_progress(value)
            Analysis_neu.analyze(parameters, progress_callback=progress_callback)
            app.display_message("The analysis has been successfully completed.")    
    def analyze(self):
        parameters = {
            "paths": {
                "file": self.file_path.get(), 
                "folder": self.folder_path.get()
                # "dest": self.dest_folder_path.get()
            },
            "methods": {
                "singleimage": self.single_image.get(),
                # Include additional parameters as needed
            }
        }
        
        threading.Thread(target=self.run_analysis, args=(parameters,)).start()

def userprotocol():
    abc = 1+1
    return 'fine for me'+abc

if __name__ == "__main__":
    root = tk.Tk()
    app = AnalysisApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
    userprotocol()
