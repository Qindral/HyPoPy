# # -*- coding: utf-8 -*-
# """
# Created on Tue Feb 13 10:38:43 2024

# @author: jhahn
# """

# import tkinter as tk
# from tkinter import filedialog, messagebox
# import subprocess
# import json
# import sys
import Analysis
# def choose_folder():
#     folder_selected = filedialog.askdirectory()
#     folder_path.set(folder_selected)

# def choose_file():
#     file_selected = filedialog.askopenfilename()
#     file_path.set(file_selected)

# def execute_analysis():
#     parameters = {
#         'system': {
#             # 'binary': binary_var.get(),
#             # 'segmented': segmented_var.get(),
#             'single_image': single_image_var.get(),
#         },
#         # 'method': method_var.get(),
#         # 'statistics': {
#         #     'advanced_statistics': advanced_statistics_var.get(),
#         #     'simple_number': simple_number_var.get(),
#         # },
#         'folder': folder_path.get(),
#         'file': file_path.get(),
#         'destination': folder_path.get(),
#     }
    
#     # Passing parameters as a JSON string to Analysis.py
#     try:
#         Analysis.calculate(json.dumps(parameters))
        
#         # result = subprocess.run([sys.executable, 'Analysis.py', param:=json.dumps(parameters)], 
#         #                         check=True, text=True, capture_output=True)
#         # print(result.stdout)  # Print standard output
#         # if result.stderr:  # Check if there's any standard error
#         #     print(result.stderr, file=sys.stderr)  # Print standard error
#         messagebox.showinfo("Analysis", "Analysis completed successfully!\n")
#     except subprocess.CalledProcessError as e:
#         messagebox.showerror("Analysis Error", str(e))
#         print(e.output)  # Print the output from the subprocess

# root = tk.Tk()
# root.title("Analysis Tool")

# folder_path = tk.StringVar()
# file_path = tk.StringVar()

# # Choose folder
# tk.Button(root, text="Choose Folder", command=choose_folder).pack()
# tk.Label(root, textvariable=folder_path).pack()

# # Choose file
# tk.Button(root, text="Choose File", command=choose_file).pack()
# tk.Label(root, textvariable=file_path).pack()

# # Destination folder
# tk.Button(root, text="Saving Folder", command=choose_folder).pack()
# tk.Label(root, textvariable=folder_path).pack()

# tk.Label(root, text="Choose Systems").pack()
# binary_var = tk.BooleanVar()
# # tk.Checkbutton(root, text="Binary", variable=binary_var).pack()
# # segmented_var = tk.BooleanVar()
# # tk.Checkbutton(root, text="Segmented", variable=segmented_var).pack()
# single_image_var = tk.BooleanVar()
# tk.Checkbutton(root, text="Single Image", variable=single_image_var).pack()

# # Method 
# # tk.Label(root, text="Method").pack()
# # method_var = tk.StringVar()
# # methods = ["Line", "Circle", "Random Circle Adaption", "Advanced Circle"]
# # for method in methods:
# #     tk.Radiobutton(root, text=method, variable=method_var, value=method).pack()

# # Statistics
# tk.Label(root, text="Statistics").pack()
# advanced_statistics_var = tk.BooleanVar()
# tk.Checkbutton(root, text="Advanced Statistics", variable=advanced_statistics_var).pack()
# simple_number_var = tk.BooleanVar()
# tk.Checkbutton(root, text="Simple Number", variable=simple_number_var).pack()

# # Analyze Button
# tk.Button(root, text="Analyse", command=execute_analysis).pack()

# root.mainloop()
#%%
import tkinter as tk
from tkinter import filedialog
# from tkinter import messagebox

def choose_folder():
    folder_path.set(filedialog.askdirectory(title="Choose Folder"))
    
def choose_file():
    file_path.set(filedialog.askopenfilename(title="Choose File"))
    
def destination_folder():
    dest_folder_path.set(filedialog.askdirectory(title="Choose Destination Folder"))

def analyze():
    global parameters
    # Here, you would call your analysis function and pass the collected parameters
    # For demonstration, we'll just show a message
    # messagebox.showinfo("Analysis Started", "Parameters will be transferred and analysis will start.")
    # You would typically import and call a function from analysis.py here.
    parameters = {"paths": {"file":file_path.get(), "folder":folder_path.get(),"dest": dest_folder_path.get()},"methods":{"singleimage": single_image.get(),"simple": simple_output.get()}}
    Analysis.analyze(parameters)

app = tk.Tk()
app.title("Analysis UI")

folder_path = tk.StringVar()
file_path = tk.StringVar()
dest_folder_path = tk.StringVar()
single_image = tk.BooleanVar()
simple_output = tk.BooleanVar()

tk.Button(app, text="Choose Folder", command=choose_folder).pack(padx=10, pady=5)
tk.Button(app, text="Choose File", command=choose_file).pack(padx=10, pady=5)
tk.Button(app, text="Destination Folder", command=destination_folder).pack(padx=10, pady=5)

tk.Checkbutton(app, text="Single Image", variable=single_image).pack(padx=10, pady=5)
tk.Checkbutton(app, text="Simple Analysis Output", variable=simple_output).pack(padx=10, pady=5)

tk.Button(app, text="Analyze", command=analyze).pack(padx=10, pady=10)

app.mainloop()
