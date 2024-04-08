# -*- coding: utf-8 -*-
"""
Created on Mon Feb 26 14:53:41 2024

@author: jhahn
"""

import tkinter as tk
from tkinter import simpledialog
import analysis  # Import the analysis module

def on_button_click():
    input_text = entry.get()  # Get the text from the entry box
    analysis.display_analysis(input_text)  # Call the function from analysis module

# Setting up the Tkinter window
root = tk.Tk()
root.title("Input Window")

entry = tk.Entry(root)
entry.pack(pady=20)

button = tk.Button(root, text="Analyze", command=on_button_click)
button.pack(pady=10)

root.mainloop()