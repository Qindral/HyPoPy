# -*- coding: utf-8 -*-
"""
Created on Mon Feb 26 15:22:32 2024

@author: jhahn
"""

import tkinter as tk
import matplotlib.pyplot as plt
import numpy as np

def display_analysis(input_text):
    # Create a new window to display the input text
    result_window = tk.Tk()
    result_window.title("Analysis Result")
    
    tk.Label(result_window, text=f"Your input was: {input_text}", pady=20).pack()
    
    # Display a parabola graph
    x = np.linspace(-10, 10, 400)
    y = x ** 2  # Parabola equation

    plt.figure(figsize=(5, 4))
    plt.plot(x, y)
    plt.title("Parabola Graph")
    plt.xlabel("x")
    plt.ylabel("y = x^2")
    plt.grid(True)
    plt.show()

    result_window.mainloop()
