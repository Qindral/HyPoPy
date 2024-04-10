# -*- coding: utf-8 -*-
"""
Created on Thu Mar 21 16:38:20 2024

@author: jhahn
"""

import Analysis

import numpy as np
import tifffile
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from scipy import ndimage
import cv2
from tqdm import tqdm
import porespy as ps
import os
import scipy.ndimage as nd 

def draw_circle(canvas, center, radius, color=1, thickness=-1):
    """
    Draw a circle on the given canvas.
    
    Args:
        canvas (numpy.ndarray): The image canvas to draw the circle on.
        center (tuple): The center coordinates of the circle (x, y).
        radius (int): The radius of the circle.
        color (tuple): The color of the circle in BGR format (default: red).
        thickness (int): The thickness of the circle outline. If -1, the circle is filled (default: -1).
        
    Returns:
        numpy.ndarray: The updated canvas with the drawn circle.
    """
    cv2.circle(canvas, center, radius, color, thickness)
    return canvas

def is_overlapping_2D(canvas, center, radius):
    """
    Check if a circle with the given center and radius overlaps with any existing circles on the canvas.
    
    Args:
        canvas (numpy.ndarray): The image canvas to check for overlaps.
        center (tuple): The center coordinates of the circle (x, y).
        radius (int): The radius of the circle.
        
    Returns:
        bool: True if the circle overlaps with any existing circles, False otherwise.
    """
    x, y = center
    r = radius
    
    # Check if the circle goes outside the canvas boundaries
    if x - r < 0 or x + r >= canvas.shape[1] or y - r < 0 or y + r >= canvas.shape[0]:
        return True
    if np.sum(canvas [y-r:y+r,x-r:x+r])== 0: True
    # Create a mask for the current circle
    mask = np.zeros_like(canvas)
    cv2.circle(mask, center, radius, 1, -1)
    
    # Check if the mask overlaps with any existing circles on the canvas
    if np.any(cv2.bitwise_and(canvas, mask) > 0):
        return True
    
    return False
#%%   Claudes responses
import numpy as np
import random
import math



def fill_hexagonal(canvas, distribution):
    n = canvas.shape[0]
    radii = []
    
    for radius, frequency in distribution:
        radii.extend([radius] * int(frequency * n**3))
    
    a = max(radii) * 2
    x_offset = a * math.sqrt(3) / 2
    y_offset = a / 2
    z_offset = a * math.sqrt(6) / 3
    
    for z in range(0, n, int(z_offset)):
        for y in range(0, n, int(a)):
            for x in range(0, n, int(x_offset)):
                if (y // a) % 2 == 1:
                    x += x_offset / 2
                r = random.choice(radii)
                if not is_overlapping(canvas, (int(x), int(y), int(z)), r):
                    place_sphere(canvas, int(x), int(y), int(z), r)

def fill_cubic(canvas, distribution):
    n = canvas.shape[0]
    radii = []
    
    for radius, frequency in distribution:
        radii.extend([radius] * int(frequency * n**3))
    
    a = max(radii) * 2
    
    for z in range(0, n, a):
        for y in range(0, n, a):
            for x in range(0, n, a):
                r = random.choice(radii)
                if not is_overlapping(canvas, (x, y, z), r):
                    place_sphere(canvas, x, y, z, r)


import numpy as np
import random
import math
import enlighten

def fill_holes(n, dx, method, distribution, max_attempts=1000):
    canvas = np.ones((int(n/dx), int(n/dx), int(n/dx)))
    
    # Normalize the distribution
    total_frequency = sum(freq for _, freq in distribution)
    normalized_distribution = [(radius/dx, freq/total_frequency) for radius, freq in distribution]
    
    real_distribution = []
    success = False
    attempts = 0
    
    while not success and attempts < max_attempts:
        if method == "random":
            success, real_distribution = fill_random(canvas, normalized_distribution)
        elif method == "hexagonal":
            success, real_distribution = fill_hexagonal(canvas, normalized_distribution)
        elif method == "cubic":
            success, real_distribution = fill_cubic(canvas, normalized_distribution)
        else:
            raise ValueError("Invalid method. Choose from 'random', 'hexagonal', or 'cubic'.")
        attempts += 1
    
    if not success:
        print("Failed to fill the holes after", max_attempts, "attempts.")
    
    return canvas, real_distribution


def fill_random(canvas, distribution):
    n = canvas.shape[0]
    real_distribution = []
    success = True
    
    radii, frequencies = zip(*distribution)
    radii = np.array(radii)
    frequencies = np.array(frequencies)
    
    # Normalize the frequencies
    frequencies = frequencies / np.sum(frequencies)
    
    max_attempts = 100
    total_attempts = 0
    # Create a manager for progress bars
    manager = enlighten.get_manager()
    
    # Create a progress bar for total attempts
    pbar_total = manager.counter(total=max_attempts, desc='Total Attempts', unit='attempt')
    
    while total_attempts < max_attempts:
        # Generate a random radius based on the distribution
        radius = np.random.choice(radii, p=frequencies)
        # print("radius",radius)
        # Create a progress bar for individual attempts
        pbar_attempts = tqdm(total=20, desc='Attempts', unit='attempt', leave=False)
                
        attempts = 0
        while attempts < 20:
            x, y, z = random.randint(radius, n-radius), random.randint(radius, n-radius), random.randint(radius, n-radius)
            if not is_overlapping(canvas, (x, y, z), radius):
                place_sphere(canvas, (x, y, z), radius)
                # attempts += 1
                
                # print("attempts",attempts)
                real_distribution.append(radius)
                pbar_attempts.update(100 - attempts)
                pbar_attempts.close()
                break
            else:
                attempts += 1
                
                pbar_attempts.update(1)
                # print("attempts",attempts)
        if attempts == 20:
            # print("total",total_attempts)
            
            total_attempts += 1
            pbar_total.update(1)
        # else:
        #     total_attempts = 0
        # if total_attempts%5 == 0:
            # print(np.sum(canvas)/(n**3))
        if total_attempts == max_attempts:
            # return success, real_distribution
            success = True
            break
    pbar_total.close()
    return success, real_distribution


def is_overlapping(canvas, center, radius):
    x, y, z = center
    r = int(radius)
    
    if x - r < 0 or x + r >= canvas.shape[0] or y - r < 0 or y + r >= canvas.shape[1] or z - r < 0 or z + r >= canvas.shape[2]:
        return True
    
    # Define the range of indices to check
    x_min, x_max = max(0, x - r), min(canvas.shape[0], x + r + 1)
    y_min, y_max = max(0, y - r), min(canvas.shape[1], y + r + 1)
    z_min, z_max = max(0, z - r), min(canvas.shape[2], z + r + 1)
    
    # Extract the relevant portion of the canvas
    sub_canvas = canvas[x_min:x_max, y_min:y_max, z_min:z_max]
    if np.all(sub_canvas==1):
        True
    # Create a 3D grid of coordinates for the sub-canvas
    xx, yy, zz = np.meshgrid(np.arange(x_min, x_max), np.arange(y_min, y_max), np.arange(z_min, z_max), indexing='ij')
    
    # Calculate the distance from each point in the sub-canvas to the center
    dist = np.sqrt((xx - x)**2 + (yy - y)**2 + (zz - z)**2)
    
    # Check if any point within the sphere radius is already occupied (sub-canvas value is 0)
    if np.any(np.logical_and(dist <= r, sub_canvas == 0)):
        return True
    
    return False
def place_sphere(canvas, center, radius):
    """Place a sphere in the canvas, marking its volume as filled (0)."""
    radius = int(radius)
    z, y, x = np.ogrid[-radius:radius+1, -radius:radius+1, -radius:radius+1]
    mask = x**2 + y**2 + z**2 <= radius**2
    canvas[center[0]-radius:center[0]+radius+1,
           center[1]-radius:center[1]+radius+1,
           center[2]-radius:center[2]+radius+1][mask] = 0
n = 30
dx = .1
distribution = [[10,1],[5,1],[2,1],[1,1]]
canvas, destrib = fill_holes(n,dx, "random", distribution)
print(np.sum(canvas)/(n**3))
#%%
data = []
for i in range(100):
    can_cut = canvas[np.random.randint(n),:,:]
    plt.imshow(can_cut )
    
    parameters = {"paths": {"file":"dummy","image":can_cut,"dx" : 1/dx},"methods":{"singleimage": True}}
    
    expected_value = Analysis.analyze(parameters, plot = True)
    data.append(expected_value)
plt.figure('data')
plt.hist(data)

#%% Dummy data
data = []
for i in range(2):
    if i==0: continue
    n = 100  # um
    dx = 5  # px per µm
    canvas = np.zeros((int(n * dx), int(n * dx)))
    radii = np.array([10,10,10,10,10,10,10,10, 5, 2, 1,1,1])/2
    tot = 0
    max_attempts = 1000
    distribution = []
    success = True
    attempts = 0
    
    pbar_attempts = tqdm(total=100,  leave=False)
    while success:
        
        if attempts>999:
            tot += 1
            pbar_attempts.update(100 - tot)
        radius = np.random.choice(radii)
        attempts = 0
        # print(radius, len(distribution))
        while attempts < max_attempts:
            x, y = tuple(np.int64(np.random.random(2) * n * dx))
            if canvas [x,y] == 1: continue
            if not is_overlapping_2D(canvas, (x, y), int(radius * dx)):
                
                canvas = draw_circle(canvas, (x, y), int(radius * dx))
                distribution.append(radius)
                tot = 0
                break
            attempts += 1
        
           
            
        # 
        # canvas = draw_circle(canvas, (x, y), int(radius * dx))
        # canvas = np.copy(canvas2)
        # distribution.append(radius)
        if len(distribution) > 99:
            radii = np.array([5, 2, 1,1,1,0.1,0.1,0.1,0.1,0.1])/2
        # if len(distribution) > 1000:
        #     break
        if tot > 100:
            success = False
            break
        
        
        
        
        
        
        
        # attempts = 0
        # while attempts < max_attempts:
            
        #     if not is_overlapping_2D(canvas, (x, y), int(radius * dx)):
        #         canvas = draw_circle(canvas, (x, y), int(radius * dx))
        #         distribution.append(radius)
        #         break
        #     attempts += 1
        #     # print(attempts,radius)
        # if attempts == max_attempts:
        #     success = False
        #     print('next try')
        #     s+=1
        #     break
            
        
        # if success:
        #     break
    pbar_attempts.close()
    
    parameters = {"paths": {"file":"dummy","image":canvas,"dx" : dx},"methods":{"singleimage": True}}
    
    expected_value = Analysis.analyze(parameters, plot = False)
    data.append(expected_value)
plt.figure('data')
plt.plot(data)
plt.figure('canvas')
plt.imshow(canvas)
plt.show()

