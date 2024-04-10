# -*- coding: utf-8 -*-
"""
Created on Mon Mar 18 13:15:56 2024

@author: jhahn
"""

from scipy.integrate import quad, dblquad, nquad
import numpy as np

# 1D

a = 500
# Erneute Berechnung des Erwartungswerts unter Verwendung der korrekten Integration
E_f_x_part1 = quad(lambda x: x, 0, a/2)[0]
E_f_x_part2 = quad(lambda x: -x + a, a/2, a)[0]
E_f_x = (1/a) * (E_f_x_part1 + E_f_x_part2)

print("1D",E_f_x/a)

from scipy.ndimage import distance_transform_edt

# a = 8
array = np.array(np.zeros(a))
array[0] =1 
array[-1] =1 
# array[:,0] =1 
# array[:,-1] =1 
array = array<1
dist_array  = distance_transform_edt(array)

E = np.mean(dist_array)

print("1D",E/a)

# 2D
area_2d = a**2
E_D_2D, _ = dblquad(lambda y, x: np.min((x,y,(a-x),(a-y))), 0, a, 0, a)
E_D_2D /= area_2d

print("Square",E_D_2D/a)

array = np.array(np.zeros((a,a)))
# array[0] =1 
# # array[-1] =1 

array[0,:] =1 
array[-1,:] =1 
array[:,0] =1 
array[:,-1] =1 
array = array<1
dist_array  = distance_transform_edt(array)

E = np.mean(dist_array)

print("Square",E/a)


r, h = a/2, a/2 # Base radius and height

# Define the function to integrate over the cone
# Assuming you're calculating some property that varies with x, y, z in the cone
def func(x, y):
    z = np.sqrt(x**2 + y**2)  # z is related to the radial distance in the xy-plane
    return np.min([z, h - z])  # Example function; replace with your actual function

# Limits for y
y_min = lambda x: -np.sqrt(r**2 - x**2)
y_max = lambda x: np.sqrt(r**2 - x**2)

# Limits for x
x_min, x_max = -r, r

# Integrate using dblquad
result, _ = dblquad(func, x_min, x_max, y_min, y_max)
result /= np.pi*(a/2)**2
print("Circle",result/a)

array = np.array(np.zeros((a,a)))
cx, cy = a/2,a/2
r = a/2  # Radius of the circle
size = (a,a)  # Size of the array

# Create a grid of coordinates
y, x = np.ogrid[:size[0], :size[1]]

# Calculate the distance from the center
distance_from_center = np.sqrt((x - cx)**2 + (y - cy)**2)

# Create the mask
circle_mask = distance_from_center < r

# Use the mask to create an array with the circle
array = np.zeros(size, dtype=int)
array[circle_mask] = 1


array = array == 1
dist_array  = distance_transform_edt(array)

E = np.mean(dist_array>0)l
print("Circle",E/a)


# 3D
area_3d = a**3
E_D_3D, _ = nquad(lambda z, y, x: np.min([x, y, (a-x), (a-y), z, (a-z)]), [[0, a], [0, a], [0, a]],opts={'epsabs': 1.0e-2, 'epsrel': 1.0e-2})

E_D_3D /= area_3d

print(E_D_3D/a)

array = np.array(np.zeros((a,a,a)))
# array[0] =1 
# # array[-1] =1 

array[0,:,:] =1 
array[-1,:,:] =1 
array[:,0,:] =1 
array[:,-1,:] =1 
array[:,:,0] =1 
array[:,:,-1] =1 
array = array<1
dist_array  = distance_transform_edt(array)

E = np.mean(dist_array)

print(E/a)