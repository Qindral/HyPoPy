# -*- coding: utf-8 -*-
"""
Created on Mon Dec 19 14:46:57 2022
pip install pyimagej
install JAVA https://adoptium.net/de/download/
set JAVA_HOME variable


@author: Jonas
"""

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
n=500
shape= [n,n,n]

def plot_surface(array, depth=15):
    plt.plot('Surface')
    
    s,w,h = array.shape
    canvas = np.zeros((w,h))
    
    for i in range(depth):
        flat = array[-depth+i,:,:]
        index = np.where(flat!=0) 
        canvas[index] = flat[index]*i**2
    plt.imshow(canvas,cmap = 'Greys_r')
    # plt.axes(False)
    plt.show()
    

#%% Does not work properly

# import imagej 
# ij = imagej.init(mode='interactive')
# print(f"ImageJ2 version: {ij.getVersion()}")
# imp = ij.IJ.openImage('sample-data/test_timeseries.tif')
# web_image = ij.io().open('https://wsr.imagej.net/images/Cell_Colony.jpg')
# ij.py.show(web_image)
#%% Lattice spheres

im0 = ps.generators.blobs(shape=shape, porosity = .5,blobiness = 5, divs = 3)
plt.imshow(im0[:,int(np.random.random()*n),:])
plt.show()
#%% Lattice spheres

im1 = ps.generators.lattice_spheres(shape=shape, r=5)
plt.imshow(im1[:,int(np.random.random()*n),:])
plt.show()

#%%os.path.join('export_files\\','test.tiff')


im2 = ps.generators.cylinders(shape=shape, r=5,porosity = .8, phi_max=90,length = n/5)
tifffile.imwrite('test.tiff',im2)
fig, ax = plt.subplots(figsize=[4, 4])
ax.imshow(ps.visualization.show_3D(im2), interpolation='none')
ax.axis(False)
plt.imshow(im2[:,:,int(np.random.random()*n)])
plt.show()

#%%

im3 = ps.generators.borders(shape=shape, thickness=15)
path = os.path.join('export_files\\','test.tiff')
tifffile.imwrite('test.tiff',im3)

plt.imshow(im3[:,int(np.random.random()*n),:])
plt.show()
#%% sierpinski_foam,random_cantor_dust = uninteressant

import scipy.stats as spst
dist = spst.norm(loc=10, scale=5)
im4 = ps.generators.polydisperse_spheres(shape, porosity=.5,dist = dist)
tifffile.imwrite(os.path.join('export_files\\','test.tiff'),im3)

plt.imshow(im4[:,:,5])
plt.show()
#%%

shape = [50, 50, 50]
ncells = 40
im = ps.generators.voronoi_edges(shape=shape, r=3, ncells=ncells)
fig, ax = plt.subplots(figsize=[40, 40])
ax.imshow(ps.visualization.show_3D(im))#, interpolation='none')
ax.axis(False)

#%% Grid_space
shape = [500, 500, 500]
def grid(shape,space):
    n=shape[0]
    a = np.zeros(shape)
    for i in range(0,n,space):
        for j in range(0,n,space):
            a[i,j,:]=1
    for i in range(0,n,space):
        for j in range(0,n,space):
            a[:,i,j]=1
    return a.astype('int')
fig, ax = plt.subplots(figsize=[4, 4])
canvas = grid(shape,250)
ax.imshow(ps.visualization.show_3D(canvas), interpolation='none')
ax.axis(False)
#%%
ps.networks.find_conns(im2[:,:,int(np.random.random()*n)])

#%% try to flatten cylinders
kernel = np.array([
          [[0, 0, 0],
           [0, 1, 0],
           [0, 0, 0]],
          [[0, 1, 0],
           [1, -4, 1],
           [0, 1, 0]],[[0, 0, 0],
                      [0, 1, 0],
                      [0, 0, 0]]])
im_test = np.copy(im2)*1
im_test2 = nd.correlate(im_test, kernel)

# im_test2 = cv2.GaussianBlur(im_test2,(5,5,5),0)
xx, yy, zz = np.meshgrid(range(4),range(4),range(4))
sigma = 2
kernel = np.exp(-(xx**2 + yy**2 + zz**2)/(2*sigma**2))

im_test2 = nd.correlate(im_test2, kernel)
im_test2 = 1*(im_test2<30)+1
kernel = np.array([
          [[0, 0, 0],
           [0, -1, 0],
           [0, 0, 0]],
          [[0, -1, 0],
           [-1, 0, -1],
           [0, -1, 0]],[[0, 0, 0],
                      [0, -1, 0],
                      [0, 0, 0]]])

im_test2 = nd.correlate(im_test2, kernel)       
layer=int(np.random.random()*n)
im_test2 = 1*(im_test2<-6)
plt.figure(0)
plt.imshow(im_test[:,:,layer])
plt.show()
plt.figure(2)
plt.imshow(im_test2[:,:,layer])
plt.show()

#%% Analyze Pores with porespy
thk = ps.filters.local_thickness(im0, mode='dt')
fig, ax = plt.subplots()
ax.imshow(thk[:,5,:], interpolation='none', origin='lower', cmap=plt.cm.jet)
ax.axis(False);

psd = ps.metrics.pore_size_distribution(im=thk)
fig, ax = plt.subplots(figsize=(5, 4))
ax.set_xlabel('log(Pore Radius) [voxels]')
ax.set_ylabel('Normalized Volume Fraction')
ax.bar(x=np.exp(psd.LogR), height=psd.pdf, width=psd.bin_widths, edgecolor='k');

