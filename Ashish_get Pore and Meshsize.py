# -*- coding: utf-8 -*-
"""
Created on Fri Nov 18 15:44:44 2022

@author: jhahn
"""


from readlif.reader import LifFile, Image
import numpy as np
from scipy.optimize import curve_fit
from tifffile import TiffFile, imsave, TiffWriter, imread
import matplotlib.pyplot as plt
import cv2
import os
import trackpy as tp
import time


def ash_gel1():
    path = r'Y:\data exchange\Mitarbeiter\Jonas Hahn\cryogels for segmentation\c16 cryogel 30mg-ml'
    files = os.listdir(path)
    file = os.path.join(path, files[1])
    
    data = imread(file)
    # tif = TiffFile(file)
    # new.metadata
    # frame = new[0,:,:,1]
    
    dz = 1 #pixels
    thr = 28
    
    X = 440
    z,x,y,c = data.shape
    canvas = np.zeros((z*dz,x,y))
     
    for j,i in enumerate(range(0,z*dz,dz)):
        canvas[i,:,:] = 1*(np.mean(data[j,:,:,:],axis=2)>thr)

# plt.imshow(canvas[:,400])

fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
X, Y = np.meshgrid(range(x), range(y))
ax = plt.figure().add_subplot(projection='3d')
ax.voxels(canvas, facecolors='g', edgecolor='k')
plt.show()
# plt.show()
# pix_values = frame.flatten()
# pix_values.sort()
# im = new.get_image(0)
# im.info

