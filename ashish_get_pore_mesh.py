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

# import porespy as pp
kathrin_path=r'Y:\data exchange\Mitarbeiter\Kathrin Döhla\Confocal'
ashish_path = r'Y:\data exchange\Mitarbeiter\Jonas Hahn\cryogels for segmentation\c16 cryogel 30mg-ml'

thr = 32
def ash_gel1(thr, f_num,path):
    
    
    if os.environ['COMPUTERNAME'] == 'BLACKBOX':
        path = r'C:\Users\Jonas\OneDrive - Universität Bayreuth\Promotion\First Experiment\Data'
        f_num = 0
    files = os.listdir(path)
    file = os.path.join(path, files[f_num])
    new = LifFile(os.path.join(path, files[0]))
    im = new.get_image(1)
    meta_data = im.info
    print(dx:=round(meta_data["scale"][0]**-1,3),'µm per px    ;',dz:=round(meta_data["scale"][2]**-1,3),'(dz)µm per px')
    if meta_data["scale"][3]!= None :
        print (dt :=round(meta_data["scale"][3],3),'frames per second')
    data = imread(file)
    # tif = TiffFile(file)
    # new.metadata
    # frame = new[0,:,:,1]
    dzz = 1 #pixels
    # 
    
    # X = 440
    z,x,y = data.shape
    canvas = np.zeros((z*dzz,x,y))
     
    for j,i in enumerate(range(0,z*dzz,dzz)):
        canvas[i,:,:] = 1*(np.mean(data[j,:,:,:],axis=2)>thr)
    return canvas, dx,dz
# canvas,dx,dz=ash_gel1(thr)
# plt.imshow(canvas[:,400])
# pp.metrics(ash_gel1())
# fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
# X, Y = np.meshgrid(range(x), range(y))
# ax = plt.figure().add_subplot(projection='3d')
# ax.voxels(canvas, facecolors='g', edgecolor='k')
# plt.show()
# plt.show()
# pix_values = frame.flatten()
# pix_values.sort()
# im = new.get_image(0)
# im.info

