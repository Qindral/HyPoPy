# -*- coding: utf-8 -*-
"""
Created on Thu Sep 29 14:54:09 2022

@author: jhahn
"""


import numpy as np
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
from scipy import ndimage
import cv2
from tqdm import tqdm
# #%%
# #v1 with random spheres, blurring and threshold

# n=int(1E3)
# canvas = np.zeros((n,n))

# N = 200
# X, Y = np.meshgrid(range(n), range(n))
# for i in range(N):
#     x,y = n*np.random.random(2)
#     r = (N-i)/2*np.random.random()
#     cylinder = (X - x)**2 + (Y - y)**2 < (r)**2
#     canvas[cylinder] += i/N+.2
#     if i%50==0:
#         for j in range(12):
#             canvas = cv2.blur(canvas,(15,15))
# canvas = 1*(canvas<np.median(canvas))
#     # cylinder[int(n/2-5):int(n/2+5),:]=False
# plt.imshow(canvas,alpha=.5)
# plt.imshow(skeletonize(canvas),alpha=.5)
# plt.plot()
    
# #%%

# #v2 with few random spheres, and growing suphases

# n=int(5E2)
# canvas = np.zeros((n,n))
# fig=plt.figure(dpi=180)  
# ax = plt.axes()
# N = 500
# X, Y = np.meshgrid(range(n), range(n))
# for i in tqdm(range(int(n**2*0.00008))):
#     x,y = n*np.random.random(2)
#     r = 30*np.random.random()+20
#     cylinder = (X - x)**2 + (Y - y)**2 < (r)**2
#     canvas[cylinder] =1
# for i in tqdm(range(int(n**2*0.00008))):
#     x,y = n*np.random.random(2)
#     r = 20*np.random.random()+14
#     cylinder = (X - x)**2 + (Y - y)**2 < (r)**2
#     # print(np.sum(cylinder))
#     if np.sum(canvas[cylinder])<833: continue
#     canvas[cylinder] =1
# for i in range(int(N)):
#     x,y = n*np.random.random(2)
#     r = 10*np.random.random()+10
#     cylinder = (X - x)**2 + (Y - y)**2 < (r)**2
#     if np.sum(canvas[cylinder])<3: continue
#     canvas[cylinder] =1
#     # if i%10==0:ax.imshow(canvas,alpha=1)
#     # plt.pause(0.002)
# print ("last_check")
# for i in range(int(N)):
#     x,y = n*np.random.random(2)
#     r = 10*np.random.random()+5
#     cylinder = (X - x)**2 + (Y - y)**2 < (r)**2
#     if np.sum(canvas[cylinder])<1: continue
#     canvas[cylinder] =1  
#     if i%10==0:ax.imshow(canvas,alpha=1)
#     plt.pause(0.002)
    
# # canvas = 1*(canvas<np.median(canvas))
#     # cylinder[int(n/2-5):int(n/2+5),:]=False
# # plt.imshow(skeletonize(canvas),alpha=.5)
# ax.imshow(canvas,alpha=1)
# plt.show()
# #%%
# #having some flexible rods, placing them randomely in every direction. 

# shapes=[]
# for i in range(12):
#     Nx,Ny = (30,30)
#     canvas = np.zeros((Nx,Ny))
#     X,Y = np.meshgrid(Nx,Ny)
#     x = np.linspace(0,29,30,dtype=int)
#     f = np.random.random(4)
#     A,B,a,b =f*[20,5,0.09,.2]
#     # A,B,a,b = (20,5,.09,.2)
#     y = A*np.sin(a*x)+B*np.cos(b*x)
#     # robe = (X-x)**2+(Y-y)**2<2
#     canvas[x,np.array(y,dtype=int):np.array(y,dtype=int)+2]=1
#     # canvas[x,np.array(y,dtype=int)+1]=1
#     # canvas[x,np.array(y,dtype=int)+2]=1
#     # plt.imshow(canvas)
#     # plt.pause(0.002)
    
#     shapes.append(canvas)

# Nx,Ny = (n,n)
# canvas = np.zeros((Nx,Ny))

# for i in range(n):
#     shape = shapes[np.random.choice(range(12))] #choose one shape
#     a = 360*np.random.random()
#     shape = 1*(ndimage.rotate(shape,a,reshape=True,mode = "constant")>.5) #rotate
#     nx,ny = shape.shape
#     x,y = np.random.randint(n,size=2)
#     deltx = min(x+nx,n)
#     delty = min(y+ny,n)
#     canvas[x:deltx,y:delty]+=shape[:n-x,:n-y] # put shape to canvas
    

    
# fig=plt.figure(dpi=180)  
# ax = plt.axes()    
# ax.imshow(canvas>.8,alpha=1)
# plt.show()    
    







#%%
#3D


n = 500 #=1um
l = int(0.9*n)
d = int(0.003*n)
# print(d)
v = 15 #dichte des stäbchen pro 30px würfel
def micado(n,l,d,v,plot=False):
    for f in range(1):
        
        canvas = np.zeros((n,n,n),dtype = np.int8)
        for i in range(int(500**3*v/(30**3))):
            
            x,y,z = np.random.randint(0,n,3)
            a,b = np.random.random(2)*[2*np.pi,np.pi]
            
            
            for j in range(l):
                X,Y,Z = np.array((x+j*np.sin(a)*np.cos(b),y+j*np.sin(a)*np.sin(b),z+j*np.cos(a)),dtype=int)
                X,Y,Z = X%n,Y%n,Z%n
                # print(X,Y,Z)
                canvas[X:X+d,Y:Y+d,Z:Z+d] = 1    
        if plot==True: 
            # fig = plt.figure(1)
            fig,ax = plt.subplots(2,1)
            ax[0].imshow(np.sum(canvas[:90,:90,:90],axis=0))
            
            ax[1].imshow(np.sum(canvas[:90,:90,:90],axis=1)) 
            plt.show()
            plt.pause(.2)
    return canvas


# ax = plt.axes(projection='3d')
# x, y, z = canvas.nonzero()
# ax.scatter3D(x, y, z, c='green',marker = 's',s=.7, alpha=.3)
# plt.show()
# fig = plt.figure(1)
# f,ax = plt.subplots(2,1)
# ax[0].imshow(np.sum(canvas,axis=0))

# ax[1].imshow(np.sum(canvas,axis=1))
# plt.show()

#%%     Bonding simulation















