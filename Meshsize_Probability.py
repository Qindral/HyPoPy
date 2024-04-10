# -*- coding: utf-8 -*-
"""
Created on Tue Oct 18 17:52:07 2022

@author: Jonas
"""

import numpy as np
import matplotlib.pyplot as plt
def find_ind(array,center,radius):
    dim=array.shape[1]
    xx, yy, zz = np.ogrid[:dim, :dim, :dim]
    d2 = (xx-center[0])**2 + (yy-center[1])**2 + (zz-center[2])**2
    mask = d2 <= radius**2
    s, t, u = np.nonzero(mask)
    coords = list(zip(s, t, u))
    return coords

n=50
A = np.random.random((n,n,n))#Matrix of Hydrogels
A = 1*(A>.8)

#%%
n = 50 #=1um

l = int(0.9*n)
d = max(int(0.003*n),1)
m=15
print(d)
for f in range(1):
    
    canvas = np.zeros((n,n,n),dtype = np.int8)
    for i in range(m):
        
        x,y,z = np.random.randint(0,n,3)
        a,b = np.random.random(2)*[2*np.pi,np.pi]
        
        
        for j in range(l):
            X,Y,Z = np.array((x+j*np.sin(a)*np.cos(b),y+j*np.sin(a)*np.sin(b),z+j*np.cos(a)),dtype=int)
            X,Y,Z = X%n,Y%n,Z%n
            # print(X,Y,Z)
            canvas[X:X+d,Y:Y+d,Z:Z+d] = 1   

A = canvas
#%%

N=10000
check=[]
A_flat =A.flatten()
for i in range(N):
    ft = np.random.choice(len(A_flat))
    while A_flat[ft] == 1:
        ft = np.random.choice(len(A_flat))
        
        
    
    center = np.unravel_index(ft, A.shape)
    r=.1
    for j in range(1):
        r = 15*np.random.random()
        
        
        
        
        index = find_ind(A, np.array(center), r)
        val = [A[ind] for ind in index]
        if np.sum(val)<2:
            check.append(r)
        else:
            break
l=60
plt.hist(check,bins=30)
plt.plot(np.arange(0,m,.1),350*np.exp(-(2*np.pi*m*(np.arange(0,m,.1)/l)**2+4/3*np.pi*m*(np.arange(0,m,.1)/l)**3)))
plt.show()