# -*- coding: utf-8 -*-
"""
Created on Tue Nov 22 14:39:45 2022

@author: jhahn
"""

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time

from Simulation_porousity import micado
from ashish_get_pore_mesh import ash_gel1
from Kath_gel import kath_gel1, get_raw_data
from Hull_of_foam import *
from plotly.offline import plot
import plotly.io as pio
import plotly.graph_objects as go
# import porespy as ps
pio.renderers.default='browser'
#size
N=30
#create foam
s,w,h = 20,40,50
# foam = np.zeros((s,w,h))
# foam[[1,-1],[1,-1],:] = 1
n=100
# foam = micado(n,d:=15,1,v:=.5)

def get_meshsize(foam,dx=1,dz=1, n_spheres = 500,hull1=False,r=0):
        a = np.sum((np.sum(foam,axis=0)),axis=0)
        b,c = a.nonzero()[0][[0,-1]]
        foam = foam[:,:,b:c+1]
        a = np.sum((np.sum(foam,axis=0)),axis=1)
        b,c = a.nonzero()[0][[0,-1]]
        foam = foam[:,b:c+1,:]
        a = np.sum((np.sum(foam,axis=1)),axis=1)
        b,c = a.nonzero()[0][[0,-1]]
        foam = foam[b:c+1,:,:]    
        s,w,h = foam.shape
        
        # X,  Y,Z = np.meshgrid(  range(w),range(s),range(h), indexing = 'ij')
        if r== 0: r = w
        radius = np.arange(0,r,r/100)
        Prob = np.zeros(len(radius))
        in_radii = []
        test_radii = np.copy(radius)
        vals=[]
        if hull1!=False: hull1 = hull1

        pbar = tqdm(total = n_spheres)
        while len(in_radii)<n_spheres:
            
            x,y,z = np.random.random(3)*[s-1,w-1,h-1]
            if hull1 !=False:
                zmin, zmax = hull1[ np.ravel_multi_index((int(np.round(x,0)),int(np.round(y,0))), (w,h))]
                dzm = zmax-zmin
                z = np.random.random()*dzm+zmin 
            else: 
                dzm = 1
            
                
            if foam[int(x),int(y),int(z)]!=0: continue
            # if not test_hull(hull1,z,x,y,w,h): print('Error');continue
            pbar.update(1)
            #cop out something
            st = 10
            summe=0
            while summe< 80:
                
                st += 60
                new_canvas = foam[max(0,int(x)-st):min(s,int(x)+st),max(0,int(y)-st):min(w,int(y)+st),max(0,int(z)-st):min(int(z)+st,h)]
                summe = np.sum(new_canvas)
            
            S,W,H = new_canvas.shape
            X,  Y,Z = np.meshgrid(range(S),range(W),  range(H), indexing='ij')

            x,y,z = min(x,st),min(y,st),min(z,st)
            # test_radii = np.arange(1,250)
            for i,r in enumerate(test_radii):
                
                sphere =  (Y - y)**2+ ((Z-z)/(dz/dx))**2+(X - x)**2 < (r)**2
                val=np.sum(new_canvas[sphere])
                vals.append(val)
                if val>0:
                    break
                

            in_radii.append(r-1)    
            if len(in_radii)==0: # plot one time 
                plt.figure(str(r))
                new_canvas = new_canvas*1
                new_canvas[np.unravel_index(np.where(new_canvas[sphere]!=0),new_canvas.shape)] += 2
                
                plt.imshow(new_canvas[:,:,st])
                # ax = fig.add_subplot(projection='3d')
                # ax.voxels(new_canvas, facecolors='b',alpha =.4)
      
                # ax.voxels(sphere, facecolors='g',alpha =.1)
                # ax.voxels(new_canvas[np.unravel_index(np.where(new_canvas[sphere]!=0),new_canvas.shape)], facecolors='r',alpha =.1)
                plt.show()
                # return new_canvas
                
                
                
            Prob[:max(0,i-1)]+=dzm        
        
        return Prob, radius
# im0 = ps.generators.blobs(shape=shape, porosity = .3,blobiness = 5, divs = 5)
# im0 = ps.generators.lattice_spheres(shape=shape, r=15)
shape = (n,n,n)
im0 = grid(shape,5)
im0 = ps.generators.overlapping_spheres(shape, r=5, porosity=.2)
im0 = np.where(im0==0,1,0)
Prob, rad = get_meshsize(im0,r=15,n_spheres=500)
plt.figure(1)
plt.plot(rad*2,Prob/max(Prob))
plt.title('Probabolity of spheres in a 3D network')
plt.xlim((0,10))
plt.xlabel('Diameter of spheres in pixels')
plt.ylabel('Probability')

plt.figure(2)
plt.imshow(im0[int(np.random.random()*n),:,:])
print(2*rad [np.argmax(rad*Prob)])
plot_surface(im0, depth=15)
        #%%
        
mesh_thr = []

threshholds = np.arange(3,12,.2)
num_images = 2
time1 = time.time()
num,num_files = get_raw_data(0,0)
for file in range(num_files):
    num,num_files = get_raw_data(0,file)
    for num in range(num_images):
        f_num = 1
        # foam,dx,dz = ash_gel1(thr,f_num,r'Y:\data exchange\Mitarbeiter\Kathrin Döhla\Confocal') #get foam
        foam,dx,dz,num_images = kath_gel1(num,file)
        foam = foam.astype(np.uint8)
        
        #reduce foam
        # foam = np.zeros((50,50,50))
        # foam [3:-5,8:-16,17:-10]=1
        a = np.sum((np.sum(foam,axis=0)),axis=0)
        b,c = a.nonzero()[0][[0,-1]]
        foam = foam[:,:,b:c+1]
        a = np.sum((np.sum(foam,axis=0)),axis=1)
        b,c = a.nonzero()[0][[0,-1]]
        foam = foam[:,b:c+1,:]
        a = np.sum((np.sum(foam,axis=1)),axis=1)
        b,c = a.nonzero()[0][[0,-1]]
        foam = foam[b:c+1,:,:]
        # print(foam.shape)
        
        hull1 = hull(foam,25)
        s,w,h = foam.shape
        
        X,  Y,Z = np.meshgrid(  range(w),range(s),range(h))
    
        # N = min([s,w,h])
        # find out mesh shize
        radius = np.arange(0,int(w),1).astype(np.uint8)
        n=500
        Prob = np.zeros(len(radius))
        # def meshsize(foam,n):
        in_radii = []
        test_radii = np.copy(radius)
        vals=[]
        hull1 = hull(foam,25)
        ss=0
        
        for i in hull1:
            a,b=i
            ss+=b-a
        print('Porosity:', porosity:=ss/np.sum(foam))
        j=0
        pbar = tqdm(total = 500)
        while len(in_radii)<400:
            j+=1
            x,y,z = np.random.random(3)*[s-1,w-1,h-1]
            zmin, zmax = hull1[ np.ravel_multi_index((int(np.round(x,0)),int(np.round(y,0))), (w,h))]
            dzm = zmax-zmin
            
            z = np.random.random()*dzm+zmin 
            if foam[int(x),int(y),int(z)]!=0: continue
            if not test_hull(hull1,z,x,y,w,h): print('Error');continue
            pbar.update(1)
            #cop out something
            st = 10
            summe=0
            while summe< 800:
                
                st += 60
                new_canvas = foam[max(0,int(x)-st):min(s,int(x)+st),max(0,int(y)-st):min(w,int(y)+st),max(0,int(z)-st):min(int(z)+st,h)]
                summe = np.sum(new_canvas)
            
            S,W,H = new_canvas.shape
            X,  Y,Z = np.meshgrid(range(S),range(W),  range(H), indexing='ij')
            mmax = int(st *1.74)+1
            x,y,z = min(x,st),min(y,st),min(z,st)
            # test_radii = np.arange(min(0,int((st-15) *1.74)-5),mmax+55,1)
            test_radii = np.arange(1,250)
            for i,r in enumerate(test_radii):
                
                sphere =  (Y - y)**2+ ((Z-z)/(dz/dx))**2+(X - x)**2 < (r)**2
                val=np.sum(new_canvas[sphere])
                vals.append(val)
                if val!=0:
                    break
                
            
            # r_indx = np.where(radius == r)[0][0]
            in_radii.append(r-1)    
            
            Prob[:max(0,r-1)]+=dzm
            
            if j%300==0 and False :
                fig = plt.figure(1)
                ax = fig.add_subplot(111, projection='3d')
                ax.voxels(new_canvas, facecolors='b',alpha =.4)
      
                # ax.voxels(sphere, facecolors='g',alpha =.1)
                # ax.voxels(new_canvas[np.unravel_index(np.where(new_canvas[sphere]!=0),new_canvas.shape)], facecolors='r',alpha =.1)
                plt.show()
                # fig= go.Figure(data=go.Isosurface(
                #     x=X.flatten(),
                #     y=Y.flatten(),
                #     z=Z.flatten(),
                #     value=new_canvas.flatten(),
                #     isomin=1,
                #     isomax=2,
                # ))
                # fig= go.Figure(data=go.Isosurface(
                #     x=X.flatten(),
                #     y=Y.flatten(),
                #     z=Z.flatten(),
                #     value=sphere.flatten(),
                #     isomin=1,
                #     isomax=2,
                # ))
    
                # fig.show()
        pbar.close()
        Meshsize = radius*Prob/Prob[0]
        print('Meshsize ',str(file),' file, ',num,' image',':', meshsize:=dx*2*radius[np.argmax(Meshsize)],'µm')
        mesh_thr.append(meshsize)
        Vol_ges = (s*w*h)*dx**3
        print('PoreVol: ', (Vol_ges-np.sum(foam)*dx**3)/(Vol_ges/(np.pi*3/4*(meshsize/2)**3)),'Pores: ',int(Vol_ges/(np.pi*3/4*(meshsize/2)**3)))
        print('Cost:', 400/j)
        print((time.time()-time1)/60,'min')
        if False:
            plt.figure('mesh')
            # plt.plot(radius*2,Prob/Prob[0])
            # plt.plot(radius,np.exp(-d*v/30**3*np.pi*radius.astype(float)**2 - 4/3*np.pi*v/180**3*radius.astype(float)**3),'-.')
            
            plt.plot(radius*2,Meshsize/max(Meshsize))
            plt.xlim((0,120))
            plt.ylim((0.01,1))
            plt.xlabel('Meshsize')
            plt.ylabel('Probability')
            plt.show()
plt.figure('Meshsizes')
plt.scatter(np.arange(len(mesh_thr)),mesh_thr)
plt.xlabel('Experiments')
plt.ylabel('Meshsize')
plt.show()

