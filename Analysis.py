# -*- coding: utf-8 -*-
"""
Created on Tue Feb 13 11:10:38 2024

@author: jhahn
"""

import sys
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
import tkinter as tk
from tifffile import TiffFile, imsave, TiffWriter, imread
from scipy.ndimage import distance_transform_edt
import cv2
import tempfile
import pandas as pd
from scipy.stats import gaussian_kde
from scipy.interpolate import UnivariateSpline
import seaborn as sns
# import Tifffile


def extract_scale_info(tiff_path):
    with tifffile.TiffFile(tiff_path) as tif:
        # Attempt to extract standard resolution tags
        try:
            x_resolution = tif.pages[0].tags['XResolution'].value
            y_resolution = tif.pages[0].tags['YResolution'].value
            print(x_resolution[0]/x_resolution[1],y_resolution[0]/y_resolution[1])
            return x_resolution[0]/x_resolution[1],y_resolution[0]/y_resolution[1]
            
        except KeyError:
            print("Standard resolution tags not found.")

        # Check for ImageJ-specific metadata, which may contain scale information
        ij_metadata = tif.imagej_metadata
        if ij_metadata is not None:
            if 'spacing' in ij_metadata:
                print(f"Z Spacing (microns per pixel): {ij_metadata['spacing']}")
            if 'unit' in ij_metadata:
                print(f"Unit of measurement: {ij_metadata['unit']}")
            if 'finterval' in ij_metadata:
                print(f"Frame interval: {ij_metadata['finterval']}")
            # ImageJ stores scales in microns per pixel for X and Y in the 'info' tag as a string
            if 'info' in ij_metadata:
                info = ij_metadata['info']
                print(f"Info: {info}")
                # Extract specific scale information from the 'info' string if possible
                # This part might require custom parsing depending on how the 'info' is formatted
        else:
            print("ImageJ metadata not found.")

def process_file(file_path):
    # Assuming the file contains numerical values, one per line
    # with open(file_path, 'r') as file:
    with Image.open(file_path) as img:
            array = np.array(img)
            
            # include tests how the data looks like!
            #2D, bool,int,float - hand out error or correct.
    return array

def process_folder(folder_path):
    mean_values = []
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            mean_values.append(process_file(file_path))
    return np.mean(mean_values)

def load_image_into_array(image_path):
    """Load a tif file into a numpy array."""
    with Image.open(image_path) as img:
        return np.array(img)

def generate_random_line(array_shape):
    """Generate start and end points of a random line within the array."""
    start = np.random.randint(0, array_shape[0]), np.random.randint(0, array_shape[1])
    end = np.random.randint(0, array_shape[0]), np.random.randint(0, array_shape[1])
    return start, end

def bresenham_line(start, end):
    """Generate points of a line using Bresenham's algorithm."""
    x0, y0 = start
    x1, y1 = end
    points = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        points.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
    return points

def analyze_pores_lines(array):
    """Analyze pores by simulating a random line and measuring intersections."""
    start, end = generate_random_line(array.shape)
    line_points = bresenham_line(start, end)
    pore_lengths = [array[y, x] == 0 for x, y in line_points]
    total_pore_length = sum(pore_lengths)
    number_of_pores = len([p for p in pore_lengths if p])
    return total_pore_length, number_of_pores, line_points

def plot_statistics(array, line_points):
    """Plot the image with the random line and statistics about pore coverage."""
    plt.imshow(array, cmap='gray')
    x_coords, y_coords = zip(*line_points)
    plt.plot(x_coords, y_coords, color='red')  # Plot the random line
    plt.title("Random Line Intersecting Pores")
    plt.show()
def get_pixels_in_radius_np(image, center, radius):
    """
    Extracts pixels within a specified radius around a center point in an image, using only NumPy.

    Parameters:
    - image: The input image as a 2D or 3D NumPy array.
    - center: A tuple (x, y) representing the center point (column x, row y).
    - radius: The radius around the center point.

    Returns:
    - A 2D NumPy array of pixels within the specified radius.
    """
    # Generate a grid of indices
    y, x = np.ogrid[:image.shape[0], :image.shape[1]]
    
    # Compute the distance from the center point (squared for efficiency)
    distance_squared = (x - center[0])**2 + (y - center[1])**2
    
    # Create a mask for pixels within the specified radius (squared)
    mask = distance_squared <= radius**2
    
    # Apply the mask to the image, extracting pixels within the radius
    pixels_in_radius = image[mask]

    return pixels_in_radius,mask
    
def analyze_pores_circles(array, num):
    w,h = array.shape
    max_r = max(w,h)
    zero_indices = np.where(array==0)
    xy = list(zip(zero_indices[1], zero_indices[0]))
    diameters = []
    canvas = np.copy(array.astype('float')/np.max(array)*1)
    for i in tqdm(range(num)):
        x,y = xy[np.random.choice(len(xy))]
        rmin = canvas[y,x]**2 -10
        if i ==400:
            print(max_r/2)
            max_r = max(diameters)*3
            print(max_r/2)
        value =1000
        r_old = max_r
        r = 1001
        while value > 0:
            
            
            r = (r_old-rmin) * np.random.random()+rmin
            
            
            pixels, mask = get_pixels_in_radius_np(array, (x,y), r)
            value = np.sum(pixels)
            r_old = r
            if (r_old-rmin)<1:
                # print('too small',num-i)
                break
            if value <= 0:
                d = r*2
                diameters.append(d)
                update_mask = mask & (canvas < d)
                canvas[update_mask] = d
            # plt.figure(d)
            # plt.imshow(canvas)
            
    return diameters, canvas
    

def calculate_distance_transform(array):
    """
    Calculate the distance transform of a binary array.

    Parameters:
    - binary_array: A binary numpy array where foreground pixels are 1 (True) and background pixels are 0 (False).

    Returns:
    - A numpy array of the same shape as binary_array, where each background pixel contains its distance to the nearest foreground pixel.
    """
    # Invert the binary array because distance_transform_edt calculates the distance to the nearest zero (background) pixel.
    # For our purpose, we want the distance from the background to the nearest foreground, so we invert the binary array.
    inverted_array = np.logical_not(array)

    # Calculate the distance transform
    distance_array = distance_transform_edt(inverted_array)

    return distance_array
def find_borders(label_array):
    # Create an empty array to store the border markings
    borders = np.zeros_like(label_array, dtype=bool)
    
    # Get the dimensions of the label array
    rows, cols = label_array.shape
    
    # Iterate over each pixel in the array (excluding the edges)
    for i in range(1, rows-1):
        for j in range(1, cols-1):
            # Get the current label
            current_label = label_array[i, j]
            
            # Check the neighbors; if any neighbor has a different label, mark this pixel as a border
            if (current_label != label_array[i+1, j] or
                current_label != label_array[i-1, j] or
                current_label != label_array[i, j+1] or
                current_label != label_array[i, j-1]):
                borders[i, j] = True
                
    return borders
def control_pores_circles(array, num,dist_array):
    w,h = array.shape
    max_r = max(w,h)
    zero_indices = np.where(array==0)
    xy = list(zip(zero_indices[1], zero_indices[0]))
    diameters = []
    canvas = np.copy(array.astype('float')/np.max(array)*1)
    for i in tqdm(range(num)):
        x,y = xy[np.random.choice(len(xy))]
        # rmin = canvas[y,x]**2 -10
        # if i ==400:
        #     print(max_r/2)
        #     max_r = max(diameters)*3
        #     print(max_r/2)
        value = 0
        # r_old = max_r
        r = dist_array[y,x]-1
        while value == 0:
            
            r+=.01
        #     # r = (r_old-rmin) * np.random.random()+rmin
            
            
            pixels, mask = get_pixels_in_radius_np(array, (x,y), r)
            value = np.sum(pixels)
        #     r_old = r
            # if (r_old-rmin)<1:
                # print('too small',num-i)
                # break
            if value > 0:
                d = r*2
                if r!=dist_array[y,x]:
                    print(r, dist_array[y,x])
                diameters.append(d)
                update_mask = mask & (canvas < d)
                canvas[update_mask] = d
            # plt.figure(d)
            # plt.imshow(canvas)
            
    return diameters, canvas


        
    #%%
def analyze(parameters,plot = True):

    paths = parameters["paths"]
    methods = parameters["methods"]
    executable_path = os.path.abspath(sys.argv[0])
    # executable_dir = os.path.dirname(executable_path)
    
    if methods["singleimage"]:
        if paths["file"] == 'dummy':
            # print('Dummy analysis')
            
            opened_image = paths["image"]
            img = opened_image
            dx_res = paths["dx"]
        elif paths["file"]:
            if paths["file"][-4:]!='.tif':
                tk.messagebox.showerror("No Tif!","Error! not a '.tif'")
           
                
            tk.messagebox.showinfo("File selected",f"file  {paths['file']} is chosen")
            img = load_image_into_array(paths["file"])
            
            kernel = np.ones((3,3), np.uint8)
            
            closed_image = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=1)
            opened_image = cv2.morphologyEx(closed_image, cv2.MORPH_OPEN, kernel, iterations=1)
            #dx_res: its value is given in pixels per micron
            dx_res,dy_res = extract_scale_info(paths["file"]) 
            if dx_res!=dy_res: 
                tk.messagebox.showerror('Scaleinformation','ScaleX and ScaleY is not similar')
        else:
             tk.messagebox.showerror("No File!","Error! no file selected")
                
            # canvas = np.zeros(img.shape)
        correction_factor = 6 # for 2 D images              
        filename = os.path.basename(paths["file"])

        dist_array,indices  = distance_transform_edt(opened_image,return_indices=True)
        diameter_array =dist_array.flatten()/dx_res
        diameter_array = diameter_array[diameter_array>0]
        expectation_value = np.round(np.mean(diameter_array*correction_factor),2)
        
        var = (np.mean(diameter_array**2) - np.mean(diameter_array)**2)**.5
        
        var2 = np.round(np.var(diameter_array*correction_factor),2)
        
        Std = np.round(np.std(diameter_array*correction_factor),2)

        # indices_flat = np.column_stack((indices[0].flatten(), indices[1].flatten()))
        # for i in range(10000):
        #     idx = np.random.randint(len(diameter_array))
        #     y,x=indices_flat[idx]
        #     radius = diameter_array[idx] /2   
            
        #     px,mask = get_pixels_in_radius_np(img, (x,y), radius)
        #     update_mask = mask & (canvas < radius)
        #     canvas[update_mask] = radius
       
        hist,bins = np.histogram(diameter_array,bins=40,density=True)
        
        ff = []
        fs = np.unique(diameter_array)
        for i in diameter_array:
            #fs[fs<i]
            ff.extend(np.arange(i,0,-.03))
            
        hist,bins = np.histogram(diameter_array,bins=40,density=True)
        
        bin_mid = (bins[:-1] + bins[1:]) / 2
        plt.plot(bin_mid,hist)

        #make data Smoother
        kde = gaussian_kde(diameter_array)
        x_grid = np.linspace(diameter_array.min(), diameter_array.max(), 1000)
        kde_densities = kde.evaluate(x_grid)
        # Calculate the expectation value (mean) from the histogram
        expectation_value_smooth = np.sum(x_grid*kde_densities*np.diff(x_grid)[0])*correction_factor
        # Calculate the variance from the histogram
        variance_hist_smooth = np.sum(((x_grid- expectation_value_smooth/correction_factor) ** 2)*kde_densities*np.diff(x_grid)[0])*correction_factor
        std_deviation_smooth = np.sqrt(variance_hist_smooth)
        
        # Calculate the expectation value (mean) from the histogram
        expectation_value_hist = np.sum(bin_mid*hist*np.diff(bins))*correction_factor
        # Calculate the variance from the histogram
        variance_hist = np.sum(((bin_mid- expectation_value_hist/correction_factor) ** 2)*hist*np.diff(bins))*correction_factor
        # Standard deviation is the square root of the variance
        std_deviation_hist = np.sqrt(variance_hist)
        
        print(f"Expectation Value:{expectation_value_smooth} ,{expectation_value_hist},{expectation_value}")
        print(f"Standard Deviation: {std_deviation_smooth } ,{std_deviation_hist}, {Std}")
        
        #  Variance Measurement
        
        
                
        if plot:
            plt.figure('Analysis Image')
            plt.imshow(opened_image, cmap='gray', alpha=0.5)
            plt.imshow(dist_array, cmap='hot', alpha=0.5)
            plt.show()
            
            plt.figure('Histogram')
            plt.plot(bin_mid, hist, color='green', label='Pore radius Orig')
            
            plt.plot(x_grid, kde_densities, color='blue', label='Pore_smooth')
            #expectation
            
            plt.plot(bin_mid, hist*bin_mid, color='red', label='Density*Pores')
            plt.plot(x_grid, kde_densities*x_grid, color='orange', label='Density*Pores')
            plt.plot([expectation_value_hist/6,expectation_value_hist/6],[0,max(hist)])
            plt.plot([expectation_value_smooth/6,expectation_value_smooth/6],[0,max(hist)])
            # plt.plot([expectation_value_hist,expectation_value_hist],[0,max(density)])
            # plt.plot([bin_midpoints[np.argmax(bin_midpoints * density * np.diff(bin_edges))],bin_midpoints[np.argmax(bin_midpoints * density * np.diff(bin_edges))]],[0,max(density)])
            plt.title('Density Graph')
            plt.xlabel('Pore diameter in [µm]')
            plt.ylabel('Density')
            plt.legend()
            plt.show()
            
            plt.figure('circle')
            plt.imshow(img, cmap='gray', alpha=0.5)
            img_c = np.zeros((img.shape[0], img.shape[1], 3))
            img_c[:, :, 0] = img
            canvas = cv2.circle(img_c, (600, 600), int(expectation_value/2), (0, 0, 255), -1)
            plt.imshow(canvas)
            plt.show()
            
            '''Output data for storing at a PC'''
            file_path = os.path.join(executable_path,filename)
            
            text_data =f"{paths['file']} \n Pore diameter {expectation_value} µm"
            cv_data  = pd.DataFrame({'Bins': bin_midpoints,'Pore Diameter in µm': density})
            # Specify the filename
            
            # Save the DataFrame to a csv file
            cv_data.to_csv(file_path+'.csv', index=False, sep=';', decimal=',')
            # plt.figure("result")
            # plt.imshow(img, cmap='gray')
            # plt.Circle(indices_flat[5000],ex2,color="red")
            # plt.show()
            # canvas = cv2.circle(img,(600,1600),int(expectation_value),(0,0,255),-1)
            # cv2.imshow("Porous network with most probable Diameter", img)
            if not paths["file"] == 'dummy':
                tk.messagebox.showinfo('Result:',f"Pore diameter {expectation_value} µm \n Max_Pore {np.round(max(diameter_array)/3,2)}")
                # with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmpfile:
                #     plt.savefig(tmpfile.name)# images
                with tempfile.NamedTemporaryFile(delete=False, mode='w+', suffix='.txt') as tmpfile:
                    
                    tmpfile.write(text_data) # text
                # with tempfile.NamedTemporaryFile(delete=False, mode='w+', newline='', suffix='.csv') as tmpfile:
                #     writer = csv.writer(tmpfile) # tabele
                #     writer.writerows(rows)
                    
                    
                # Provide the user with instructions to save the file permanently
                print(f"Temporary file created at {tmpfile.name}. Please move this file to a permanent location.")
            else:
                print('Result:',f"Pore diameter {expectation_value} µm \n Max_Pore {np.round(max(diameter_array)/3,2)}")

    else:
        if paths["folder"] and paths["dest"]:
            files = os.listdir(paths["folder"])
            path_save = os.path.join("Analysis_file",paths["dest"])
            # with open(path_save, 'a') as file:
            for file in files:
                    path = os.path.join(file,paths["folder"])
                    img = load_image_into_array(path)
                    dist_array  = distance_transform_edt(img)
                    diameter_array =dist_array.flatten()*2
                    
                    expectation_value = sum([ d/len(diameter_array[diameter_array>0]) for d in diameter_array[diameter_array>0]])
                    # file.write(file+","+expectation_value+","+max(diameter_array) + '\n')
            
        else:
            
            tk.messagebox.showerror("No Folder!","Error! no folder(s) selected")
                
    if not paths["file"] == 'dummy':tk.messagebox.showinfo("Completed", "Analysis is completed successfully")
    if paths["file"] == 'dummy': return expectation_value
        
        
        # if paths["folder"]:
        #     tk.messagebox.showinfo("Folder selected",f"folder  {paths['folder']} is chosen")
        # else:
        #     tk.messagebox.showerror("No Folder!","Error! you must chose a folder")
    
    # parameters("methods")
    # if single_image:
    #     image_path = file_path  # Assuming the file_path is an image
    #     img = plt.imread(image_path)
    #     plt.imshow(img)
    #     plt.show()
    
    
    
#%%
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage.segmentation import find_boundaries
from skimage.measure import label
from kneed import KneeLocator
try:
    parameters = {"paths": {"file":file_path.get(), "folder":folder_path.get(),"dest": dest_folder_path.get()},"methods":{"singleimage": single_image.get(),"simple": simple_output.get()}}
    a =True
except:
    a = False
if a:
    paths = parameters["paths"]
    methods = parameters["methods"]
    image = load_image_into_array(paths["file"])
    kernel = np.ones((3,3), np.uint8)
    closed_image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=1)
    image = cv2.morphologyEx(closed_image, cv2.MORPH_OPEN, kernel, iterations=1)
    porosity = np.sum(image<0.5)/(image.shape[0]*image.shape[1])*100
    labels = label(image)
    correction_factor = 6
    labels_max = []
    labels_area = []
    distance = ndi.distance_transform_edt(image)
    distance_array = distance[distance>0]
    dx_res,dy_res = extract_scale_info(paths["file"])
    
    for l in range(np.max(labels)):
        if l==0: continue
        labels_area.append((np.sum(labels==l)*dx_res**2))
        labels_max.append(np.max(distance[labels==l])*dx_res)
        
    
    hist,bins = np.histogram(labels_area,bins = 150)
    thresh = bins[2]
    threshold = []
    for l, area in enumerate(labels_area):
        if area<thresh:
            threshold.append(labels_max[l])
    threshold = np.mean(threshold)        
    
    plt.figure('Histogram')
    plt.hist(labels_max,bins = 50)
    plt.show()
    # image=load_image_into_array("Y:\data exchange\Mitarbeiter\Jonas Hahn\Drop your DATA here\Lys\Sample1_etched13_crop.tif")
    # distance = load_image_into_array("Y:\data exchange\Mitarbeiter\Jonas Hahn\Drop your DATA here\Lys\Sample1_etched13_crop.tif")
    # Now we want to separate the two objects in image
    # Generate the markers as local maxima of the distance to the background
    
    pores = []
    canvas = np.zeros_like(image,dtype=int)
    coord_len = []
    for i in tqdm(np.arange(3,100,1)):
        coords = peak_local_max(distance, footprint=np.ones((i,i)), labels=image)
        coord_len.append(len(coords))

    knee_locator = KneeLocator(np.arange(3,100,1), coord_len, curve='convex', direction='decreasing')
    cluster_point = knee_locator.elbow
    coords = peak_local_max(distance, footprint=np.ones((cluster_point,cluster_point)), labels=image)
        # plt.figure("coords")
        # plt.imshow(image)
        # plt.scatter(coords[:,1],coords[:,0])
        # plt.show()
    mask = np.zeros(distance.shape, dtype=bool)
    mask[tuple(coords.T)] = True
    # mask = np.logical_not(mask)
    markers, _ = ndi.label(mask)
    labels = label(image)
    labels_ws = watershed(-distance, markers, mask=image)
    
    labels_max = []
    labels_area = []
    labels_max_ws = []
    labels_area_ws = []
    
    for l in range(np.max(labels)):
        if l==0: continue
        labels_area.append((np.sum(labels==l)/dx_res**2))
        labels_max.append(np.max(distance[labels==l])/dx_res*2)
    for l in range(np.max(labels_ws)):
        if l==0: continue
        labels_area_ws.append((np.sum(labels_ws==l)*dx_res**2)**.5)
        labels_max_ws.append(np.max(distance[labels_ws==l])*dx_res*2)
        
            
    plt.figure('Histogram of Pores')
    plt.hist(labels_area,bins = 50,label ='Area Original')
    plt.hist(labels_area_ws,bins = 50,label ='Area Watershed')
    plt.xlabel("Pore Area in [^2]")
    plt.legend()
    plt.show()
    
    
    plt.figure('Histogram of Pores Max Diameter')
    
    plt.hist(labels_max_ws,bins = 50,label = 'Max Diameter Original')
    plt.hist(labels_max_ws,bins = 50,label = 'Max Diameter Watershed')
    plt.xlabel("Max diameter in ")
    plt.legend()
    plt.show()    
    
        
    sampling_data = []    
    # for _ in range(300):
    #     chosen_labels = np.unique(np.random.choice(labels_ws.flatten()[labels_ws.flatten()>0],15))
    #     chosen_data = []
    #     for lab in chosen_labels:
    #         chosen_data.extend(distance[labels_ws==lab].flatten())
    #     sampling_data.append(np.mean(chosen_data*correction_factor)/dx_res)
    for _ in range(3300):
        # chosen_labels = np.unique(np.random.choice(labels_ws.flatten()[labels_ws.flatten()>0],15))
        # chosen_data = []
        # for lab in chosen_labels:
        #     chosen_data.extend(distance[labels_ws==lab].flatten())
        sampling_data.append(np.mean(distance_array[np.random.randint(0,len(distance_array),100)]*correction_factor)/dx_res )    
    
    
    expectation_value = np.mean(distance_array*correction_factor)/dx_res    
    
    hist, bins = np.histogram(distance_array/dx_res  ,bins = 300, density = True)
    bins_mid = (bins[:-1]+bins[1:])/2
    exp = np.sum(hist*bins_mid*np.diff(bins)*correction_factor)
    var = np.sum(hist**2*(bins_mid*np.diff(bins)*correction_factor))-np.sum(hist*bins_mid*np.diff(bins)*correction_factor)**2 
    
    var = np.sum(hist*(bins_mid*np.diff(bins)-np.sum(hist*bins_mid*np.diff(bins)))**2)*correction_factor
    std = var**.5
    print(expectation_value,exp,std)
    print(np.mean(sampling_data),np.var(sampling_data)**.5)
    
    

    plt.figure('Poresize Distribution')
    plt.hist(sampling_data,bins=50,label = "Poresize distribution")
    plt.legend()
    plt.show()
    
    # labels = watershed(distance)
    # print(np.max(labels))
    pores.append(np.max(labels_ws))
    border = find_borders(labels_ws)
    canvas[border] = i
    for j in range(np.max(labels_ws)):
        canvas[labels_ws==j] = np.max(distance[labels_ws==j])*2*dx_res
    # pores.append(np.mean(poresize_pores))
    
    
    plt.figure(i)
    plt.imshow(image,alpha = .5)
    # plt.imshow(border,alpha = .2,cmap='Blues')
    
    plt.imshow(canvas,alpha = .5,cmap='hot')
    
    
    fig, axes = plt.subplots(ncols=3, figsize=(9, 3), sharex=True, sharey=True)
    ax = axes.ravel()
    
    ax[0].imshow(image, cmap=plt.cm.gray)
    ax[0].set_title('Overlapping objects')
    ax[1].imshow(-distance, cmap=plt.cm.gray)
    ax[1].set_title('Distances')
    ax[2].imshow(labels, cmap=plt.cm.nipy_spectral)
    ax[2].set_title('Separated objects')
    
    for a in ax:
        a.set_axis_off()
    
    fig.tight_layout()
#     plt.show()  
#%%
# if __name__ == "__main__":
#     parameters = json.loads(sys.argv[1])
#     num = 1000
#     #ash
#     array = load_image_into_array(r'Y:/data exchange/Mitarbeiter/Jonas Hahn/Drop your DATA here/Ash/folder segmented/cryogel crosssection_001 new.tif')
#     #lys
    # array = load_image_into_array(r"Y:\data exchange\Mitarbeiter\Jonas Hahn\Drop your DATA here\Lys\Sample1_segmented.tif")
#     def create_dummy(size,kernel,threshold):
#         import numpy as np
#         import matplotlib.pyplot as plt
#         from scipy.ndimage import gaussian_filter
#         array = np.random.random(size)
#         array = gaussian_filter(array, kernel)
#         array = array < threshold
#         return array*1
#     # array = create_dummy((1500,2000), 50,.5)
#     dist_array = calculate_distance_transform(array)
    
#     # diameters2, canvas2 = control_pores_circles(array, num,dist_array)
#     diameter_array =dist_array.flatten()*2
#     # diameters, canvas = analyze_pores_circles(array, num)
#     # print('loose value', 1-len(diameters)/num )
#     result_window = tk.Tk()
#     result_window.title("Analysis Result")
#     ex2 = sum([ d/len(diameter_array) for d in diameter_array[diameter_array>0]])
#     tk.Label(result_window, text=f"Your input was: {ex2}", pady=20).pack()
#     plt.figure('Histogram')
#     # plt.hist(diameters,bins=40,density=True)
#     plt.hist(dist_array[dist_array>0],bins=180, alpha=.5,density=True)
#     plt.show()
    
#     # plt.figure('Image')
#     # plt.imshow(canvas)
#     # plt.colorbar()
#     # plt.show()
    
#     # ex1 = sum([ d/len(diameters) for d in diameters])
    
#     # print(ex1,ex2,np.max(dist_array),np.max(diameters))
#     # print(ex2)
#     result_window.mainloop()

# 
#     # print('hello world')
#     parameters = json.loads(sys.argv[1])
    
#     if parameters['file']:  # If a file path is provided
#         img = process_file(parameters['file'])
#         stat_circ = analyze_pores_circles(img, 100)
#         stat_line = analyze_pores_lines(img,100)

#%%
import tifffile

def extract_metadata_tifffile(tiff_path):
    """Extract metadata using tifffile."""
    with tifffile.TiffFile(tiff_path) as tif:
        metadata = {
            "image_shape": tif.pages[0].shape,
            "image_dtype": tif.pages[0].dtype,
        }
        # TIFF tags
        tags = {}
        for tag in tif.pages[0].tags.values():
            tags[tag.name] = tag.value
        metadata["tags"] = tags
        
        # Additional metadata like OME-XML
        if hasattr(tif, 'ome_metadata'):
            metadata["ome_metadata"] = tif.ome_metadata
        return metadata




# Extract and print scale information
# Path to your TIFF file
if False:
    tiff_path = paths['file']
    
    extract_scale_info(tiff_path)
    # Extract metadata
    tifffile_metadata = extract_metadata_tifffile(tiff_path)
    
    # Display metadata
    
    # print("\nMetadata extracted using tifffile:")
    # print(tifffile_metadata)


