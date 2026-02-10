# -*- coding: utf-8 -*-
"""
Created on Wed Mar 27 19:34:10 2024

@author: jhahn
"""


import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tkinter as tk
from tifffile import TiffFile
from scipy.ndimage import distance_transform_edt
try:
    import cv2
except ModuleNotFoundError:
    cv2 = None
import tempfile
import pandas as pd

from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage.measure import label
from kneed import KneeLocator
from datetime import datetime


def _morphology_close_open(binary_image):
    kernel = np.ones((3, 3), np.uint8)
    if cv2 is not None:
        closed_image = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, kernel, iterations=1)
        return cv2.morphologyEx(closed_image, cv2.MORPH_OPEN, kernel, iterations=1)

    structure = np.ones((3, 3), dtype=bool)
    closed_image = ndi.binary_closing(binary_image > 0, structure=structure, iterations=1)
    opened_image = ndi.binary_opening(closed_image, structure=structure, iterations=1)
    return opened_image.astype(binary_image.dtype)


def _draw_filled_circle(image, center, radius, color):
    radius = max(int(radius), 0)
    if cv2 is not None:
        return cv2.circle(image, center, radius, color, -1)

    canvas = image.copy()
    yy, xx = np.ogrid[:canvas.shape[0], :canvas.shape[1]]
    mask = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius ** 2
    canvas[mask] = color
    return canvas


def extract_scale_info(tiff_path):
    with TiffFile(tiff_path) as tif:
        # Attempt to extract standard resolution tags
        try:
            x_resolution = tif.pages[0].tags['XResolution'].value
            y_resolution = tif.pages[0].tags['YResolution'].value
            # print(x_resolution[0]/x_resolution[1],y_resolution[0]/y_resolution[1])
            return x_resolution[0]/x_resolution[1],y_resolution[0]/y_resolution[1]
            
        except KeyError:
            print("Standard resolution tags not found.")

        # Check for ImageJ-specific metadata, which may contain scale information
        try:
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
        except:
            print("ImageJ metadata not found. Using 1 px = 1 micron")
            return 1,1
def process_file(file_path):
    # Assuming the file contains numerical values, one per line
    # with open(file_path, 'r') as file:
    with Image.open(file_path) as img:
            array = np.array(img)
            
            # include tests how the data looks like!
            #2D, bool,int,float - hand out error or correct.
    return array

def process_folder(folder_path, executable_path, plot):
    mean_values = []
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            process_single_file(file_path, executable_path, plot)
    return np.mean(mean_values)

def load_image_into_array(image_path):
    """Load a tif file into a numpy array."""
    with Image.open(image_path) as img:
        return np.array(img/np.max(img)).astype("float")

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
                
def find_reasonable_scale_bar_length(image_width_pixels, dx, fraction_of_image=0.1):
    """
    Find a reasonable scale bar length given an image width in pixels and
    pixels per micrometer (dx). The scale bar length is determined to be a
    reasonable fraction of the image width.
    
    Parameters:
    - image_width_pixels: Width of the image in pixels.
    - dx: Number of pixels per micrometer.
    - fraction_of_image: Desired fraction of the image width for the scale bar.
    
    Returns:
    - A reasonable scale bar length in micrometers or millimeters.
    """
    # Convert image width from pixels to micrometers
    image_width_um = image_width_pixels / dx
    
    # Desired scale bar length in micrometers, as a fraction of the image width
    desired_length_um = image_width_um * fraction_of_image
    
    # Define a set of "nice" scale bar lengths in micrometers and millimeters
    nice_lengths_um_mm = [1, 2, 5, 10, 20, 50, 100,150, 200, 500, 1000, 2000, 5000, 10000]  # Up to 10 mm
    
    # Find the closest "nice" length to our desired length
    closest_length = min(nice_lengths_um_mm, key=lambda x: abs(x - desired_length_um))
    
    # Check if we should use mm for the label
    if closest_length >= 1000:
        label = f'{closest_length / 1000} mm'
    else:
        label = f'{closest_length} µm'
    
    # Convert the chosen length back to pixels for drawing
    scale_bar_length_pixels = closest_length * dx
    
    return closest_length, scale_bar_length_pixels, label
              
def process_single_file(paths,save_path,plot):
    if paths["file"] == 'dummy':
        # print('Dummy analysis')
        
        opened_image = paths["image"]
        img = opened_image
        dx_res = paths["dx"]
    elif paths["file"]:
        # check image
        if paths["file"][-4:]!='.tif':
            raise ValueError("Selected file is not a .tif")

        
        img = load_image_into_array(paths["file"])

        if len(np.unique(img.flatten()))!=2:
            raise ValueError("Image is not binary/segmented (expects exactly two unique values)")
        opened_image = _morphology_close_open(img)

        #dx_res: its value is given in pixels per micron
        print(paths["file"])
        dx_res,dy_res = extract_scale_info(paths["file"]) 
        if dx_res!=dy_res: 
            raise ValueError('Scale information mismatch: X and Y resolution differ')
    else:
         tk.messagebox.showerror("No File!","Error! no file selected")
    img = img.astype('uint8')
    opened_image = opened_image.astype('uint8')
    correction_factor = 6 # for 2 D images              
    filename = os.path.basename(paths["file"])
    file_path = os.path.join(save_path,filename)

    dist_array,indices  = distance_transform_edt(opened_image,return_indices=True)
    diameter_array =dist_array.flatten()/dx_res
    diameter_array = diameter_array[diameter_array>0]
    expectation_value = np.round(np.mean(diameter_array*correction_factor),5)
    
    hist,bins = np.histogram(diameter_array,bins=40,density=True)
    bin_mid = (bins[:-1] + bins[1:]) / 2
    labels = label(img)
    Porosity = np.round((1-np.sum(img==0)/np.sum(img>-1))*100,3)
    #watershed

    canvas = np.zeros_like(img,dtype=int)
    coord_len = []
    
    coords_num = np.concatenate((np.arange(3,10,1),np.arange(2,10,1)**2+6))
 
    for i in coords_num:
        coords = peak_local_max(dist_array, footprint=np.ones((i,i)), labels=img)
        coord_len.append(len(coords))

    knee_locator = KneeLocator(coords_num, coord_len, curve='convex', direction='decreasing')
    cluster_point = knee_locator.elbow
    coords = peak_local_max(dist_array, footprint=np.ones((cluster_point,cluster_point)), labels=img)

    mask = np.zeros(dist_array.shape, dtype=bool)
    mask[tuple(coords.T)] = True
    markers, _ = ndi.label(mask)

    labels_ws = watershed(-dist_array, markers, mask=img)
    if plot:
        scale_bar_length_um, scale_bar_length_pixels, scale_bar_label = find_reasonable_scale_bar_length(img.shape[1], dx_res)
        bar_height = int(scale_bar_length_pixels/7)  # Arbitrary height for the scale bar
        bar_start_x = img.shape[1] - scale_bar_length_pixels - bar_height  # 10 pixels from the right edge
        bar_start_y = img.shape[0] - 2*bar_height  # 10 pixels from the bottom edge
        scale_bar = plt.Rectangle((bar_start_x, bar_start_y), scale_bar_length_pixels, bar_height, color='white')
        
        
        plt.figure(title:='Characteristic Circle')
        plt.title("Characteristic Pore Diameter")
        plt.imshow(img, cmap='gray', alpha=0.5)
        img_c = np.zeros((img.shape[0], img.shape[1], 3))
        img_c[:, :, 0] = img
        canvas = _draw_filled_circle(img_c, (600, 600), expectation_value/2*dx_res, (0, 0, 255))
        # canvas = cv2.circle(img_c, (600, 600), int((expectation_value+standard_error)/2), (0, 0, 255,.3), -1)
        plt.imshow(canvas)
        plt.gca().add_patch(scale_bar)
        plt.axis("off")
        plt.text(bar_start_x, bar_start_y , scale_bar_label, color='black', verticalalignment='top')
        plt.savefig(os.path.join(save_path,title+'.png'), bbox_inches='tight')
        plt.show()
        scale_bar = plt.Rectangle((bar_start_x, bar_start_y), scale_bar_length_pixels, bar_height, color='white')
        
        plt.figure(title:='Analysis Image')
        plt.imshow(opened_image, cmap='gray', alpha=0.5)
        plt.imshow(dist_array, cmap='hot', alpha=0.5)
        plt.axis("off")
        plt.gca().add_patch(scale_bar)
        plt.title("Distance Map")
        plt.text(bar_start_x, bar_start_y, scale_bar_label, color='black', verticalalignment='top')
        plt.savefig(os.path.join(save_path,title+'.png'), bbox_inches='tight')
        
        border = find_borders(labels_ws)
        canvas[border] = 255
        for j in range(np.max(labels_ws)):
            canvas[labels_ws==j] = np.max(dist_array[labels_ws==j])*2*dx_res
        scale_bar = plt.Rectangle((bar_start_x, bar_start_y), scale_bar_length_pixels, bar_height, color='white')
        
        
        plt.figure(title:='Watershed Pore segmented')
        plt.title("Artificial Pore Segmentation")
        plt.imshow(img,alpha = .5) 
        plt.imshow(canvas,alpha = .9,cmap='Greys')
        plt.gca().add_patch(scale_bar)
        
        plt.text(bar_start_x, bar_start_y , scale_bar_label, color='black', verticalalignment='top')
        plt.axis("off")
        plt.savefig(os.path.join(save_path,title+'.png'), bbox_inches='tight')
        plt.show()



        plt.show()
        plt.figure(title:='Histogram')
        plt.plot(bin_mid, hist, color='green', label='Pore radius Orig')
        plt.title("Probability of free space in pore")
        plt.xlabel('Distances in [µm]')
        plt.savefig(os.path.join(save_path,title+'.png'), bbox_inches='tight')
        plt.show()
        
        #expectation
        sampling_data = []   
        for _ in range(3300):
            sampling_data.append(np.mean(diameter_array[np.random.randint(0,len(diameter_array),100)]*correction_factor)/dx_res )    
        
        plt.figure(title:="Sampling distribution")
        plt.hist(sampling_data,bins=50,label = "Poresize distribution")
        plt.title('Poresize Distribution')
        plt.xlabel('Pore diameter in [µm]')
        plt.ylabel('Density')
        plt.legend()
        plt.savefig(os.path.join(save_path,title+'.png'), bbox_inches='tight')
        plt.show()
        
        #Watershed Images:
            
        labels_max = []
        labels_area = []
        labels_max_ws = []
        labels_area_ws = []
        
        for l in range(np.max(labels)):
            if l==0: continue
            labels_area.append((np.sum(labels==l)/dx_res**2))
            labels_max.append(np.max(dist_array[labels==l])/dx_res*2)
        for l in range(np.max(labels_ws)):
            if l==0: continue
            labels_area_ws.append((np.sum(labels_ws==l)*dx_res**2)**.5)
            labels_max_ws.append(np.max(dist_array[labels_ws==l])*dx_res*2)
            
                
        plt.figure(title:='Histogram of Pores')
        plt.hist(labels_area,bins = 50,label ='Area Original',alpha = .4)
        plt.hist(labels_area_ws,bins = 50,label ='Area Watershed',alpha = .4)
        plt.xlabel("Pore Area in [µm^2]")
        plt.title("Single Pores Area Analysis")
        plt.legend()
        plt.savefig(os.path.join(save_path,title+'.png'), bbox_inches='tight')
        plt.show()
        
        
        plt.figure(title:='Histogram of Pores Max Diameter')
        
        plt.hist(labels_max_ws,bins = 50,label = 'Max Diameter Original',alpha = .4)
        plt.hist(labels_max_ws,bins = 50,label = 'Max Diameter Watershed',alpha = .4)
        plt.xlabel("Max diameter in [µm]")
        plt.legend()
        plt.title("Single Pores Max Diameter Analysis")
        plt.savefig(os.path.join(save_path,title+'.png'), bbox_inches='tight')
        plt.show()    
        
        
        standard_error = np.std(sampling_data)
        

        
        '''Output data for storing at a PC'''
        
        
        text_data =f"{paths['file']} \n Pore diameter {np.round(expectation_value,2)}+-{np.round(standard_error,2)} µm \n Porosity: {Porosity} % Amount of Pores {np.max(labels)} Amount of Pores after Watershed (optimized) {np.max(labels_ws)}"
        cv_data  = pd.DataFrame({'Bins': bin_mid,'Pore Radii in µm': hist})
        

        
        # Save the DataFrame to a csv file
        cv_data.to_csv(file_path+'.csv', index=False, sep=';', decimal=',')
        
        if not paths["file"] == 'dummy':
            with open(os.path.join(save_path,'Results.txt'), 'w') as file:    
                file.write(text_data)
        # Return structured results instead of using UI dialogs
        return {
            'file': paths.get('file', 'dummy'),
            'save_base': file_path,
            'pore_diameter_um': float(np.round(expectation_value, 5)),
            'porosity_percent': float(Porosity),
            'num_pores': int(np.max(labels)),
            'num_pores_ws': int(np.max(labels_ws)),
            'max_pore_diameter_um': float(np.round(np.max(dist_array)/dx_res*2, 4)),
        }
                        
                
def analyze(parameters,plot = True):

    paths = parameters["paths"]
    methods = parameters["methods"]
    executable_path = os.path.dirname(os.path.abspath(__file__))
    date = datetime.now().strftime("%Y%m%d")
    save_path = os.path.join(executable_path, f"Results{date}")
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    if methods["singleimage"]:
        return process_single_file(paths, save_path, plot)
        
        

    else:
        if paths["folder"]:
            
            files = os.listdir(paths["folder"])
            

            for file in files:
                    if file[-4:]!='.tif': continue
                    path = os.path.join(save_path,file[:-4])
                    if not os.path.exists(path):
                        os.makedirs(path)
                    # self.display_message(f"Analysis of {file} started \n")
                    process_single_file(file, path, plot)

        else:
            
            tk.messagebox.showerror("No Folder!","Error! no folder(s) selected")
                
    # if not paths["file"] == 'dummy':tk.messagebox.showinfo("Completed", "Analysis is completed successfully")
    if paths["file"] == 'dummy': return
