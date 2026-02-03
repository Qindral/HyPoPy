# -*- coding: utf-8 -*-
"""
Created on Wed Mar 27 19:34:10 2024

@author: jhahn
"""


import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib as mpl
import matplotlib.font_manager as fm
from PIL import Image
import tkinter as tk
from tifffile import TiffFile
import xml.etree.ElementTree as ET
import xml.etree.ElementTree as ET
from scipy.ndimage import distance_transform_edt
import cv2
import tempfile
import pandas as pd
import threading
import threading

from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage.measure import label
from kneed import KneeLocator
from datetime import datetime


def parse_fei_text_block(text):
    sections = {}
    current = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            sections.setdefault(current, {})
            continue
        if "=" in line and current:
            key, val = line.split("=", 1)
            sections[current][key.strip()] = val.strip()
    return sections

def safe_float(section_dict, key):
    if not section_dict:
        return None
    value = section_dict.get(key)
    if value is None:
        return None
    try:
        return float(str(value).replace(",", "."))
    except Exception:
        return None

def _is_main_thread():
    return threading.current_thread() is threading.main_thread()

def _ensure_non_gui_backend():
    try:
        plt.switch_backend("Agg")
    except Exception:
        pass

def _unit_to_microns_factor(unit_str):
    if not unit_str:
        return None
    u = unit_str.strip().lower()
    if u in ("µm", "um", "micron", "microns", "micrometer", "micrometers"):
        return 1.0
    if u in ("nm", "nanometer", "nanometers"):
        return 1e-3
    if u in ("mm", "millimeter", "millimeters"):
        return 1e3
    return None

def _ome_physical_size_to_pixels_per_micron(ome_xml):
    try:
        root = ET.fromstring(ome_xml)
    except Exception:
        return None, None

    # OME XML usually has a default namespace; strip or match by local-name
    pixels_elem = None
    for elem in root.iter():
        if elem.tag.endswith("Pixels"):
            pixels_elem = elem
            break
    if pixels_elem is None:
        return None, None

    psx = pixels_elem.attrib.get("PhysicalSizeX")
    psy = pixels_elem.attrib.get("PhysicalSizeY")
    ux = pixels_elem.attrib.get("PhysicalSizeXUnit")
    uy = pixels_elem.attrib.get("PhysicalSizeYUnit")

    if psx is None and psy is None:
        return None, None

    try:
        psx_val = float(psx) if psx is not None else None
        psy_val = float(psy) if psy is not None else None
    except Exception:
        return None, None

    # PhysicalSize* is microns per pixel (or other unit), convert to pixels per micron
    fx = _unit_to_microns_factor(ux) if psx_val is not None else None
    fy = _unit_to_microns_factor(uy) if psy_val is not None else None

    dx = (1.0 / (psx_val * fx)) if (psx_val is not None and fx) else None
    dy = (1.0 / (psy_val * fy)) if (psy_val is not None and fy) else None

    return dx, dy

def _fei_pixels_per_micron(tiff_path):
    try:
        with Image.open(tiff_path) as img:
            tags = img.tag_v2

            fei_raw = tags.get(34682, None)
            if fei_raw is None:
                return None, None

            if isinstance(fei_raw, bytes):
                fei_text = fei_raw.decode("utf-8", errors="ignore")
            else:
                fei_text = str(fei_raw)

            sections = parse_fei_text_block(fei_text)
            scan_sec = sections.get("Scan", {})
            ebeam_sec = sections.get("EBeam", {})

            px_width_m = safe_float(scan_sec, "PixelWidth")
            px_height_m = safe_float(scan_sec, "PixelHeight")

            hfw_m = safe_float(scan_sec, "HorFieldsize") or safe_float(ebeam_sec, "HFW")
            vfw_m = safe_float(scan_sec, "VerFieldsize") or safe_float(ebeam_sec, "VFW")

            width, height = img.size
    except Exception:
        width, height = None, None
        px_width_m = None
        px_height_m = None
        hfw_m = None
        vfw_m = None

    if px_width_m is None and hfw_m is not None and width:
        px_width_m = hfw_m / float(width)
    if px_height_m is None and vfw_m is not None and height:
        px_height_m = vfw_m / float(height)

    if px_width_m is None and px_height_m is None:
        return None, None

    dx = (1.0 / (px_width_m * 1e6)) if px_width_m else None
    dy = (1.0 / (px_height_m * 1e6)) if px_height_m else None

    return dx, dy

def parse_fei_text_block(text):
    sections = {}
    current = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            sections.setdefault(current, {})
            continue
        if "=" in line and current:
            key, val = line.split("=", 1)
            sections[current][key.strip()] = val.strip()
    return sections

def safe_float(section_dict, key):
    if not section_dict:
        return None
    value = section_dict.get(key)
    if value is None:
        return None
    try:
        return float(str(value).replace(",", "."))
    except Exception:
        return None

def _is_main_thread():
    return threading.current_thread() is threading.main_thread()

def _ensure_non_gui_backend():
    try:
        plt.switch_backend("Agg")
    except Exception:
        pass

def _unit_to_microns_factor(unit_str):
    if not unit_str:
        return None
    u = unit_str.strip().lower()
    if u in ("µm", "um", "micron", "microns", "micrometer", "micrometers"):
        return 1.0
    if u in ("nm", "nanometer", "nanometers"):
        return 1e-3
    if u in ("mm", "millimeter", "millimeters"):
        return 1e3
    return None

def _ome_physical_size_to_pixels_per_micron(ome_xml):
    try:
        root = ET.fromstring(ome_xml)
    except Exception:
        return None, None

    # OME XML usually has a default namespace; strip or match by local-name
    pixels_elem = None
    for elem in root.iter():
        if elem.tag.endswith("Pixels"):
            pixels_elem = elem
            break
    if pixels_elem is None:
        return None, None

    psx = pixels_elem.attrib.get("PhysicalSizeX")
    psy = pixels_elem.attrib.get("PhysicalSizeY")
    ux = pixels_elem.attrib.get("PhysicalSizeXUnit")
    uy = pixels_elem.attrib.get("PhysicalSizeYUnit")

    if psx is None and psy is None:
        return None, None

    try:
        psx_val = float(psx) if psx is not None else None
        psy_val = float(psy) if psy is not None else None
    except Exception:
        return None, None

    # PhysicalSize* is microns per pixel (or other unit), convert to pixels per micron
    fx = _unit_to_microns_factor(ux) if psx_val is not None else None
    fy = _unit_to_microns_factor(uy) if psy_val is not None else None

    dx = (1.0 / (psx_val * fx)) if (psx_val is not None and fx) else None
    dy = (1.0 / (psy_val * fy)) if (psy_val is not None and fy) else None

    return dx, dy

def _fei_pixels_per_micron(tiff_path):
    try:
        with Image.open(tiff_path) as img:
            tags = img.tag_v2

            fei_raw = tags.get(34682, None)
            if fei_raw is None:
                return None, None

            if isinstance(fei_raw, bytes):
                fei_text = fei_raw.decode("utf-8", errors="ignore")
            else:
                fei_text = str(fei_raw)

            sections = parse_fei_text_block(fei_text)
            scan_sec = sections.get("Scan", {})
            ebeam_sec = sections.get("EBeam", {})

            px_width_m = safe_float(scan_sec, "PixelWidth")
            px_height_m = safe_float(scan_sec, "PixelHeight")

            hfw_m = safe_float(scan_sec, "HorFieldsize") or safe_float(ebeam_sec, "HFW")
            vfw_m = safe_float(scan_sec, "VerFieldsize") or safe_float(ebeam_sec, "VFW")

            width, height = img.size
    except Exception:
        width, height = None, None
        px_width_m = None
        px_height_m = None
        hfw_m = None
        vfw_m = None

    if px_width_m is None and hfw_m is not None and width:
        px_width_m = hfw_m / float(width)
    if px_height_m is None and vfw_m is not None and height:
        px_height_m = vfw_m / float(height)

    if px_width_m is None and px_height_m is None:
        return None, None

    dx = (1.0 / (px_width_m * 1e6)) if px_width_m else None
    dy = (1.0 / (px_height_m * 1e6)) if px_height_m else None

    return dx, dy

def extract_scale_info(tiff_path):
    with TiffFile(tiff_path) as tif:
        # 1) OME-TIFF: PhysicalSizeX/Y in OME-XML (microns per pixel)
        try:
            ome_xml = tif.ome_metadata
            if ome_xml:
                dx, dy = _ome_physical_size_to_pixels_per_micron(ome_xml)
                if dx and dy:
                    return dx, dy
                if dx and not dy:
                    return dx, dx
                if dy and not dx:
                    return dy, dy
        except Exception:
            pass

        # 1b) FEI-SEM tag block (PixelWidth/PixelHeight in meters)
        try:
            dx, dy = _fei_pixels_per_micron(tiff_path)
            if dx and dy:
                return dx, dy
            if dx and not dy:
                return dx, dx
            if dy and not dx:
                return dy, dy
        except Exception:
            pass

        # 2) Standard resolution tags (often pixels per unit)
        # 1) OME-TIFF: PhysicalSizeX/Y in OME-XML (microns per pixel)
        try:
            ome_xml = tif.ome_metadata
            if ome_xml:
                dx, dy = _ome_physical_size_to_pixels_per_micron(ome_xml)
                if dx and dy:
                    return dx, dy
                if dx and not dy:
                    return dx, dx
                if dy and not dx:
                    return dy, dy
        except Exception:
            pass

        # 1b) FEI-SEM tag block (PixelWidth/PixelHeight in meters)
        try:
            dx, dy = _fei_pixels_per_micron(tiff_path)
            if dx and dy:
                return dx, dy
            if dx and not dy:
                return dx, dx
            if dy and not dx:
                return dy, dy
        except Exception:
            pass

        # 2) Standard resolution tags (often pixels per unit)
        try:
            x_resolution = tif.pages[0].tags['XResolution'].value
            y_resolution = tif.pages[0].tags['YResolution'].value
            return x_resolution[0] / x_resolution[1], y_resolution[0] / y_resolution[1]
            return x_resolution[0] / x_resolution[1], y_resolution[0] / y_resolution[1]
        except KeyError:
            print("Standard resolution tags not found.")

        # 3) ImageJ-specific metadata
        # 3) ImageJ-specific metadata
        try:
            ij_metadata = tif.imagej_metadata
            if ij_metadata is not None:
                if 'spacing' in ij_metadata:
                    print(f"Z Spacing (microns per pixel): {ij_metadata['spacing']}")
                if 'unit' in ij_metadata:
                    print(f"Unit of measurement: {ij_metadata['unit']}")
                if 'finterval' in ij_metadata:
                    print(f"Frame interval: {ij_metadata['finterval']}")
                if 'info' in ij_metadata:
                    info = ij_metadata['info']
                    print(f"Info: {info}")
        except Exception:
            pass

    print("Scale metadata not found. Using 1 px = 1 micron")
    return 1, 1

def choose_unit(diameters_um, threshold_um=1.0):
    if diameters_um is None or len(diameters_um) == 0:
        return "µm", 1.0
    mean_um = float(np.mean(diameters_um))
    if mean_um < threshold_um:
        return "nm", 1000.0
    return "µm", 1.0

def convert_um(value_um, um_to_unit):
    return value_um * um_to_unit

def find_reasonable_scale_bar_length(image_width_pixels, dx_pixels_per_um, unit="µm", fraction_of_image=0.1):
    """
    Find a reasonable scale bar length given an image width in pixels and
    pixels per micrometer (dx). The scale bar length is determined to be a
    reasonable fraction of the image width.
    """
    if unit == "nm":
        um_per_unit = 1e-3
        nice_lengths = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
    else:
        um_per_unit = 1.0
        nice_lengths = [0.5, 1, 2, 5, 10, 20, 50, 100, 150, 200, 500, 1000, 2000, 5000, 10000]

    dx_pixels_per_unit = dx_pixels_per_um * um_per_unit
    image_width_unit = image_width_pixels / dx_pixels_per_unit
    desired_length_unit = image_width_unit * fraction_of_image

    closest_length = min(nice_lengths, key=lambda x: abs(x - desired_length_unit))
    scale_bar_length_pixels = closest_length * dx_pixels_per_unit
    label = f"{closest_length} {unit}"

    return closest_length, scale_bar_length_pixels, label
        except Exception:
            pass

    print("Scale metadata not found. Using 1 px = 1 micron")
    return 1, 1

def choose_unit(diameters_um, threshold_um=1.0):
    if diameters_um is None or len(diameters_um) == 0:
        return "µm", 1.0
    mean_um = float(np.mean(diameters_um))
    if mean_um < threshold_um:
        return "nm", 1000.0
    return "µm", 1.0

def convert_um(value_um, um_to_unit):
    return value_um * um_to_unit

def find_reasonable_scale_bar_length(image_width_pixels, dx_pixels_per_um, unit="µm", fraction_of_image=0.1):
    """
    Find a reasonable scale bar length given an image width in pixels and
    pixels per micrometer (dx). The scale bar length is determined to be a
    reasonable fraction of the image width.
    """
    if unit == "nm":
        um_per_unit = 1e-3
        nice_lengths = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
    else:
        um_per_unit = 1.0
        nice_lengths = [0.5, 1, 2, 5, 10, 20, 50, 100, 150, 200, 500, 1000, 2000, 5000, 10000]

    dx_pixels_per_unit = dx_pixels_per_um * um_per_unit
    image_width_unit = image_width_pixels / dx_pixels_per_unit
    desired_length_unit = image_width_unit * fraction_of_image

    closest_length = min(nice_lengths, key=lambda x: abs(x - desired_length_unit))
    scale_bar_length_pixels = closest_length * dx_pixels_per_unit
    label = f"{closest_length} {unit}"

    return closest_length, scale_bar_length_pixels, label
def process_file(file_path):
    # Assuming the file contains numerical values, one per line
    # with open(file_path, 'r') as file:
    with Image.open(file_path) as img:
            array = np.array(img)
            
            # include tests how the data looks like!
            #2D, bool,int,float - hand out error or correct.
    return array

def _cleanup_binary(binary_img):
    kernel = np.ones((3, 3), np.uint8)
    closed_image = cv2.morphologyEx(binary_img, cv2.MORPH_CLOSE, kernel, iterations=1)
    opened_image = cv2.morphologyEx(closed_image, cv2.MORPH_OPEN, kernel, iterations=1)
    return opened_image

def threshold_range_mask(image, low, high, pores_bright=True):
    low_val = min(low, high)
    high_val = max(low, high)
    if pores_bright:
        mask = (image >= low_val) & (image <= high_val)
    else:
        mask = (image >= low_val) & (image <= high_val)
    return mask.astype("uint8")

def threshold_single_mask(image, threshold, pores_bright=True):
    if pores_bright:
        mask = image >= threshold
    else:
        mask = image <= threshold
    return mask.astype("uint8")

def _cleanup_binary(binary_img):
    kernel = np.ones((3, 3), np.uint8)
    closed_image = cv2.morphologyEx(binary_img, cv2.MORPH_CLOSE, kernel, iterations=1)
    opened_image = cv2.morphologyEx(closed_image, cv2.MORPH_OPEN, kernel, iterations=1)
    return opened_image

def threshold_range_mask(image, low, high, pores_bright=True):
    low_val = min(low, high)
    high_val = max(low, high)
    if pores_bright:
        mask = (image >= low_val) & (image <= high_val)
    else:
        mask = (image >= low_val) & (image <= high_val)
    return mask.astype("uint8")

def threshold_single_mask(image, threshold, pores_bright=True):
    if pores_bright:
        mask = image >= threshold
    else:
        mask = image <= threshold
    return mask.astype("uint8")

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
<<<<<<< Updated upstream
                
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
              
=======
    return borders

def _compute_pore_stats(img, opened_image, dx_res, correction_factor=6):
    img = (img > 0).astype('uint8')
    opened_image = (opened_image > 0).astype('uint8')
    dist_array = distance_transform_edt(opened_image)
    diameter_array_um = (dist_array / dx_res).flatten() * 2
    diameter_array_um = diameter_array_um[diameter_array_um > 0]
    diameter_scale = correction_factor / 2.0
    diameter_scaled_um = diameter_array_um * diameter_scale
    expectation_value_um = float(np.mean(diameter_scaled_um)) if diameter_scaled_um.size else 0.0
    std_value_um = float(np.std(diameter_scaled_um)) if diameter_scaled_um.size else 0.0
    min_value_um = float(np.min(diameter_scaled_um)) if diameter_scaled_um.size else 0.0
    max_value_um = float(np.max(diameter_scaled_um)) if diameter_scaled_um.size else 0.0

    hist, bins = np.histogram(diameter_array_um, bins=40, density=True)
    bin_mid = (bins[:-1] + bins[1:]) / 2
    pores_mask = img.astype(bool)
    labels = label(pores_mask)
    porosity = np.round((1 - np.sum(img == 0) / np.sum(img > -1)) * 100, 3)

    coords_num = np.concatenate((np.arange(3, 10, 1), np.arange(2, 10, 1) ** 2 + 6))
    coord_len = []
    for i in coords_num:
        coords = peak_local_max(dist_array, footprint=np.ones((i, i)), labels=img)
        coord_len.append(len(coords))
    knee_locator = KneeLocator(coords_num, coord_len, curve='convex', direction='decreasing')
    cluster_point = knee_locator.elbow
    coords = peak_local_max(dist_array, footprint=np.ones((cluster_point, cluster_point)), labels=img)
    mask = np.zeros(dist_array.shape, dtype=bool)
    mask[tuple(coords.T)] = True
    markers, _ = ndi.label(mask)
    labels_ws = watershed(-dist_array, markers, mask=pores_mask)

    labels_max_ws = []
    for l in range(np.max(labels_ws)):
        if l == 0:
            continue
        labels_max_ws.append(np.max(dist_array[labels_ws == l]) / dx_res * 2)

    sampling_data = []
    if diameter_array_um.size:
        for _ in range(3300):
            sampling_data.append(np.mean(diameter_array_um[np.random.randint(0, len(diameter_array_um), 100)] * diameter_scale))

    return {
        "img": img,
        "opened_image": opened_image,
        "dist_array": dist_array,
        "diameter_array_um": diameter_array_um,
        "diameter_scaled_um": diameter_scaled_um,
        "expectation_value_um": expectation_value_um,
        "std_value_um": std_value_um,
        "min_value_um": min_value_um,
        "max_value_um": max_value_um,
        "hist": hist,
        "bin_mid": bin_mid,
        "labels": labels,
        "labels_ws": labels_ws,
        "labels_max_ws": np.array(labels_max_ws),
        "porosity": porosity,
        "sampling_data": np.array(sampling_data),
    }

def analyze_binary_image(img, opened_image, dx_res, save_path, plot, file_label):
    stats = _compute_pore_stats(img, opened_image, dx_res)
    file_path = os.path.join(save_path, file_label)
    unit, um_to_unit = choose_unit(stats["diameter_scaled_um"])
    show_plots = bool(plot and _is_main_thread())
    if plot and not show_plots:
        _ensure_non_gui_backend()
    if plot:
        scale_bar_length_unit, scale_bar_length_pixels, scale_bar_label = find_reasonable_scale_bar_length(stats["img"].shape[1], dx_res, unit=unit)
        bar_height = max(1, int(stats["img"].shape[0] * 0.012))
        bar_start_x = stats["img"].shape[1] - scale_bar_length_pixels - bar_height
        bar_start_y = stats["img"].shape[0] - 2 * bar_height
        scale_bar = plt.Rectangle((bar_start_x, bar_start_y), scale_bar_length_pixels, bar_height, color='white')

        canvas_ws = np.zeros_like(stats["img"], dtype=float)
        for j in range(np.max(stats["labels_ws"])):
            canvas_ws[stats["labels_ws"] == j] = convert_um(np.max(stats["dist_array"][stats["labels_ws"] == j]) * 2 / dx_res, um_to_unit)
        plt.figure()
        plt.title("Artificial Pore Segmentation")
        plt.imshow(stats["img"], alpha=1.0, cmap='gray', vmin=0, vmax=1)
        canvas_ws_masked = np.ma.masked_where(stats["labels_ws"] == 0, canvas_ws)
        plt.imshow(canvas_ws_masked, alpha=0.9, cmap='jet')
        plt.colorbar(label=f"Pore diameter [{unit}]")
        plt.gca().add_patch(scale_bar)
        plt.text(bar_start_x, bar_start_y, scale_bar_label, color='black', verticalalignment='top')
        plt.axis("off")
        _save_figure(save_path, "Watershed Pore segmented")
        if show_plots:
            plt.show()
        else:
            plt.close()

        plt.figure()
        plt.plot(convert_um(stats["bin_mid"], um_to_unit), stats["hist"], color=PALETTE["dist"]["base"], label='Pore diameter')
        plt.title("Pore Diameter Distribution")
        plt.xlabel(f'Diameter in [{unit}]')
        _save_figure(save_path, "Histogram")
        if show_plots:
            plt.show()
        else:
            plt.close()

        plt.figure()
        plt.hist(
            convert_um(stats["sampling_data"], um_to_unit),
            bins=50,
            histtype="stepfilled",
            edgecolor=PALETTE["dist"]["dark"],
            color=PALETTE["dist"]["base"],
            alpha=0.7,
            label="Pore size distribution"
        )
        plt.title('Poresize Distribution')
        plt.xlabel(f'Pore diameter in [{unit}]')
        plt.ylabel('Density')
        plt.legend()
        _save_figure(save_path, "Sampling distribution")
        if show_plots:
            plt.show()
        else:
            plt.close()

        plt.figure()
        labels_max_ws_unit = convert_um(stats["labels_max_ws"], um_to_unit)
        plt.hist(
            labels_max_ws_unit,
            bins=50,
            histtype="stepfilled",
            edgecolor=PALETTE["max"]["dark"],
            color=PALETTE["max"]["base"],
            alpha=0.7,
            label='Max Diameter Watershed'
        )
        plt.xlabel(f"Max diameter in [{unit}]")
        plt.legend()
        plt.title("Single Pores Max Diameter Analysis")
        _save_figure(save_path, "Histogram of Pores Max Diameter")
        if show_plots:
            plt.show()
        else:
            plt.close()

        text_data = (
            f"{file_label} \n"
            f"Pore diameter {np.round(stats['expectation_value_um'],2)} ± {np.round(stats['std_value_um'],2)} µm\n"
            f"Range {np.round(stats['min_value_um'],2)} .. {np.round(stats['max_value_um'],2)} µm\n"
            f"Porosity: {stats['porosity']} % Amount of Pores {np.max(stats['labels'])} "
            f"Amount of Pores after Watershed (optimized) {np.max(stats['labels_ws'])}"
        )
        cv_data = pd.DataFrame({'Bins': stats["bin_mid"], 'Pore Diameter in µm': stats["hist"]})
        cv_data.to_csv(file_path + '.csv', index=False, sep=';', decimal=',')
        if not file_label == 'dummy':
            with open(os.path.join(save_path, 'Results.txt'), 'w') as file:
                file.write(text_data)

    return {
        'file': file_label,
        'save_base': file_path,
        'pore_diameter_um': float(np.round(stats["expectation_value_um"], 5)),
        'pore_diameter_value': float(np.round(convert_um(stats["expectation_value_um"], um_to_unit), 5)),
        'pore_diameter_unit': unit,
        'pore_diameter_std_um': float(np.round(stats["std_value_um"], 5)),
        'pore_diameter_std_value': float(np.round(convert_um(stats["std_value_um"], um_to_unit), 5)),
        'pore_diameter_min_um': float(np.round(stats["min_value_um"], 5)),
        'pore_diameter_min_value': float(np.round(convert_um(stats["min_value_um"], um_to_unit), 5)),
        'pore_diameter_max_um': float(np.round(stats["max_value_um"], 5)),
        'pore_diameter_max_value': float(np.round(convert_um(stats["max_value_um"], um_to_unit), 5)),
        'porosity_percent': float(stats["porosity"]),
        'num_pores': int(np.max(stats["labels"])),
        'num_pores_ws': int(np.max(stats["labels_ws"])),
        'max_pore_diameter_um': float(np.round(np.max(stats["dist_array"]) / dx_res * 2, 4)) if stats["dist_array"].size else 0.0,
        'max_pore_diameter_value': float(np.round(convert_um(np.max(stats["dist_array"]) / dx_res * 2, um_to_unit), 4)) if stats["dist_array"].size else 0.0,
        'max_pore_diameter_unit': unit,
    }

>>>>>>> Stashed changes
def process_single_file(paths,save_path,plot):
    if paths["file"] == 'dummy':
        opened_image = paths["image"]
        img = opened_image
        dx_res = paths["dx"]
    elif paths["file"]:
        # check image
        if paths["file"][-4:]!='.tif':
            tk.messagebox.showerror("No Tif!","Error! not a '.tif'")

            
        tk.messagebox.showinfo("File selected",f"file  {paths['file']} is chosen")
        img = load_image_into_array(paths["file"])

        if len(np.unique(img.flatten()))!=2:
<<<<<<< Updated upstream
            tk.messagebox.showerror("Tif is not segmented!")
        kernel = np.ones((3,3), np.uint8)
        
        closed_image = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=1)
        opened_image = cv2.morphologyEx(closed_image, cv2.MORPH_OPEN, kernel, iterations=1)

        #dx_res: its value is given in pixels per micron
        print(paths["file"])
        dx_res,dy_res = extract_scale_info(paths["file"]) 
        if dx_res!=dy_res: 
            tk.messagebox.showerror('Scaleinformation','ScaleX and ScaleY are not equal')
=======
            raise ValueError("Image is not binary/segmented (expects exactly two unique values)")
        img = (img > 0).astype("uint8")
        opened_image = _cleanup_binary(img)

        #dx_res: its value is given in pixels per micron
        print(paths["file"])
        dx_res,dy_res = extract_scale_info(paths["file"])
        if dx_res!=dy_res:
        dx_res,dy_res = extract_scale_info(paths["file"])
        if dx_res!=dy_res:
            raise ValueError('Scale information mismatch: X and Y resolution differ')
        mpp_x = 1.0 / dx_res
        mpp_y = 1.0 / dy_res
        print(f"Scale (mpp): X={mpp_x:.6g} µm/px, Y={mpp_y:.6g} µm/px")
>>>>>>> Stashed changes
    else:
         tk.messagebox.showerror("No File!","Error! no file selected")
    file_label = os.path.basename(paths["file"])
    return analyze_binary_image(img, opened_image, dx_res, save_path, plot, file_label)

def threshold_sweep_stats(image, low, high, pores_bright, dx_res, steps=50, diameter_scale=1.0):
    thresholds = np.linspace(min(low, high), max(low, high), steps)
    mean_diam_scaled_um = []
    mean_diam_raw_um = []
    max_diam_um = []
    for t in thresholds:
        mask = threshold_single_mask(image, t, pores_bright)
        opened = _cleanup_binary(mask)
        dist = distance_transform_edt(opened)
        diam_um = (dist / dx_res) * 2
        vals = diam_um[diam_um > 0]
        if vals.size:
            mean_raw = float(np.mean(vals))
            mean_diam_raw_um.append(mean_raw)
            mean_diam_scaled_um.append(mean_raw * diameter_scale)
            max_diam_um.append(float(np.max(vals)))
        else:
            mean_diam_raw_um.append(0.0)
            mean_diam_scaled_um.append(0.0)
            max_diam_um.append(0.0)
    return thresholds, np.array(mean_diam_scaled_um), np.array(max_diam_um), np.array(mean_diam_raw_um)

def process_unthresholded_file(file_path, save_path, plot, threshold_params):
    if not file_path or not os.path.isfile(file_path):
        raise ValueError("No file selected")

    with Image.open(file_path) as img:
        raw = np.array(img)

    dx_res, dy_res = extract_scale_info(file_path)
    if dx_res != dy_res:
        raise ValueError('Scale information mismatch: X and Y resolution differ')
    mpp_x = 1.0 / dx_res
    mpp_y = 1.0 / dy_res
    print(f"Scale (mpp): X={mpp_x:.6g} µm/px, Y={mpp_y:.6g} µm/px")

    low = threshold_params.get("low")
    high = threshold_params.get("high")
    pores_bright = bool(threshold_params.get("pores_bright", True))
    sweep_steps = int(threshold_params.get("steps", 50))

    if low is None or high is None:
        raise ValueError("Threshold low/high required")

    threshold_mid = (low + high) / 2.0
    mask_mid = threshold_single_mask(raw, threshold_mid, pores_bright)
    mask_loose = threshold_single_mask(raw, low, pores_bright)
    mask_strict = threshold_single_mask(raw, high, pores_bright)
    opened_mid = _cleanup_binary(mask_mid)
    opened_loose = _cleanup_binary(mask_loose)
    opened_strict = _cleanup_binary(mask_strict)

    file_label = os.path.basename(file_path)

    stats_loose = _compute_pore_stats(mask_loose, opened_loose, dx_res)
    stats_strict = _compute_pore_stats(mask_strict, opened_strict, dx_res)
    stats_mid = _compute_pore_stats(mask_mid, opened_mid, dx_res)

    mean_loose = stats_loose["expectation_value_um"]
    mean_strict = stats_strict["expectation_value_um"]
    mean_mid = (mean_loose + mean_strict) / 2.0
    # Std from the two threshold estimates (sqrt of variance)
    std_from_threshold = float(np.sqrt(((mean_loose - mean_mid) ** 2 + (mean_strict - mean_mid) ** 2) / 2.0))

    min_value_um = min(stats_loose["min_value_um"], stats_strict["min_value_um"])
    max_value_um = max(stats_loose["max_value_um"], stats_strict["max_value_um"])
    max_pore_um = max(
        (np.max(stats_loose["dist_array"]) / dx_res * 2) if stats_loose["dist_array"].size else 0.0,
        (np.max(stats_strict["dist_array"]) / dx_res * 2) if stats_strict["dist_array"].size else 0.0,
    )

    diameter_scale = 6 / 2.0
    thresholds, mean_diam_um, max_diam_um, mean_raw_um = threshold_sweep_stats(
        raw, low, high, pores_bright, dx_res, steps=sweep_steps, diameter_scale=diameter_scale
    )
    valid = np.concatenate([
        stats_loose["diameter_scaled_um"],
        stats_strict["diameter_scaled_um"],
    ])
    valid = valid[valid > 0]
    unit, um_to_unit = choose_unit(valid)
    # Distributions at the two threshold extremes (loose vs restrictive)
    dist_loose = threshold_single_mask(raw, low, pores_bright)
    dist_strict = threshold_single_mask(raw, high, pores_bright)
    dist_loose = _cleanup_binary(dist_loose)
    dist_strict = _cleanup_binary(dist_strict)
    diam_loose_um = (distance_transform_edt(dist_loose) / dx_res) * 2 * diameter_scale
    diam_strict_um = (distance_transform_edt(dist_strict) / dx_res) * 2 * diameter_scale
    diam_loose_um = diam_loose_um[diam_loose_um > 0]
    diam_strict_um = diam_strict_um[diam_strict_um > 0]

    file_label = os.path.basename(paths["file"])
    return analyze_binary_image(img, opened_image, dx_res, save_path, plot, file_label)

def threshold_sweep_stats(image, low, high, pores_bright, dx_res, steps=50, diameter_scale=1.0):
    thresholds = np.linspace(min(low, high), max(low, high), steps)
    mean_diam_scaled_um = []
    mean_diam_raw_um = []
    max_diam_um = []
    for t in thresholds:
        mask = threshold_single_mask(image, t, pores_bright)
        opened = _cleanup_binary(mask)
        dist = distance_transform_edt(opened)
        diam_um = (dist / dx_res) * 2
        vals = diam_um[diam_um > 0]
        if vals.size:
            mean_raw = float(np.mean(vals))
            mean_diam_raw_um.append(mean_raw)
            mean_diam_scaled_um.append(mean_raw * diameter_scale)
            max_diam_um.append(float(np.max(vals)))
        else:
            mean_diam_raw_um.append(0.0)
            mean_diam_scaled_um.append(0.0)
            max_diam_um.append(0.0)
    return thresholds, np.array(mean_diam_scaled_um), np.array(max_diam_um), np.array(mean_diam_raw_um)

def process_unthresholded_file(file_path, save_path, plot, threshold_params):
    if not file_path or not os.path.isfile(file_path):
        raise ValueError("No file selected")

    with Image.open(file_path) as img:
        raw = np.array(img)

    dx_res, dy_res = extract_scale_info(file_path)
    if dx_res != dy_res:
        raise ValueError('Scale information mismatch: X and Y resolution differ')
    mpp_x = 1.0 / dx_res
    mpp_y = 1.0 / dy_res
    print(f"Scale (mpp): X={mpp_x:.6g} µm/px, Y={mpp_y:.6g} µm/px")

    low = threshold_params.get("low")
    high = threshold_params.get("high")
    pores_bright = bool(threshold_params.get("pores_bright", True))
    sweep_steps = int(threshold_params.get("steps", 50))

    if low is None or high is None:
        raise ValueError("Threshold low/high required")

    threshold_mid = (low + high) / 2.0
    mask_mid = threshold_single_mask(raw, threshold_mid, pores_bright)
    mask_loose = threshold_single_mask(raw, low, pores_bright)
    mask_strict = threshold_single_mask(raw, high, pores_bright)
    opened_mid = _cleanup_binary(mask_mid)
    opened_loose = _cleanup_binary(mask_loose)
    opened_strict = _cleanup_binary(mask_strict)

    file_label = os.path.basename(file_path)

    stats_loose = _compute_pore_stats(mask_loose, opened_loose, dx_res)
    stats_strict = _compute_pore_stats(mask_strict, opened_strict, dx_res)
    stats_mid = _compute_pore_stats(mask_mid, opened_mid, dx_res)

    mean_loose = stats_loose["expectation_value_um"]
    mean_strict = stats_strict["expectation_value_um"]
    mean_mid = (mean_loose + mean_strict) / 2.0
    # Std from the two threshold estimates (sqrt of variance)
    std_from_threshold = float(np.sqrt(((mean_loose - mean_mid) ** 2 + (mean_strict - mean_mid) ** 2) / 2.0))

    min_value_um = min(stats_loose["min_value_um"], stats_strict["min_value_um"])
    max_value_um = max(stats_loose["max_value_um"], stats_strict["max_value_um"])
    max_pore_um = max(
        (np.max(stats_loose["dist_array"]) / dx_res * 2) if stats_loose["dist_array"].size else 0.0,
        (np.max(stats_strict["dist_array"]) / dx_res * 2) if stats_strict["dist_array"].size else 0.0,
    )

    diameter_scale = 6 / 2.0
    thresholds, mean_diam_um, max_diam_um, mean_raw_um = threshold_sweep_stats(
        raw, low, high, pores_bright, dx_res, steps=sweep_steps, diameter_scale=diameter_scale
    )
    valid = np.concatenate([
        stats_loose["diameter_scaled_um"],
        stats_strict["diameter_scaled_um"],
    ])
    valid = valid[valid > 0]
    unit, um_to_unit = choose_unit(valid)
    # Distributions at the two threshold extremes (loose vs restrictive)
    dist_loose = threshold_single_mask(raw, low, pores_bright)
    dist_strict = threshold_single_mask(raw, high, pores_bright)
    dist_loose = _cleanup_binary(dist_loose)
    dist_strict = _cleanup_binary(dist_strict)
    diam_loose_um = (distance_transform_edt(dist_loose) / dx_res) * 2 * diameter_scale
    diam_strict_um = (distance_transform_edt(dist_strict) / dx_res) * 2 * diameter_scale
    diam_loose_um = diam_loose_um[diam_loose_um > 0]
    diam_strict_um = diam_strict_um[diam_strict_um > 0]

    if plot:
        show_plots = bool(_is_main_thread())
        if not show_plots:
            _ensure_non_gui_backend()

        # Artificial Pore Segmentation (loose vs restrictive)
        fig, axes = plt.subplots(1, 2, figsize=(7.15, 5.00))
        for ax, stats, label in zip(
            axes,
            [stats_loose, stats_strict],
            ["Loose threshold", "Restrictive threshold"]
        ):
            scale_bar_length_unit, scale_bar_length_pixels, scale_bar_label = find_reasonable_scale_bar_length(
                stats["img"].shape[1], dx_res, unit=unit
            )
            bar_height = max(1, int(stats["img"].shape[0] * 0.012))
            bar_start_x = stats["img"].shape[1] - scale_bar_length_pixels - bar_height
            bar_start_y = stats["img"].shape[0] - 2 * bar_height
            scale_bar = plt.Rectangle((bar_start_x, bar_start_y), scale_bar_length_pixels, bar_height, color='white')

            canvas_ws = np.zeros_like(stats["img"], dtype=float)
            for j in range(np.max(stats["labels_ws"])):
                canvas_ws[stats["labels_ws"] == j] = convert_um(
                    np.max(stats["dist_array"][stats["labels_ws"] == j]) * 2 / dx_res, um_to_unit
                )
            canvas_ws_masked = np.ma.masked_where(stats["labels_ws"] == 0, canvas_ws)
            ax.imshow(stats["img"], alpha=1.0, cmap='gray', vmin=0, vmax=1)
            im = ax.imshow(canvas_ws_masked, alpha=0.9, cmap='jet')
            ax.add_patch(scale_bar)
            ax.text(bar_start_x, bar_start_y, scale_bar_label, color='black', verticalalignment='top')
            ax.set_title(label)
            ax.axis("off")
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), label=f"Pore diameter [{unit}]")
        fig.suptitle("Artificial Pore Segmentation")
        _save_figure(save_path, "Watershed Pore segmented")
        if show_plots:
            plt.show()
        else:
            plt.close()

        # Pore Diameter Distribution (loose vs restrictive)
        plt.figure()
        hist_loose, bins_loose = np.histogram(stats_loose["diameter_scaled_um"], bins=40, density=True)
        hist_strict, bins_strict = np.histogram(stats_strict["diameter_scaled_um"], bins=40, density=True)
        bin_mid_loose = (bins_loose[:-1] + bins_loose[1:]) / 2
        bin_mid_strict = (bins_strict[:-1] + bins_strict[1:]) / 2
        plt.plot(convert_um(bin_mid_loose, um_to_unit), hist_loose, color=PALETTE["mean"]["base"], label='Loose')
        plt.plot(convert_um(bin_mid_strict, um_to_unit), hist_strict, color=PALETTE["max"]["base"], label='Restrictive')
        plt.title("Pore Diameter Distribution")
        plt.xlabel(f'Diameter in [{unit}]')
        plt.legend()
        _save_figure(save_path, "Histogram")
        if show_plots:
            plt.show()
        else:
            plt.close()

        # Sampling distribution (loose vs restrictive)
        plt.figure()
        plt.hist(
            convert_um(stats_loose["sampling_data"], um_to_unit),
            bins=50,
            histtype="stepfilled",
            edgecolor=PALETTE["mean"]["dark"],
            color=PALETTE["mean"]["base"],
            alpha=0.6,
            label="Loose"
        )
        plt.hist(
            convert_um(stats_strict["sampling_data"], um_to_unit),
            bins=50,
            histtype="stepfilled",
            edgecolor=PALETTE["max"]["dark"],
            color=PALETTE["max"]["base"],
            alpha=0.45,
            label="Restrictive"
        )
        show_plots = bool(_is_main_thread())
        if not show_plots:
            _ensure_non_gui_backend()

        # Artificial Pore Segmentation (loose vs restrictive)
        fig, axes = plt.subplots(1, 2, figsize=(7.15, 5.00))
        for ax, stats, label in zip(
            axes,
            [stats_loose, stats_strict],
            ["Loose threshold", "Restrictive threshold"]
        ):
            scale_bar_length_unit, scale_bar_length_pixels, scale_bar_label = find_reasonable_scale_bar_length(
                stats["img"].shape[1], dx_res, unit=unit
            )
            bar_height = max(1, int(stats["img"].shape[0] * 0.012))
            bar_start_x = stats["img"].shape[1] - scale_bar_length_pixels - bar_height
            bar_start_y = stats["img"].shape[0] - 2 * bar_height
            scale_bar = plt.Rectangle((bar_start_x, bar_start_y), scale_bar_length_pixels, bar_height, color='white')

            canvas_ws = np.zeros_like(stats["img"], dtype=float)
            for j in range(np.max(stats["labels_ws"])):
                canvas_ws[stats["labels_ws"] == j] = convert_um(
                    np.max(stats["dist_array"][stats["labels_ws"] == j]) * 2 / dx_res, um_to_unit
                )
            canvas_ws_masked = np.ma.masked_where(stats["labels_ws"] == 0, canvas_ws)
            ax.imshow(stats["img"], alpha=1.0, cmap='gray', vmin=0, vmax=1)
            im = ax.imshow(canvas_ws_masked, alpha=0.9, cmap='jet')
            ax.add_patch(scale_bar)
            ax.text(bar_start_x, bar_start_y, scale_bar_label, color='black', verticalalignment='top')
            ax.set_title(label)
            ax.axis("off")
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), label=f"Pore diameter [{unit}]")
        fig.suptitle("Artificial Pore Segmentation")
        _save_figure(save_path, "Watershed Pore segmented")
        if show_plots:
            plt.show()
        else:
            plt.close()

        # Pore Diameter Distribution (loose vs restrictive)
        plt.figure()
        hist_loose, bins_loose = np.histogram(stats_loose["diameter_scaled_um"], bins=40, density=True)
        hist_strict, bins_strict = np.histogram(stats_strict["diameter_scaled_um"], bins=40, density=True)
        bin_mid_loose = (bins_loose[:-1] + bins_loose[1:]) / 2
        bin_mid_strict = (bins_strict[:-1] + bins_strict[1:]) / 2
        plt.plot(convert_um(bin_mid_loose, um_to_unit), hist_loose, color=PALETTE["mean"]["base"], label='Loose')
        plt.plot(convert_um(bin_mid_strict, um_to_unit), hist_strict, color=PALETTE["max"]["base"], label='Restrictive')
        plt.title("Pore Diameter Distribution")
        plt.xlabel(f'Diameter in [{unit}]')
        plt.legend()
        _save_figure(save_path, "Histogram")
        if show_plots:
            plt.show()
        else:
            plt.close()

        # Sampling distribution (loose vs restrictive)
        plt.figure()
        plt.hist(
            convert_um(stats_loose["sampling_data"], um_to_unit),
            bins=50,
            histtype="stepfilled",
            edgecolor=PALETTE["mean"]["dark"],
            color=PALETTE["mean"]["base"],
            alpha=0.6,
            label="Loose"
        )
        plt.hist(
            convert_um(stats_strict["sampling_data"], um_to_unit),
            bins=50,
            histtype="stepfilled",
            edgecolor=PALETTE["max"]["dark"],
            color=PALETTE["max"]["base"],
            alpha=0.45,
            label="Restrictive"
        )
        plt.title('Poresize Distribution')
        plt.xlabel(f'Pore diameter in [{unit}]')
        plt.xlabel(f'Pore diameter in [{unit}]')
        plt.ylabel('Density')
        plt.legend()
        _save_figure(save_path, "Sampling distribution")
        if show_plots:
            plt.show()
        else:
            plt.close()

        # Max pore diameter histogram (loose vs restrictive)
        plt.figure()
        plt.hist(
            convert_um(stats_loose["labels_max_ws"], um_to_unit),
            bins=50,
            histtype="stepfilled",
            edgecolor=PALETTE["mean"]["dark"],
            color=PALETTE["mean"]["base"],
            alpha=0.6,
            label='Loose'
        )
        plt.hist(
            convert_um(stats_strict["labels_max_ws"], um_to_unit),
            bins=50,
            histtype="stepfilled",
            edgecolor=PALETTE["max"]["dark"],
            color=PALETTE["max"]["base"],
            alpha=0.45,
            label='Restrictive'
        )
        plt.xlabel(f"Max diameter in [{unit}]")
        _save_figure(save_path, "Sampling distribution")
        if show_plots:
            plt.show()
        else:
            plt.close()

        # Max pore diameter histogram (loose vs restrictive)
        plt.figure()
        plt.hist(
            convert_um(stats_loose["labels_max_ws"], um_to_unit),
            bins=50,
            histtype="stepfilled",
            edgecolor=PALETTE["mean"]["dark"],
            color=PALETTE["mean"]["base"],
            alpha=0.6,
            label='Loose'
        )
        plt.hist(
            convert_um(stats_strict["labels_max_ws"], um_to_unit),
            bins=50,
            histtype="stepfilled",
            edgecolor=PALETTE["max"]["dark"],
            color=PALETTE["max"]["base"],
            alpha=0.45,
            label='Restrictive'
        )
        plt.xlabel(f"Max diameter in [{unit}]")
        plt.legend()
        plt.title("Single Pores Max Diameter Analysis")
        _save_figure(save_path, "Histogram of Pores Max Diameter")
        if show_plots:
            plt.show()
        else:
            plt.close()

        plt.figure()
        plt.plot(thresholds, convert_um(mean_diam_um, um_to_unit), color=PALETTE["mean"]["base"], label='Mean')
        plt.plot(thresholds, convert_um(max_diam_um, um_to_unit), color=PALETTE["max"]["base"], label='Max pore')
        plt.title("Threshold Sweep: Mean / Max Pore Diameter")
        plt.xlabel("Threshold value")
        plt.ylabel(f"Diameter [{unit}]")
        plt.axvspan(low, high, color=PALETTE["mean"]["base"], alpha=0.12)
        plt.axvline(low, color='green', linestyle='--', label='loose')
        plt.axvline(high, color='red', linestyle='--', label='restrictive')
        plt.legend()
        _save_figure(save_path, "Threshold Sweep")
        if show_plots:
            plt.show()
        else:
            plt.close()

<<<<<<< Updated upstream
        
        # Save the DataFrame to a csv file
        cv_data.to_csv(file_path+'.csv', index=False, sep=';', decimal=',')
        
        if not paths["file"] == 'dummy':
            tk.messagebox.showinfo('Result:',f"Pore diameter {expectation_value} µm \n Max_Pore {np.round(np.max(dist_array)/dx_res*2,4)} µm")
            # with tempfile.NamedTemporaryFile(delete=False, mode='w+', suffix='.txt') as tmpfile:
            with open(os.path.join(save_path,'Results.txt'), 'w') as file:    
                file.write(text_data) # text
            # with tempfile.NamedTemporaryFile(delete=False, mode='w+', newline='', suffix='.csv') as tmpfile:
            #     writer = csv.writer(tmpfile) # tabele
            #     writer.writerows(rows)
                
                
            # Provide the user with instructions to save the file permanently
            tk.messagebox.showinfo('Result:',f"Results files are created at {file_path}. Please move this file to a permanent location.")
        else:
            tk.messagebox.showinfo('Result:',f"Pore diameter {expectation_value} µm \n Max_Pore {np.round(max(diameter_array)/3,2)}")
=======
        plt.figure()
        plt.hist(
            convert_um(diam_loose_um, um_to_unit),
            bins=40,
            histtype="stepfilled",
            edgecolor=PALETTE["mean"]["dark"],
            color=PALETTE["mean"]["base"],
            alpha=0.6,
            label='Loose threshold'
        )
        plt.hist(
            convert_um(diam_strict_um, um_to_unit),
            bins=40,
            histtype="stepfilled",
            edgecolor=PALETTE["max"]["dark"],
            color=PALETTE["max"]["base"],
            alpha=0.45,
            label='Restrictive threshold'
        )
        plt.title("Pore Size Distribution (Loose vs Restrictive)")
        plt.xlabel(f"Diameter [{unit}]")
        plt.ylabel("Count")
        plt.legend()
        _save_figure(save_path, "Threshold Diameter Distribution")
        if show_plots:
            plt.show()
        else:
            plt.close()

    result = {
        'file': file_label,
        'save_base': os.path.join(save_path, file_label),
        'pore_diameter_um': float(np.round(mean_mid, 5)),
        'pore_diameter_value': float(np.round(convert_um(mean_mid, um_to_unit), 5)),
        'pore_diameter_unit': unit,
        'pore_diameter_std_um': float(np.round(std_from_threshold, 5)),
        'pore_diameter_std_value': float(np.round(convert_um(std_from_threshold, um_to_unit), 5)),
        'pore_diameter_min_um': float(np.round(min_value_um, 5)),
        'pore_diameter_min_value': float(np.round(convert_um(min_value_um, um_to_unit), 5)),
        'pore_diameter_max_um': float(np.round(max_value_um, 5)),
        'pore_diameter_max_value': float(np.round(convert_um(max_value_um, um_to_unit), 5)),
        'porosity_percent': float((stats_loose["porosity"] + stats_strict["porosity"]) / 2.0),
        'num_pores': int(np.max(stats_mid["labels"])) if stats_mid["labels"].size else 0,
        'num_pores_ws': int(np.max(stats_mid["labels_ws"])) if stats_mid["labels_ws"].size else 0,
        'max_pore_diameter_um': float(np.round(max_pore_um, 4)),
        'max_pore_diameter_value': float(np.round(convert_um(max_pore_um, um_to_unit), 4)),
        'max_pore_diameter_unit': unit,
        'threshold_low': float(low),
        'threshold_high': float(high),
        'threshold_mid': float(threshold_mid),
        'threshold_steps': int(sweep_steps),
    }
    return result

def process_folder_thresholded(folder_path, save_path):
    if not folder_path or not os.path.isdir(folder_path):
        raise ValueError("No folder selected")
    results = []
    for filename in os.listdir(folder_path):
        if not filename.lower().endswith((".tif", ".tiff")):
            continue
        file_path = os.path.join(folder_path, filename)
        paths = {"file": file_path}
        result = process_single_file(paths, save_path, plot=False)
        if result:
            results.append(result)
    return results
>>>>>>> Stashed changes
                        
                
def analyze(parameters,plot = True):

    paths = parameters.get("paths", {})
    methods = parameters.get("methods", {})
    threshold_params = parameters.get("threshold", {})
    paths = parameters.get("paths", {})
    methods = parameters.get("methods", {})
    threshold_params = parameters.get("threshold", {})
    executable_path = os.path.dirname(os.path.abspath(__file__))
    date = datetime.now().strftime("%Y%m%d")
    save_path = os.path.join(executable_path, f"Results{date}")
    if not os.path.exists(save_path):
        os.makedirs(save_path)
<<<<<<< Updated upstream
    if methods["singleimage"]:
        process_single_file(paths, save_path, plot)
        
        
=======
    mode = methods.get("mode")
    if mode is None:
        mode = "single_thresholded" if methods.get("singleimage") else "folder_thresholded"

    if mode == "single_thresholded":
        return process_single_file(paths, save_path, plot)
    if mode == "folder_thresholded":
        return process_folder_thresholded(paths.get("folder"), save_path)
    if mode == "single_unthresholded":
        return process_unthresholded_file(paths.get("file"), save_path, plot, threshold_params)
>>>>>>> Stashed changes

    raise ValueError(f"Unknown mode: {mode}")
def _register_local_fonts():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, "fonts"),
        os.path.join(base_dir, "assets", "fonts"),
    ]
    for folder in candidates:
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            if name.lower().endswith(".ttf"):
                try:
                    fm.fontManager.addfont(os.path.join(folder, name))
                except Exception:
                    pass

<<<<<<< Updated upstream
            for file in files:
                    if paths["file"][-4:]!='.tif': continue
                    path = os.path.join(save_path,file[:-4])
                    if not os.path.exists(path):
                        os.makedirs(path)
                    # self.display_message(f"Analysis of {file} started \n")
                    process_single_file(file, path, plot)
=======
def _select_font_family(preferred):
    names = {f.name for f in fm.fontManager.ttflist}
    lower_map = {n.lower(): n for n in names}
    for name in preferred:
        if name in names:
            return name
    for name in preferred:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    return "DejaVu Sans"
>>>>>>> Stashed changes

def _apply_styleguide():
    _register_local_fonts()
    font_choice = _select_font_family(
        ["Open Sans", "Source Sans 3", "Source Sans Pro", "Source Sans", "DejaVu Sans"]
    )
    mpl.rcParams.update({
        "figure.figsize": (7.15, 5.00),
        "figure.dpi": 150,
        "figure.constrained_layout.use": True,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",

        "font.family": font_choice,
        "font.size": 9,

        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "axes.labelsize": 10,
        "axes.linewidth": 1.0,

        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,

        "lines.linewidth": 1.8,
        "lines.markersize": 4.5,

        "legend.fontsize": 9,
        "legend.frameon": False,
    })

_apply_styleguide()

PALETTE = {
    "mean": {"base": "#004cff", "dark": "#0035b2"},
    "max": {"base": "#ff6800", "dark": "#b24900"},
    "dist": {"base": "#00c4ff", "dark": "#0089b2"},
}

def _save_figure(save_path, title):
    base = os.path.join(save_path, title)
    plt.savefig(base + ".png", dpi=600)
    plt.savefig(base + ".pdf")
    plt.savefig(base + ".svg")
