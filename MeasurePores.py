# -*- coding: utf-8 -*-
"""
Created on Tue Nov  7 11:18:28 2023

@author: jhahn
"""

from skimage.filters import threshold_otsu
from skimage.morphology import closing, square
from skimage.segmentation import clear_border
from skimage.measure import label, regionprops
from scipy.ndimage import distance_transform_edt
from skimage.color import label2rgb
from skimage import io
import matplotlib.pyplot as plt

# Laden des neuen TIF-Bildes
new_file_path = r'Y:\data exchange\Mitarbeiter\Jonas Hahn\Drop your DATA here\cryogels for segmentation\c16 cryogel 30mg-ml/Test_image.tif'
new_image = io.imread(new_file_path)
first_image = new_image
# Anzeige des geladenen Bildes
plt.imshow(new_image, cmap='gray')
plt.title('Geladenes Bild')
plt.axis('off')  # Achsenbeschriftungen entfernen
plt.show()


# Binarisierung des Bildes mit Otsu-Methode
thresh = threshold_otsu(first_image)
binary = first_image > thresh

# Schließung, um kleine Löcher in den Poren zu schließen
binary_closed = closing(binary, square(2))

# Entfernen von Objekten, die an den Bildrändern kleben
cleared = clear_border(binary_closed)

# Labeling der verschiedenen Porensegmente
label_image = label(binary_closed)

# Farbige Darstellung der segmentierten Poren
image_label_overlay = label2rgb(label_image, image=first_image, bg_label=0)

# Visualisierung der Verarbeitungsschritte
fig, ax = plt.subplots(nrows=1, ncols=4, figsize=(16, 4), sharex=True, sharey=True)
ax[0].imshow(first_image, cmap='gray')
ax[0].set_title('Original')
ax[0].axis('off')

ax[1].imshow(binary, cmap='gray')
ax[1].set_title('Binarisiert')
ax[1].axis('off')

ax[2].imshow(binary_closed, cmap='gray')
ax[2].set_title('Geschlossen')
ax[2].axis('off')

ax[3].imshow(image_label_overlay)
ax[3].set_title('Label Overlay')
ax[3].axis('off')

plt.tight_layout()
plt.show()
# Durchführung der Abstandstransformation auf das neue Bild
new_distance = distance_transform_edt(cleared)

# Initialisierung der Liste für die Porengrößen des neuen Bildes
new_pore_sizes_max_circle = []

# Durchgehen aller Regionen im neuen Bild und Finden des größten eingeschlossenen Kreises
for region in regionprops(label_image):
    # Es wird nur die Region innerhalb der Pore betrachtet
    minr, minc, maxr, maxc = region.bbox
    region_distances = new_distance[minr:maxr, minc:maxc]
    # Finden des maximalen Abstands, der dem Radius des größten Kreises entspricht
    max_radius = region_distances.max()
    new_pore_sizes_max_circle.append(max_radius)

# Visualisierung der Abstandstransformation
plt.figure(figsize=(8, 4))
plt.imshow(new_distance, cmap='plasma')
plt.contour(new_distance, levels=[0.5], colors='r')
plt.title('Abstandstransformation mit Kontur des größten Kreises')
plt.axis('off')
plt.show()

# Ausgabe der berechneten Porengrößen für die größten Kreise
new_pore_sizes_max_circle[:10]  # Ausgabe der ersten 10 Werte zur Demonstration
