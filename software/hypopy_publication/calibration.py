"""Read specimen calibration without treating display DPI as SEM calibration."""

import math
import xml.etree.ElementTree as ET
from tifffile import TiffFile


def _valid_pair(x, y):
    return all(v is not None and math.isfinite(v) and v > 0 for v in (x, y))


def read_calibration(path):
    """Return ((X, Y) µm/px, source), or (None, 'missing').

    FEI PixelWidth/Height are metres. OME defaults to µm when units are absent.
    ImageJ resolution is accepted only with an explicit spatial unit. Generic
    TIFF inch/cm resolution frequently describes printing, so is not accepted.
    """
    units = {"µm": 1.0, "μm": 1.0, "um": 1.0, "micron": 1.0,
             "nm": 1e-3, "mm": 1e3, "m": 1e6}
    if str(path).lower().endswith((".tif", ".tiff")):
        with TiffFile(path) as tif:
            metadata = tif.fei_metadata or {}
            for section in ("Scan", "EScan"):
                scan = metadata.get(section, {})
                try:
                    x, y = float(scan["PixelWidth"]) * 1e6, float(scan["PixelHeight"]) * 1e6
                    if _valid_pair(x, y):
                        return (x, y), f"FEI {section} PixelWidth/PixelHeight"
                except (KeyError, ValueError, TypeError):
                    pass
            if tif.ome_metadata:
                for elem in ET.fromstring(tif.ome_metadata).iter():
                    if elem.tag.split("}")[-1] != "Pixels":
                        continue
                    try:
                        x = float(elem.attrib["PhysicalSizeX"]) * units[elem.attrib.get("PhysicalSizeXUnit", "µm")]
                        y = float(elem.attrib["PhysicalSizeY"]) * units[elem.attrib.get("PhysicalSizeYUnit", "µm")]
                        if _valid_pair(x, y):
                            return (x, y), "OME PhysicalSizeX/Y"
                    except (KeyError, ValueError, TypeError):
                        pass
            ij = tif.imagej_metadata or {}
            factor = units.get(str(ij.get("unit", "")).lower())
            if factor:
                try:
                    xr = tif.pages[0].tags["XResolution"].value
                    yr = tif.pages[0].tags["YResolution"].value
                    x, y = factor * xr[1] / xr[0], factor * yr[1] / yr[0]
                    if _valid_pair(x, y):
                        return (x, y), "ImageJ unit and X/YResolution"
                except (KeyError, ZeroDivisionError, TypeError):
                    pass
    return None, "missing"
