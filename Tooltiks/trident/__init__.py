__version__ = "0.1.1"
import os
import sys
_here = os.path.dirname(__file__)
_root = os.path.abspath(os.path.join(_here, '..'))  # DeepMOI
if _root not in sys.path:
    sys.path.insert(0, _root)
from trident.wsi_objects.OpenSlideWSI import OpenSlideWSI
from trident.wsi_objects.CuCIMWSI import CuCIMWSI
from trident.wsi_objects.ImageWSI import ImageWSI
from trident.wsi_objects.WSIFactory import load_wsi, WSIReaderType
from trident.wsi_objects.WSIPatcher import OpenSlideWSIPatcher, WSIPatcher
from trident.wsi_objects.WSIPatcherDataset import WSIPatcherDataset

from trident.Visualization import visualize_heatmap

from trident.Processor import Processor

from trident.Converter import AnyToTiffConverter

from trident.Maintenance import deprecated

__all__ = [
    "Processor",
    "load_wsi",
    "OpenSlideWSI", 
    "ImageWSI",
    "CuCIMWSI",
    "WSIPatcher",
    "OpenSlideWSIPatcher",
    "WSIPatcherDataset",
    "visualize_heatmap",
    "AnyToTiffConverter",
    "deprecated",
    "WSIReaderType",
]
