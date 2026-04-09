# -*- coding: utf-8 -*-
# استيراد المكتبات المطلوبة
from fastapi import FastAPI, Form, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain.memory import ConversationSummaryBufferMemory
import re
import logging
import os
import numpy as np
from PIL import Image, UnidentifiedImageError
import shutil
from typing import List, Optional
import base64
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pysheds
from pysheds.grid import Grid
import rasterio
from rasterio.transform import from_origin
from datetime import datetime
from fastapi import HTTPException
from hydrological_analysis import run_hydrological_analysis
# إنشاء مجلد Uploads إذا لم يكن موجودًا
UPLOAD_DIR = "Uploads"
if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)

# Add new constant for TIF directory
TIF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tif_results")
os.makedirs(TIF_DIR, exist_ok=True)
logger = logging.getLogger(__name__)

DEM_DIR = "dem_file"
os.makedirs(DEM_DIR, exist_ok=True)

session_memories = {}
session_arrays = {}

def create_composite_bands(band_arrays: list[np.ndarray], band_names: list[str]) -> tuple[np.ndarray, str]:
    try:
        if not band_arrays or len(band_arrays) == 0:
            raise ValueError("No band arrays provided")
        
        # Check if all arrays have the same shape
        shapes = [arr.shape for arr in band_arrays]
        if len(set(shapes)) > 1:
            raise ValueError("All band arrays must have the same shape")
        
        # Create a dictionary to map band names to their arrays
        band_dict = dict(zip(band_names, band_arrays))

        # Normalize each band and store in a new dictionary
        normalized_band_dict = {}
        for name, arr in band_dict.items():
            arr_float = arr.astype(np.float32)
            arr_min, arr_max = np.percentile(arr_float, (2, 98)) # Avoid outliers
            normalized = np.clip((arr_float - arr_min) / (arr_max - arr_min + 1e-10), 0, 1)
            normalized_band_dict[name] = normalized

        # Handle different numbers of bands, prioritizing True Color Composite
        # Check for True Color Composite (Red, Green, Blue)
        if 'red' in normalized_band_dict and 'green' in normalized_band_dict and 'blue' in normalized_band_dict:
            logger.debug("Found Red, Green, and Blue bands. Creating True Color Composite.")
            # Stack in R, G, B order
            composite_bands = [
                normalized_band_dict['red'],
                normalized_band_dict['green'],
                normalized_band_dict['blue']
            ]
            composite = np.stack(composite_bands, axis=-1)
        else:
            # Fallback to original logic if R,G,B are not all present
            normalized_bands_list = list(normalized_band_dict.values())
            if len(normalized_bands_list) == 1:
                # Single band: return grayscale
                composite = normalized_bands_list[0]
            elif len(normalized_bands_list) == 2:
                # Two bands: duplicate second band for RGB
                composite = np.stack([normalized_bands_list[0], normalized_bands_list[1], normalized_bands_list[1]], axis=-1)
            elif len(normalized_bands_list) >= 3:
                # Three or more bands: use first three for RGB
                composite = np.stack(normalized_bands_list[:3], axis=-1)
        
        # Apply gamma correction
        gamma = 0.8
        composite = np.power(composite, gamma)
        composite = np.clip(composite, 0, 1)
        composite = np.nan_to_num(composite, nan=0.0, posinf=0.0, neginf=0.0)
        
        logger.debug(f"Created composite image with shape: {composite.shape}")
        return composite, "done"
    except Exception as e:
        logger.error(f"Error creating composite bands: {str(e)}")
        return None, f"error: {str(e)}"
def calculate_ndvi(red_array: np.ndarray, nir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if red_array.shape != nir_array.shape:
            raise ValueError("Red and NIR arrays must have the same shape")
        red_float = red_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        numerator = nir_float - red_float
        denominator = nir_float + red_float
        denominator = np.where(denominator == 0, 1e-10, denominator)
        ndvi = numerator / denominator
        ndvi = np.clip(ndvi, -1, 1)
        ndvi_normalized = (ndvi + 1) / 2.0
        p_low, p_high = np.percentile(ndvi_normalized, (5, 95))
        ndvi_stretched = (ndvi_normalized - p_low) / (p_high - p_low + 1e-10)
        ndvi_stretched = np.clip(ndvi_stretched, 0, 1)
        gamma = 0.8
        ndvi_adjusted = np.power(ndvi_stretched, gamma)
        ndvi_adjusted = np.nan_to_num(ndvi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated NDVI with shape: {ndvi_adjusted.shape}")
        return ndvi_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating NDVI: {str(e)}")
        return None, f"error: {str(e)}"
    
    
def calculate_arvi(red_array: np.ndarray, nir_array: np.ndarray, blue_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if not (red_array.shape == nir_array.shape == blue_array.shape):
            raise ValueError("Red, NIR, and Blue arrays must have the same shape")
        red_float = red_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        blue_float = blue_array.astype(np.float32)
        # ARVI = (NIR - (2 * Red - Blue)) / (NIR + (2 * Red - Blue))
        rb = 2 * red_float - blue_float
        numerator = nir_float - rb
        denominator = nir_float + rb
        denominator = np.where(denominator == 0, 1e-10, denominator)
        arvi = numerator / denominator
        arvi = np.clip(arvi, -1, 1)
        arvi_normalized = (arvi + 1) / 2.0
        p_low, p_high = np.percentile(arvi_normalized, (5, 95))
        arvi_stretched = (arvi_normalized - p_low) / (p_high - p_low + 1e-10)
        arvi_stretched = np.clip(arvi_stretched, 0, 1)
        gamma = 0.8
        arvi_adjusted = np.power(arvi_stretched, gamma)
        arvi_adjusted = np.nan_to_num(arvi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated ARVI with shape: {arvi_adjusted.shape}")
        return arvi_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating ARVI: {str(e)}")
        return None, f"error: {str(e)}"

def calculate_gndvi(green_array: np.ndarray, nir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if green_array.shape != nir_array.shape:
            raise ValueError("Green and NIR arrays must have the same shape")
        green_float = green_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        # GNDVI = (NIR - Green) / (NIR + Green)
        numerator = nir_float - green_float
        denominator = nir_float + green_float
        denominator = np.where(denominator == 0, 1e-10, denominator)
        gndvi = numerator / denominator
        gndvi = np.clip(gndvi, -1, 1)
        gndvi_normalized = (gndvi + 1) / 2.0
        p_low, p_high = np.percentile(gndvi_normalized, (5, 95))
        gndvi_stretched = (gndvi_normalized - p_low) / (p_high - p_low + 1e-10)
        gndvi_stretched = np.clip(gndvi_stretched, 0, 1)
        gamma = 0.8
        gndvi_adjusted = np.power(gndvi_stretched, gamma)
        gndvi_adjusted = np.nan_to_num(gndvi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated GNDVI with shape: {gndvi_adjusted.shape}")
        return gndvi_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating GNDVI: {str(e)}")
        return None, f"error: {str(e)}"

def calculate_msavi(red_array: np.ndarray, nir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if red_array.shape != nir_array.shape:
            raise ValueError("Red and NIR arrays must have the same shape")
        red_float = red_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        # MSAVI = (2 * NIR + 1 - sqrt((2 * NIR + 1)^2 - 8 * (NIR - Red))) / 2
        term1 = 2 * nir_float + 1
        term2 = np.sqrt((term1 ** 2) - 8 * (nir_float - red_float))
        msavi = (term1 - term2) / 2
        msavi = np.clip(msavi, -1, 1)
        msavi_normalized = (msavi + 1) / 2.0
        p_low, p_high = np.percentile(msavi_normalized, (5, 95))
        msavi_stretched = (msavi_normalized - p_low) / (p_high - p_low + 1e-10)
        msavi_stretched = np.clip(msavi_stretched, 0, 1)
        gamma = 0.8
        msavi_adjusted = np.power(msavi_stretched, gamma)
        msavi_adjusted = np.nan_to_num(msavi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated MSAVI with shape: {msavi_adjusted.shape}")
        return msavi_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating MSAVI: {str(e)}")
        return None, f"error: {str(e)}"

def calculate_osavi(red_array: np.ndarray, nir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if red_array.shape != nir_array.shape:
            raise ValueError("Red and NIR arrays must have the same shape")
        red_float = red_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        # OSAVI = (NIR - Red) / (NIR + Red + 0.16)
        numerator = nir_float - red_float
        denominator = nir_float + red_float + 0.16
        denominator = np.where(denominator == 0, 1e-10, denominator)
        osavi = numerator / denominator
        osavi = np.clip(osavi, -1, 1)
        osavi_normalized = (osavi + 1) / 2.0
        p_low, p_high = np.percentile(osavi_normalized, (5, 95))
        osavi_stretched = (osavi_normalized - p_low) / (p_high - p_low + 1e-10)
        osavi_stretched = np.clip(osavi_stretched, 0, 1)
        gamma = 0.8
        osavi_adjusted = np.power(osavi_stretched, gamma)
        osavi_adjusted = np.nan_to_num(osavi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated OSAVI with shape: {osavi_adjusted.shape}")
        return osavi_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating OSAVI: {str(e)}")
        return None, f"error: {str(e)}"

def calculate_ndre(red_edge_array: np.ndarray, nir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if red_edge_array.shape != nir_array.shape:
            raise ValueError("Red Edge and NIR arrays must have the same shape")
        red_edge_float = red_edge_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        # NDRE = (NIR - Red Edge) / (NIR + Red Edge)
        numerator = nir_float - red_edge_float
        denominator = nir_float + red_edge_float
        denominator = np.where(denominator == 0, 1e-10, denominator)
        ndre = numerator / denominator
        ndre = np.clip(ndre, -1, 1)
        ndre_normalized = (ndre + 1) / 2.0
        p_low, p_high = np.percentile(ndre_normalized, (5, 95))
        ndre_stretched = (ndre_normalized - p_low) / (p_high - p_low + 1e-10)
        ndre_stretched = np.clip(ndre_stretched, 0, 1)
        gamma = 0.8
        ndre_adjusted = np.power(ndre_stretched, gamma)
        ndre_adjusted = np.nan_to_num(ndre_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated NDRE with shape: {ndre_adjusted.shape}")
        return ndre_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating NDRE: {str(e)}")
        return None, f"error: {str(e)}"

def calculate_reci(red_array: np.ndarray, red_edge_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if red_array.shape != red_edge_array.shape:
            raise ValueError("Red and Red Edge arrays must have the same shape")
        red_float = red_array.astype(np.float32)
        red_edge_float = red_edge_array.astype(np.float32)
        # ReCI = (Red Edge / Red) - 1
        denominator = np.where(red_float == 0, 1e-10, red_float)
        reci = (red_edge_float / denominator) - 1
        reci = np.clip(reci, -1, 10)  # Adjusted range due to potential high values
        reci_normalized = (reci + 1) / 11.0
        p_low, p_high = np.percentile(reci_normalized, (5, 95))
        reci_stretched = (reci_normalized - p_low) / (p_high - p_low + 1e-10)
        reci_stretched = np.clip(reci_stretched, 0, 1)
        gamma = 0.8
        reci_adjusted = np.power(reci_stretched, gamma)
        reci_adjusted = np.nan_to_num(reci_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated ReCI with shape: {reci_adjusted.shape}")
        return reci_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating ReCI: {str(e)}")
        return None, f"error: {str(e)}"

def calculate_sipi(nir_array: np.ndarray, red_array: np.ndarray, blue_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if not (nir_array.shape == red_array.shape == blue_array.shape):
            raise ValueError("NIR, Red, and Blue arrays must have the same shape")
        nir_float = nir_array.astype(np.float32)
        red_float = red_array.astype(np.float32)
        blue_float = blue_array.astype(np.float32)
        # SIPI = (NIR - Blue) / (NIR - Red)
        numerator = nir_float - blue_float
        denominator = nir_float - red_float
        denominator = np.where(denominator == 0, 1e-10, denominator)
        sipi = numerator / denominator
        sipi = np.clip(sipi, -10, 10)  # Wider range due to sensitivity
        sipi_normalized = (sipi + 10) / 20.0
        p_low, p_high = np.percentile(sipi_normalized, (5, 95))
        sipi_stretched = (sipi_normalized - p_low) / (p_high - p_low + 1e-10)
        sipi_stretched = np.clip(sipi_stretched, 0, 1)
        gamma = 0.8
        sipi_adjusted = np.power(sipi_stretched, gamma)
        sipi_adjusted = np.nan_to_num(sipi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated SIPI with shape: {sipi_adjusted.shape}")
        return sipi_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating SIPI: {str(e)}")
        return None, f"error: {str(e)}"

def calculate_cvi(green_array: np.ndarray, red_array: np.ndarray, nir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if not (green_array.shape == red_array.shape == nir_array.shape):
            raise ValueError("Green, Red, and NIR arrays must have the same shape")
        green_float = green_array.astype(np.float32)
        red_float = red_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        # CVI = NIR * (Red / Green^2)
        denominator = np.where(green_float == 0, 1e-10, green_float ** 2)
        cvi = nir_float * (red_float / denominator)
        cvi = np.clip(cvi, 0, 10)  # Positive and capped
        cvi_normalized = cvi / 10.0
        p_low, p_high = np.percentile(cvi_normalized, (5, 95))
        cvi_stretched = (cvi_normalized - p_low) / (p_high - p_low + 1e-10)
        cvi_stretched = np.clip(cvi_stretched, 0, 1)
        gamma = 0.8
        cvi_adjusted = np.power(cvi_stretched, gamma)
        cvi_adjusted = np.nan_to_num(cvi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated CVI with shape: {cvi_adjusted.shape}")
        return cvi_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating CVI: {str(e)}")
        return None, f"error: {str(e)}"

def calculate_vari(green_array: np.ndarray, red_array: np.ndarray, blue_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if not (green_array.shape == red_array.shape == blue_array.shape):
            raise ValueError("Green, Red, and Blue arrays must have the same shape")
        green_float = green_array.astype(np.float32)
        red_float = red_array.astype(np.float32)
        blue_float = blue_array.astype(np.float32)
        # VARI = (Green - Red) / (Green + Red - Blue)
        numerator = green_float - red_float
        denominator = green_float + red_float - blue_float
        denominator = np.where(denominator == 0, 1e-10, denominator)
        vari = numerator / denominator
        vari = np.clip(vari, -1, 1)
        vari_normalized = (vari + 1) / 2.0
        p_low, p_high = np.percentile(vari_normalized, (5, 95))
        vari_stretched = (vari_normalized - p_low) / (p_high - p_low + 1e-10)
        vari_stretched = np.clip(vari_stretched, 0, 1)
        gamma = 0.8
        vari_adjusted = np.power(vari_stretched, gamma)
        vari_adjusted = np.nan_to_num(vari_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated VARI with shape: {vari_adjusted.shape}")
        return vari_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating VARI: {str(e)}")
        return None, f"error: {str(e)}"

def calculate_gli(green_array: np.ndarray, red_array: np.ndarray, blue_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if not (green_array.shape == red_array.shape == blue_array.shape):
            raise ValueError("Green, Red, and Blue arrays must have the same shape")
        green_float = green_array.astype(np.float32)
        red_float = red_array.astype(np.float32)
        blue_float = blue_array.astype(np.float32)
        # GLI = (2 * Green - Red - Blue) / (2 * Green + Red + Blue)
        numerator = 2 * green_float - red_float - blue_float
        denominator = 2 * green_float + red_float + blue_float
        denominator = np.where(denominator == 0, 1e-10, denominator)
        gli = numerator / denominator
        gli = np.clip(gli, -1, 1)
        gli_normalized = (gli + 1) / 2.0
        p_low, p_high = np.percentile(gli_normalized, (5, 95))
        gli_stretched = (gli_normalized - p_low) / (p_high - p_low + 1e-10)
        gli_stretched = np.clip(gli_stretched, 0, 1)
        gamma = 0.8
        gli_adjusted = np.power(gli_stretched, gamma)
        gli_adjusted = np.nan_to_num(gli_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated GLI with shape: {gli_adjusted.shape}")
        return gli_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating GLI: {str(e)}")
        return None, f"error: {str(e)}"

def calculate_avi(red_array: np.ndarray, nir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if red_array.shape != nir_array.shape:
            raise ValueError("Red and NIR arrays must have the same shape")
        red_float = red_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        # AVI = (NIR * (1 - Red) * (NIR - Red))^(1/3)
        avi = nir_float * (1 - red_float) * (nir_float - red_float)
        avi = np.power(np.clip(avi, 0, None), 1/3)
        avi = np.clip(avi, 0, 10)  # Positive and capped
        avi_normalized = avi / 10.0
        p_low, p_high = np.percentile(avi_normalized, (5, 95))
        avi_stretched = (avi_normalized - p_low) / (p_high - p_low + 1e-10)
        avi_stretched = np.clip(avi_stretched, 0, 1)
        gamma = 0.8
        avi_adjusted = np.power(avi_stretched, gamma)
        avi_adjusted = np.nan_to_num(avi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated AVI with shape: {avi_adjusted.shape}")
        return avi_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating AVI: {str(e)}")
        return None, f"error: {str(e)}"

def calculate_lai(red_array: np.ndarray, nir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if red_array.shape != nir_array.shape:
            raise ValueError("Red and NIR arrays must have the same shape")
        red_float = red_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        # Simplified LAI approximation: LAI = 0.5 * ln((NIR - Red) / (NIR + Red))
        numerator = nir_float - red_float
        denominator = nir_float + red_float
        denominator = np.where(denominator == 0, 1e-10, denominator)
        ndvi = numerator / denominator
        lai = 0.5 * np.log(np.clip(ndvi, 0.01, 0.99))  # Avoid log(0)
        lai = np.clip(lai, 0, 10)  # Positive and capped
        lai_normalized = lai / 10.0
        p_low, p_high = np.percentile(lai_normalized, (5, 95))
        lai_stretched = (lai_normalized - p_low) / (p_high - p_low + 1e-10)
        lai_stretched = np.clip(lai_stretched, 0, 1)
        gamma = 0.8
        lai_adjusted = np.power(lai_stretched, gamma)
        lai_adjusted = np.nan_to_num(lai_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated LAI with shape: {lai_adjusted.shape}")
        return lai_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating LAI: {str(e)}")
        return None, f"error: {str(e)}"
# دالة لحساب EVI
def calculate_evi(blue_array: np.ndarray, red_array: np.ndarray, nir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if not (blue_array.shape == red_array.shape == nir_array.shape):
            raise ValueError("Blue, Red, and NIR arrays must have the same shape")
        blue_float = blue_array.astype(np.float32)
        red_float = red_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        numerator = 2.5 * (nir_float - red_float)
        denominator = nir_float + 6 * red_float - 7.5 * blue_float + 1
        denominator = np.where(denominator == 0, 1e-10, denominator)
        evi = numerator / denominator
        evi = np.clip(evi, -1, 1)
        evi_normalized = (evi + 1) / 2.0
        p_low, p_high = np.percentile(evi_normalized, (5, 95))
        evi_stretched = (evi_normalized - p_low) / (p_high - p_low + 1e-10)
        evi_stretched = np.clip(evi_stretched, 0, 1)
        gamma = 0.8
        evi_adjusted = np.power(evi_stretched, gamma)
        evi_adjusted = np.nan_to_num(evi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated EVI with shape: {evi_adjusted.shape}")
        return evi_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating EVI: {str(e)}")
        return None, f"error: {str(e)}"

# دالة لحساب SAVI
def calculate_savi(red_array: np.ndarray, nir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if red_array.shape != nir_array.shape:
            raise ValueError("Red and NIR arrays must have the same shape")
        red_float = red_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        L = 0.5  # معامل تصحيح التربة
        numerator = nir_float - red_float
        denominator = nir_float + red_float + L
        denominator = np.where(denominator == 0, 1e-10, denominator)
        savi = (numerator / denominator) * (1 + L)
        savi = np.clip(savi, -1, 1)
        savi_normalized = (savi + 1) / 2.0
        p_low, p_high = np.percentile(savi_normalized, (5, 95))
        savi_stretched = (savi_normalized - p_low) / (p_high - p_low + 1e-10)
        savi_stretched = np.clip(savi_stretched, 0, 1)
        gamma = 0.8
        savi_adjusted = np.power(savi_stretched, gamma)
        savi_adjusted = np.nan_to_num(savi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated SAVI with shape: {savi_adjusted.shape}")
        return savi_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating SAVI: {str(e)}")
        return None, f"error: {str(e)}"

# دالة لحساب GCI
def calculate_gci(green_array: np.ndarray, nir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if green_array.shape != nir_array.shape:
            raise ValueError("Green and NIR arrays must have the same shape")
        green_float = green_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        denominator = green_float
        denominator = np.where(denominator == 0, 1e-10, denominator)
        gci = (nir_float / denominator) - 1
        gci = np.clip(gci, -1, 10)  # قص القيم العالية
        gci_normalized = (gci + 1) / (10 + 1)  # تطبيع بين 0 و1
        p_low, p_high = np.percentile(gci_normalized, (5, 95))
        gci_stretched = (gci_normalized - p_low) / (p_high - p_low + 1e-10)
        gci_stretched = np.clip(gci_stretched, 0, 1)
        gamma = 0.8
        gci_adjusted = np.power(gci_stretched, gamma)
        gci_adjusted = np.nan_to_num(gci_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated GCI with shape: {gci_adjusted.shape}")
        return gci_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating GCI: {str(e)}")
        return None, f"error: {str(e)}"
#____________________________________________________________________________________________________________________________

# دالة لحساب NDWI
def calculate_ndwi(green_array: np.ndarray, nir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if green_array.shape != nir_array.shape:
            raise ValueError("Green and NIR arrays must have the same shape")
        green_float = green_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        numerator = green_float - nir_float
        denominator = green_float + nir_float
        denominator = np.where(denominator == 0, 1e-10, denominator)
        ndwi = numerator / denominator
        ndwi = np.clip(ndwi, -1, 1)
        ndwi_normalized = (ndwi + 1) / 2.0
        p_low, p_high = np.percentile(ndwi_normalized, (5, 95))
        ndwi_stretched = (ndwi_normalized - p_low) / (p_high - p_low + 1e-10)
        ndwi_stretched = np.clip(ndwi_stretched, 0, 1)
        gamma = 0.8
        ndwi_adjusted = np.power(ndwi_stretched, gamma)
        ndwi_adjusted = np.nan_to_num(ndwi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated NDWI with shape: {ndwi_adjusted.shape}")
        return ndwi_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating NDWI: {str(e)}")
        return None, f"error: {str(e)}"
    


def calculate_mndwi(green_array: np.ndarray, swir1_array: np.ndarray) -> tuple[np.ndarray, str]:
    """
    Calculate Modified Normalized Difference Water Index (MNDWI).
    Args:
        green_array: Green band array (numpy array).
        swir1_array: Short-wave Infrared (SWIR1) band array (numpy array).
    Returns:
        Tuple containing the adjusted MNDWI array and status message.
    """
    try:
        if green_array.shape != swir1_array.shape:
            raise ValueError("Green and SWIR1 arrays must have the same shape")
        
        # تحويل إلى float32 للحسابات
        green_float = green_array.astype(np.float32)
        swir1_float = swir1_array.astype(np.float32)
        
        # حساب MNDWI
        numerator = green_float - swir1_float
        denominator = green_float + swir1_float
        denominator = np.where(denominator == 0, 1e-10, denominator)  # تجنب القسمة على صفر
        mndwi = numerator / denominator
        mndwi = np.clip(mndwi, -1, 1)  # تقليم القيم بين -1 و1
        
        # تطبيع القيم إلى [0, 1]
        mndwi_normalized = (mndwi + 1) / 2.0
        
        # تمديد النطاق باستخدام النسب المئوية
        p_low, p_high = np.percentile(mndwi_normalized, (5, 95))
        mndwi_stretched = (mndwi_normalized - p_low) / (p_high - p_low + 1e-10)
        mndwi_stretched = np.clip(mndwi_stretched, 0, 1)
        
        # تعديل جاما
        gamma = 0.8
        mndwi_adjusted = np.power(mndwi_stretched, gamma)
        
        # معالجة القيم غير المحددة
        mndwi_adjusted = np.nan_to_num(mndwi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        
        logger.debug(f"Calculated MNDWI with shape: {mndwi_adjusted.shape}")
        return mndwi_adjusted, "done"
    
    except Exception as e:
        logger.error(f"Error calculating MNDWI: {str(e)}")
        return None, f"error: {str(e)}"
    
def calculate_awei_nsh(green_array: np.ndarray, nir_array: np.ndarray, swir1_array: np.ndarray, swir2_array: np.ndarray) -> tuple[np.ndarray, str]:
    """
    Calculate Automated Water Extraction Index (AWEI) for non-shadow areas.
    Args:
        green_array: Green band array.
        nir_array: Near-Infrared (NIR) band array.
        swir1_array: Shortwave Infrared 1 (SWIR1) band array.
        swir2_array: Shortwave Infrared 2 (SWIR2) band array.
    Returns:
        Tuple containing the adjusted AWEI_nsh array and status message.
    """
    try:
        if not all(arr.shape == green_array.shape for arr in [nir_array, swir1_array, swir2_array]):
            raise ValueError("All input arrays must have the same shape")
        
        # تحويل إلى float32
        green_float = green_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        swir1_float = swir1_array.astype(np.float32)
        swir2_float = swir2_array.astype(np.float32)
        
        # حساب AWEI_nsh
        awei_nsh = 4 * (green_float - swir1_float) - (0.25 * nir_float + 2.75 * swir2_float)
        
        # تطبيع القيم إلى [0, 1] باستخدام النسب المئوية
        p_low, p_high = np.percentile(awei_nsh, (5, 95))
        awei_normalized = (awei_nsh - p_low) / (p_high - p_low + 1e-10)
        awei_normalized = np.clip(awei_normalized, 0, 1)
        
        # تعديل جاما
        gamma = 0.8
        awei_adjusted = np.power(awei_normalized, gamma)
        
        # معالجة القيم غير المحددة
        awei_adjusted = np.nan_to_num(awei_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        
        logger.debug(f"Calculated AWEI_nsh with shape: {awei_adjusted.shape}")
        return awei_adjusted, "done"
    
    except Exception as e:
        logger.error(f"Error calculating AWEI_nsh: {str(e)}")
        return None, f"error: {str(e)}"
    
    
def calculate_awei_sh(blue_array: np.ndarray, green_array: np.ndarray, nir_array: np.ndarray, swir1_array: np.ndarray, swir2_array: np.ndarray) -> tuple[np.ndarray, str]:
    """
    Calculate Automated Water Extraction Index (AWEI) for shadow areas.
    Args:
        blue_array: Blue band array.
        green_array: Green band array.
        nir_array: Near-Infrared (NIR) band array.
        swir1_array: Shortwave Infrared 1 (SWIR1) band array.
        swir2_array: Shortwave Infrared 2 (SWIR2) band array.
    Returns:
        Tuple containing the adjusted AWEI_sh array and status message.
    """
    try:
        if not all(arr.shape == green_array.shape for arr in [blue_array, nir_array, swir1_array, swir2_array]):
            raise ValueError("All input arrays must have the same shape")
        
        # تحويل إلى float32
        blue_float = blue_array.astype(np.float32)
        green_float = green_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        swir1_float = swir1_array.astype(np.float32)
        swir2_float = swir2_array.astype(np.float32)
        
        # حساب AWEI_sh
        awei_sh = blue_float + 2.5 * green_float - 1.5 * (nir_float + swir1_float) - 0.25 * swir2_float
        
        # تطبيع القيم إلى [0, 1]
        p_low, p_high = np.percentile(awei_sh, (5, 95))
        awei_normalized = (awei_sh - p_low) / (p_high - p_low + 1e-10)
        awei_normalized = np.clip(awei_normalized, 0, 1)
        
        # تعديل جاما
        gamma = 0.8
        awei_adjusted = np.power(awei_normalized, gamma)
        
        # معالجة القيم غير المحددة
        awei_adjusted = np.nan_to_num(awei_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        
        logger.debug(f"Calculated AWEI_sh with shape: {awei_adjusted.shape}")
        return awei_adjusted, "done"
    
    except Exception as e:
        logger.error(f"Error calculating AWEI_sh: {str(e)}")
        return None, f"error: {str(e)}"    
      
def calculate_wri(green_array: np.ndarray, red_array: np.ndarray, nir_array: np.ndarray, swir1_array: np.ndarray) -> tuple[np.ndarray, str]:
    """
    Calculate Water Ratio Index (WRI).
    Args:
        green_array: Green band array.
        red_array: Red band array.
        nir_array: Near-Infrared (NIR) band array.
        swir_array: Shortwave Infrared (SWIR) band array.
    Returns:
        Tuple containing the adjusted WRI array and status message.
    """
    try:
        if not all(arr.shape == green_array.shape for arr in [red_array, nir_array, swir1_array]):
            raise ValueError("All input arrays must have the same shape")
        
        # تحويل إلى float32
        green_float = green_array.astype(np.float32)
        red_float = red_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        swir1_float = swir1_array.astype(np.float32)
        
        # حساب WRI
        numerator = green_float + red_float
        denominator = nir_float + swir1_float
        denominator = np.where(denominator == 0, 1e-10, denominator)  # تجنب القسمة على صفر
        wri = numerator / denominator
        
        # تطبيع القيم إلى [0, 1]
        p_low, p_high = np.percentile(wri, (5, 95))
        wri_normalized = (wri - p_low) / (p_high - p_low + 1e-10)
        wri_normalized = np.clip(wri_normalized, 0, 1)
        
        # تعديل جاما
        gamma = 0.8
        wri_adjusted = np.power(wri_normalized, gamma)
        
        # معالجة القيم غير المحددة
        wri_adjusted = np.nan_to_num(wri_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        
        logger.debug(f"Calculated WRI with shape: {wri_adjusted.shape}")
        return wri_adjusted, "done"
    
    except Exception as e:
        logger.error(f"Error calculating WRI: {str(e)}")
        return None, f"error: {str(e)}"    
#_______________________________________________________________________________________________________
def calculate_ndbi(swir_array: np.ndarray, nir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if swir_array.shape != nir_array.shape:
            raise ValueError("SWIR and NIR arrays must have the same shape")
        swir_float = swir_array.astype(np.float32)
        nir_float = nir_array.astype(np.float32)
        numerator = swir_float - nir_float
        denominator = swir_float + nir_float
        denominator = np.where(denominator == 0, 1e-10, denominator)
        ndbi = numerator / denominator
        ndbi = np.clip(ndbi, -1, 1)
        ndbi_normalized = (ndbi + 1) / 2.0
        p_low, p_high = np.percentile(ndbi_normalized, (5, 95))
        ndbi_stretched = (ndbi_normalized - p_low) / (p_high - p_low + 1e-10)
        ndbi_stretched = np.clip(ndbi_stretched, 0, 1)
        gamma = 0.8
        ndbi_adjusted = np.power(ndbi_stretched, gamma)
        ndbi_adjusted = np.nan_to_num(ndbi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated NDBI with shape: {ndbi_adjusted.shape}")
        return ndbi_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating NDBI: {str(e)}")
        return None, f"error: {str(e)}"
def calculate_ndmi(nir_array: np.ndarray, swir_array: np.ndarray) -> tuple[np.ndarray, str]:
    try:
        if nir_array.shape != swir_array.shape:
            raise ValueError("NIR and SWIR arrays must have the same shape")
        nir_float = nir_array.astype(np.float32)
        swir_float = swir_array.astype(np.float32)
        numerator = nir_float - swir_float
        denominator = nir_float + swir_float
        denominator = np.where(denominator == 0, 1e-10, denominator)
        ndmi = numerator / denominator
        ndmi = np.clip(ndmi, -1, 1)
        ndmi_normalized = (ndmi + 1) / 2.0
        p_low, p_high = np.percentile(ndmi_normalized, (5, 95))
        ndmi_stretched = (ndmi_normalized - p_low) / (p_high - p_low + 1e-10)
        ndmi_stretched = np.clip(ndmi_stretched, 0, 1)
        gamma = 0.8
        ndmi_adjusted = np.power(ndmi_stretched, gamma)
        ndmi_adjusted = np.nan_to_num(ndmi_adjusted, nan=0.0, posinf=0.0, neginf=0.0)
        logger.debug(f"Calculated NDMI with shape: {ndmi_adjusted.shape}")
        return ndmi_adjusted, "done"
    except Exception as e:
        logger.error(f"Error calculating NDMI: {str(e)}")
        return None, f"error: {str(e)}"
# لسا محتاجة تعديلات عشان تخرج الصورة ب لون او لا 
# دالة لحفظ صورة المؤشر

#_______________________________________________________________________________________________________


#______________________________________________________________________________________________________

def save_tif_result(index_array: np.ndarray, analysis_name: str, session_id: str) -> str:
    """
    حفظ نتيجة التحليل كملف TIF (يدعم الرمادي وRGB).
    يستخدم metadata من أحد الباندات الأصلية إن وجدت.
    يرجع مسار ملف TIF المحفوظ.
    """
    try:
        # توليد اسم ملف فريد
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tif_filename = f"{analysis_name}_{timestamp}.tif"
        tif_path = os.path.join(TIF_DIR, tif_filename)

        tif_array = index_array.astype(np.float32)

        # معالجة الأبعاد: إذا كانت الصورة RGB (3 قنوات)
        if tif_array.ndim == 3 and tif_array.shape[2] == 3:
            # (height, width, 3) → (3, height, width)
            tif_array = np.transpose(tif_array, (2, 0, 1))
            band_count = 3
        elif tif_array.ndim == 2:
            # (height, width) → (1, height, width)
            tif_array = tif_array[np.newaxis, ...]
            band_count = 1
        elif tif_array.ndim == 3 and tif_array.shape[0] == 1:
            # (1, height, width)
            band_count = 1
        else:
            raise ValueError(f"Unsupported array shape for TIF export: {tif_array.shape}")

        # جلب metadata من أحد الباندات الأصلية
        metadata = None
        source_band = None
        if session_id in session_arrays:
            for band_name, band_array in session_arrays[session_id].items():
                if band_name in ['red', 'green', 'blue', 'nir', 'swir1', 'swir2', 'red_edge']:
                    band_file = os.path.join(UPLOAD_DIR, f"{band_name}_band_{session_id}.tif")
                    if os.path.exists(band_file):
                        with rasterio.open(band_file) as src:
                            metadata = {
                                'driver': 'GTiff',
                                'height': tif_array.shape[1],
                                'width': tif_array.shape[2],
                                'count': band_count,
                                'dtype': tif_array.dtype,
                                'crs': src.crs,
                                'transform': src.transform,
                                'nodata': -9999,
                                'compress': 'lzw'
                            }
                            source_band = band_name
                            logger.debug(f"Using metadata from {band_name} band for {analysis_name} TIF")
                            break
        if metadata is None:
            metadata = {
                'driver': 'GTiff',
                'height': tif_array.shape[1],
                'width': tif_array.shape[2],
                'count': band_count,
                'dtype': tif_array.dtype,
                'nodata': -9999,
                'compress': 'lzw'
            }
            logger.warning(f"No metadata found for {analysis_name} TIF, using default values")

        # الحفظ باستخدام rasterio
        with rasterio.open(tif_path, 'w', **metadata) as dst:
            dst.write(tif_array)

        logger.debug(f"Saved {analysis_name} TIF to {tif_path} with metadata from {source_band if source_band else 'default'}")
        return tif_path
    except Exception as e:
        logger.error(f"Error saving TIF result: {str(e)}")
        raise Exception(f"Failed to save TIF result: {str(e)}")

def save_index_image(index_array: np.ndarray, output_path: str, color_mode: str = "grayscale", analysis_name: str = None, session_id: str = None) -> str:
    """
    Save index image as PNG for visualization.
    If analysis_name is provided, also saves a TIF version for classification.
    """
    try:
        # Save PNG version for visualization
        if color_mode == "colored":
            colormap = cm.RdYlGn if any(x in output_path.lower() for x in ["ndvi", "evi", "savi", "gci","arvi", "gndvi", "msavi", "osavi", "ndre", "reci", "sipi", "cvi", "vari", "gli", "avi", "lai", "ndvi", "evi", "savi", "gci","ndwi","aweish","aweinsh","wri","ndbi"]) else cm.Blues
            plt.figure(figsize=(10, 10))
            plt.imshow(index_array, cmap=colormap, vmin=0, vmax=1)
            plt.axis('off')
            plt.savefig(output_path, bbox_inches='tight', pad_inches=0, format='png')
            plt.close()
        else:
            index_normalized = (index_array - index_array.min()) / (index_array.max() - index_array.min() + 1e-10)
            p_low, p_high = np.percentile(index_normalized, (2, 98))
            index_stretched = (index_normalized - p_low) / (p_high - p_low + 1e-10)
            index_stretched = np.clip(index_stretched, 0, 1)
            gamma = 0.9
            index_adjusted = np.power(index_stretched, gamma)
            index_scaled = (index_adjusted * 255).astype(np.uint8)
            Image.fromarray(index_scaled).save(output_path)
        
        # If analysis_name is provided, save TIF version with metadata
        if analysis_name and session_id:
            tif_path = save_tif_result(index_array, analysis_name, session_id)
            logger.debug(f"Saved index image to {output_path} and TIF to {tif_path}")
        else:
            logger.debug(f"Saved index image to {output_path}")
            
        return output_path
    except Exception as e:
        logger.error(f"Error saving index image: {str(e)}")
        raise Exception(f"Failed to save index image: {str(e)}")
