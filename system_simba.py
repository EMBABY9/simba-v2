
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

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


try:
    llm = OllamaLLM(model="minimax-m2:cloud ")
    logger.info("Ollama LLM initialized with minimax-m2:cloud successfully")
except Exception as e:
    logger.error(f"Failed to initialize Ollama LLM: {str(e)}")
    raise

UPLOAD_DIR = "Uploads"
if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)

# Add new constant for TIF directory
TIF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tif_results")
os.makedirs(TIF_DIR, exist_ok=True)

DEM_DIR = "dem_file"
os.makedirs(DEM_DIR, exist_ok=True)

# قواميس لتخزين الذاكرة ومصفوفات الصور
session_memories = {}
session_arrays = {}

def get_session_memory(session_id: str) -> ConversationSummaryBufferMemory:
    if session_id not in session_memories:
        session_memories[session_id] = ConversationSummaryBufferMemory(
            llm=llm,
            max_token_limit=500,
            return_messages=True
        )
        logger.debug(f"Created new memory for session: {session_id}")
    return session_memories[session_id]

# دالة لتنظيف علامات <think>
def clean_think_tags(text: str) -> str:
    while '<think>' in text and '</think>' in text:
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    text = re.sub(r'<think>.*$', '', text, flags=re.DOTALL)
    text = re.sub(r'^.*</think>', '', text, flags=re.DOTALL)
    text = re.sub(r'</?think>', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# دالة للتحقق من وجود ملفات DEM في مجلد dem_file
def get_dem_files() -> list:
    """
    تبحث في مجلد dem_file عن ملفات DEM
    ترجع قائمة بالمسارات الكاملة للملفات التي تحتوي على 'dem' في الاسم
    """
    try:
        dem_dir = DEM_DIR
        if not os.path.exists(dem_dir):
            logger.debug(f"DEM directory {dem_dir} does not exist")
            return []
        
        dem_files = []
        for filename in os.listdir(dem_dir):
            if filename.lower().endswith(('.tif', '.tiff')) and 'dem' in filename.lower():
                filepath = os.path.join(dem_dir, filename)
                abs_path = os.path.abspath(filepath)
                dem_files.append(abs_path)
                logger.debug(f"Found DEM file: {abs_path}")
        
        logger.debug(f"Total DEM files found: {len(dem_files)}")
        return dem_files
    except Exception as e:
        logger.error(f"Error checking DEM files: {str(e)}")
        return []


def identify_band_type(filename: str) -> str:
    filename_lower = filename.lower()
    if any(x in filename_lower for x in ["dem", "elevation", "height", "dtm"]):
        return "dem"
    elif any(x in filename_lower for x in ["b1", "band1", "coastal"]):
        return "coastal"
    elif any(x in filename_lower for x in ["b2", "band2", "blue", "B02"]):
        return "blue"
    elif any(x in filename_lower for x in ["b3", "band3", "green", "B03"]):
        return "green"
    elif any(x in filename_lower for x in ["b4", "band4", "red", "B04"]):
        return "red"
    elif any(x in filename_lower for x in ["b5", "band5", "nir", "B05"]):
        return "nir"
    elif any(x in filename_lower for x in ["b6", "band6", "swir1", "mir", "swir"]):
        return "swir1"
    elif any(x in filename_lower for x in ["b7", "band7", "swir2"]):
        return "swir2"
    elif any(x in filename_lower for x in ["b8", "band8", "pan"]):
        return "pan"
    elif any(x in filename_lower for x in ["b9", "band9", "cirrus"]):
        return "cirrus"
    elif any(x in filename_lower for x in ["b10", "band10", "tirs1"]):
        return "tirs1"
    elif any(x in filename_lower for x in ["b11", "band11", "tirs2"]):
        return "tirs2"
    elif any(x in filename_lower for x in ["B05", "rededge", "red_edge", "re"]):
        return "re"
    else:
        logger.warning(f"Unknown band type for file: {filename}")
        return "unknown"

# دالة لحفظ الصورة
async def save_image(file: UploadFile) -> dict:
    try:
        # تحديد المجلد المناسب بناءً على اسم الملف  dem file 
        
        if "dem" in file.filename.lower():
            save_dir = DEM_DIR
        else:
            save_dir = UPLOAD_DIR
        file_path = os.path.join(save_dir, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        band_type = identify_band_type(file.filename)
        if band_type == "unknown":
            logger.error(f"Cannot identify band type for file: {file.filename}")
            raise ValueError(f"Cannot identify band type for file: {file.filename}")
        logger.debug(f"Saved image: {file_path}, band_type: {band_type}")
        return {"file_path": file_path, "band_type": band_type}
    except Exception as e:
        logger.error(f"Error saving image {file.filename}: {str(e)}")
        raise Exception(f"Failed to save image: {str(e)}")

# دالة لتحويل الصورة إلى مصفوفة NumPy

def image_to_numpy(file_path: str) -> np.ndarray:
    try:
        # لو الملف فيه dem في اسمه متشتغلش عليه
        if "dem" in file_path.lower():
            logger.warning(f"Skipped DEM file: {file_path}")
            raise Exception(f"Skipping DEM file: {file_path}")

        with Image.open(file_path) as img:
            img_array = np.array(img)

        logger.debug(f"Converted {file_path} to NumPy array with shape: {img_array.shape}")
        return img_array

    except UnidentifiedImageError:
        logger.error(f"File {file_path} is not a valid image")
        raise Exception(f"File {file_path} is not a valid image")

    except Exception as e:
        logger.error(f"Error converting image {file_path} to NumPy array: {str(e)}")
        raise Exception(f"Failed to convert image to NumPy array: {str(e)}")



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
