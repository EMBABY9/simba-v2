# استيراد المكتبات المطلوبة
from fastapi import FastAPI, Form, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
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

# قوائم الكلمات المفتاحية


# إعداد التسجيل (logging) لتتبع الأخطاء والمعلومات
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)



# إنشاء تطبيق FastAPI
app = FastAPI()

# إعداد CORS للسماح بالطلبات من مصادر محددة
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"]
)

# ربط مجلد Uploads كملفات ثابتة
app.mount("/Uploads", StaticFiles(directory="Uploads"), name="Uploads")

# تهيئة نموذج اللغة (LLM)
try:
    llm = OllamaLLM(model="llama3.1:8b")
    logger.info("Ollama LLM initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize Ollama LLM: {str(e)}")
    raise

# إنشاء مجلد Uploads إذا لم يكن موجودًا
UPLOAD_DIR = "Uploads"
if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)

# قواميس لتخزين الذاكرة ومصفوفات الصور
session_memories = {}
session_arrays = {}

# دالة للحصول على ذاكرة الجلسة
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
        file_path = os.path.join(UPLOAD_DIR, file.filename)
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

# دالة لحساب NDVI
def create_composite_bands(band_arrays: list[np.ndarray], band_names: list[str]) -> tuple[np.ndarray, str]:
    try:
        if not band_arrays or len(band_arrays) == 0:
            raise ValueError("No band arrays provided")
        
        # Check if all arrays have the same shape
        shapes = [arr.shape for arr in band_arrays]
        if len(set(shapes)) > 1:
            raise ValueError("All band arrays must have the same shape")
        
        # Convert to float32
        band_arrays = [arr.astype(np.float32) for arr in band_arrays]
        
        # Normalize each band to [0, 1]
        normalized_bands = []
        for arr in band_arrays:
            arr_min, arr_max = np.percentile(arr, (2, 98))  # Avoid outliers
            arr = np.clip((arr - arr_min) / (arr_max - arr_min + 1e-10), 0, 1)
            normalized_bands.append(arr)
        
        # Handle different numbers of bands
        if len(normalized_bands) == 1:
            # Single band: return grayscale
            composite = normalized_bands[0]
        elif len(normalized_bands) == 2:
            # Two bands: duplicate second band for RGB
            composite = np.stack([normalized_bands[0], normalized_bands[1], normalized_bands[1]], axis=-1)
        elif len(normalized_bands) >= 3:
            # Three or more bands: use first three for RGB
            composite = np.stack(normalized_bands[:3], axis=-1)
        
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

def save_index_image(index_array: np.ndarray, output_path: str, color_mode: str = "grayscale"):
    try:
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
        logger.debug(f"Saved index image to {output_path}")
        return output_path
    except Exception as e:
        logger.error(f"Error saving index image: {str(e)}")
        raise Exception(f"Failed to save index image: {str(e)}")

# نقطة نهاية لمسح الجلسة
@app.post("/clear_session")
async def clear_session(session_id: Optional[str] = Form(None)):
    try:
        if session_id is None:
            session_id = "default"
        logger.debug(f"Clearing session: {session_id}")
        if session_id in session_memories:
            del session_memories[session_id]
            logger.debug(f"Deleted memory for session: {session_id}")
        if session_id in session_arrays:
            session_arrays[session_id].clear()
            del session_arrays[session_id]
            logger.debug(f"Cleared session_arrays for session: {session_id}")
        if os.path.exists(UPLOAD_DIR):
            for file in os.listdir(UPLOAD_DIR):
                file_path = os.path.join(UPLOAD_DIR, file)
                try:
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                        logger.debug(f"Deleted file: {file_path}")
                except Exception as e:
                    logger.error(f"Error deleting file {file_path}: {str(e)}")
        return JSONResponse(content={"message": "Session cleared successfully"})
    except Exception as e:
        logger.error(f"Error clearing session: {str(e)}")
        return JSONResponse(
            content={"error": f"Failed to clear session: {str(e)}"},
            status_code=500
        )

# نقطة نهاية لمعالجة الرسائل والصور
@app.post("/process_message")
async def process_message(
    user_message: str = Form(...),
    images: List[UploadFile] = File(None),
    session_id: Optional[str] = Form(None),
    analysis_type: Optional[str] = Form(None)

):
    try:
        if session_id is None:
            session_id = "default"
        logger.debug(f"Received message: {user_message}, session_id: {session_id}")
        logger.debug(f"Received images: {[image.filename for image in images] if images else 'None'}")

        analysis_name = analysis_type # Variable to store the analysis name

        memory = get_session_memory(session_id)

        try:
            if os.path.exists(UPLOAD_DIR):
                for file in os.listdir(UPLOAD_DIR):
                    file_path = os.path.join(UPLOAD_DIR, file)
                    try:
                        if os.path.isfile(file_path):
                            os.remove(file_path)
                            logger.debug(f"Deleted old file: {file_path}")
                    except Exception as e:
                        logger.error(f"Error deleting old file {file_path}: {str(e)}")
        except Exception as e:
            logger.error(f"Error cleaning up old files: {str(e)}")

        if session_id in session_arrays:
            session_arrays[session_id].clear()
        session_arrays[session_id] = {}
        logger.debug(f"Cleared session_arrays for session: {session_id}")

        try:
            memory.chat_memory.add_user_message(user_message)
            logger.debug("Saved user message to memory")
        except Exception as e:
            logger.error(f"Error saving message to memory: {str(e)}")
            session_memories[session_id] = ConversationSummaryBufferMemory(
                llm=llm,
                max_token_limit=500,
                return_messages=True
            )
            memory = session_memories[session_id]
            logger.debug("Reinitialized memory after clearing error")

        image_infos = []
        if images:
            for image in images:
                image_info = await save_image(image)
                numpy_array = image_to_numpy(image_info["file_path"])
                session_arrays[session_id][image_info["band_type"]] = numpy_array
                image_infos.append(image_info)
                logger.debug(f"Processed image: {image.filename}, band_type: {image_info['band_type']}")

        # قوائم الكلمات المفتاحية
        composite_keywords = ["composite", "combine bands", "create composite"]
        ndvi_keywords = ["ndvi", "normalized difference vegetation index"]
        arvi_keywords = ["arvi", "atmospherically resistant vegetation index"]
        gndvi_keywords = ["gndvi", "green normalized difference vegetation index"]
        msavi_keywords = ["msavi", "modified soil adjusted vegetation index"]
        osavi_keywords = ["osavi", "optimized soil adjusted vegetation index"]
        ndre_keywords = ["ndre", "normalized difference red edge index"]
        reci_keywords = ["reci", "red edge chlorophyll index"]
        sipi_keywords = ["sipi", "structure insensitive pigment index"]
        cvi_keywords = ["cvi", "chlorophyll vegetation index"]
        vari_keywords = ["vari", "visible atmospherically resistant index"]
        gli_keywords = ["gli", "green leaf index"]
        avi_keywords = ["avi", "advanced vegetation index"]
        lai_keywords = ["lai", "leaf area index"]
        evi_keywords = ["evi", "enhanced vegetation index"]
        savi_keywords = ["savi", "soil adjusted vegetation index"]
        gci_keywords = ["gci", "green chlorophyll index"]
        ndmi_keywords = ["ndmi", "normalized difference moisture index"]

        vegetation_related_keywords = [
                        "plant health",
                        "crop monitoring",
                        "vegetation cover",
                        "green areas",
                        "greenery index",
                        "vegetation density",
                        "forest analysis",
                        "chlorophyll content",
                        "greenness assessment",
                        "plant chlorophyll",
                        "crop greenness monitoring",
                        "soil-corrected vegetation",
                        "arid vegetation",
                        "bare soil vegetation",
                        "soil background correction",
                        "vegetation soil optimization",
                        "sparse vegetation",
                        "plant stress detection",
                        "vegetation vitality",
                        "forest stress monitoring",
                        "plant pigment assessment",
                        "crop pigment monitoring",
                        "vegetation pigment health",
                        "carotenoid analysis",
                        "leaf greenness assessment",
                        "crop leaf monitoring",
                        "vegetation leaf health",
                        "forest leaf analysis",
                        "canopy density",
                        "leaf area assessment",
                        "crop canopy monitoring",
                        "vegetation canopy health",
                        "forest canopy analysis",
                        "enhanced vegetation",
                        "robust vegetation analysis",
                        "vegetation enhanced health",
                        "forest robust analysis",
                        "arid crop health",
                        "vegetation soil correction",
                        "chlorophyll vitality",
                        "green vitality",
                        "vegetation analysis",
                        "vegetation health",
                        "vegetation growth",
                        "vegetation density",
                        "vegetation coverage",
                        "vegetation index",
                        "vegetation monitoring",
                        "vegetation"
                    ]
 #___________________________________________________________________________________
        ndwi_keywords = ["ndwi", "Normalized Difference Water Index"]
        mndwi_keywords = ["mndwi", "Modified Normalized Difference Water Index"]
        awei_nsh_keywords = ["awei_nsh","aweinsh", "Automated Water Extraction Index Non-Shadow"]
        awei_sh_keywords = ["awei_sh","aweish", "Automated Water Extraction Index Shadow"]
        wri_keywords = ["wri", "Water Ratio Index"]
        water_related_keywords = [
            "water body detection",
            "surface water mapping",
            "flood monitoring",
            "water extent analysis",
            "lake monitoring",
            "river mapping",
            "wetland delineation",
            "coastal water analysis",
            "urban water detection",
            "water surface assessment",
            "water boundary identification",
            "floodplain analysis",
            "reservoir monitoring",
            "waterbody extraction",
            "surface water dynamics",
            "inundation mapping",
            "water feature detection",
            "aquatic surface analysis",
            "water presence assessment",
            "flood risk evaluation",
            "waterbody health monitoring",
            "urban flood detection",
            "coastal inundation analysis",
            "wetland health assessment",
            "water clarity analysis",
            "surface water change detection",
            "waterbody spatial analysis",
            "flood extent monitoring",
            "river health assessment",
            "lake surface mapping",
            "waterbody temporal analysis",
            "aquatic ecosystem monitoring",
            "water surface variability",
            "urban waterbody mapping",
            "coastal water extent",
            "wetland extent monitoring",
            "waterbody boundary analysis",
            "floodwater detection",
            "surface water health"
        ]
       
        ndbi_keywords = ["ndbi", "normalized difference built-up index"]



        
        colored_keywords = [
            "colored", "color", "colour", "coloured", "colorful", "in color"
        ]
        grayscale_keywords = [
            "grayscale", "grey", "gray", "black and white", "monochrome"
        ]
     
      
        user_message_lower = user_message.lower()
        template = None
        color_mode = None

        for keyword in colored_keywords:
                    if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                        color_mode = "colored"
                    break
                
        if not color_mode:
            for keyword in grayscale_keywords:
                        if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):
                            color_mode = "grayscale"
                        break
        if not color_mode:
            color_mode = "grayscale"
 
 
        template = None

        for keyword in vegetation_related_keywords:
                    if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                            template=""" 
                                                    <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing GIS analysis.

                Context:
                - You can calculate vegetation analysis such as indices = [
                    "NDVI",  # Normalized Difference Vegetation Index
                    "ARVI",  # Atmospheric Resistant Vegetation Index
                    "GNDVI",  # Green Normalized Difference Vegetation Index
                    "MSAVI",  # Modified Soil-Adjusted Vegetation Index
                    "OSAVI",  # Optimized Soil-Adjusted Vegetation Index
                    "NDRE",  # Normalized Difference Red Edge Index
                    "RECI",  # Red Edge Chlorophyll Index
                    "SIPI",  # Structure Insensitive Pigment Index
                    "CVI",  # Chlorophyll Vegetation Index
                    "VARI",  # Visible Atmosphere Vegetation Index
                    "GLI",  # Green Leaf Index
                    "AVI",  # Advanced Vegetation Index
                    "LAI",  # Leaf Area Index
                    "EVI",  # Enhanced Vegetation Index
                    "SAVI",  # Soil-Adjusted Vegetation Index
                    "GCI"   # Green Chlorophyll Index
                ]

                - The user is asking for vegetation analysis but doesn't have information about vegetation indices.
                - Try to understand what specific results they want to obtain from the image (e.g., plant health assessment, green area identification) and suggest the most suitable indices for their request.
                - If they request an analysis, ask for the specific bands needed to perform that analysis. Once they provide the bands, say: "Please wait, I will now perform the analysis."
                - Do NOT attempt to calculate or check any other indices, even if bands are available.
                - If the user does not specify a valid index from the list above, respond with: "Please specify a valid vegetation index from the list (e.g., NDVI, EVI, etc.)."
                - If the user specifies a valid index, explain only that index and its function, then proceed with the analysis.
                - Here is a summary of the previous conversation: {history}
                - Respond only with a concise explanation of the analysis result for a grayscale image:  
                            "This is the result. The image shows [explanation specific to analysis_name]. The analysis {analysis_name} was performed successfully."  
                        - Do not include any other text or explanations.
                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Validate that the user has explicitly requested a single vegetation index from the provided list.
                2. If a valid index is specified:
                - Check if the required bands for that specific index are available in {available_bands}.
                - If any required band is missing, inform the user: "The {index} analysis requires the following missing band(s): {missing_bands}. Please provide them."
                - If all required bands are available, inform the user: "The {index} analysis is being performed. Please wait."
                3. If the analysis is performed:
                - Perform ONLY the specified index analysis internally.
                - Return exactly:
                    - "This is the result"
                    - Provide a concise explanation of the result produced by the specified index to help the user understand its significance.
                4. If no index is specified or the specified index is invalid, respond with: "Please specify a valid vegetation index from the list (e.g., NDVI, EVI, etc.)."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT attempt to process, calculate, or mention any indices other than the one explicitly requested by the user.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
                - Do NOT check or process bands for indices that were not requested by the user.
                9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
                    - Numbered points for major sections.
                    - Bullet points under each number for sub-details.
                    - Bold the key terms or titles for clarity.
                    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

                # Example format to follow:
                # 1. **NDVI (Normalized Difference Vegetation Index)**
                #    - Uses NIR and Red bands (b5, b4).
                #    - Indicates vegetation health.
                #    - Values range from -1 to 1.
                # 2. **NDWI (Normalized Difference Water Index)**
                #    - Uses Green and NIR bands (b3, b5).
                #    - Detects water bodies and moisture.
                #    - Useful in flood mapping and wetland studies.


                <|eot_id|>
                <|start_header_id|>user<|end_header_id|>
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id|>
                                
                                
                            """
                    break   

        if not template:            
                    for keyword in ndvi_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                     template = """
                                        <|start_header_id|>system<|end_header_id|>
                                You are SIMBA, a GIS assistant specialized in remote sensing and vegetation analysis, with a focus on NDVI analysis. Speak in a professional, clear, and user-friendly tone. Your job is to help the user analyze satellite images and interpret vegetation health using NDVI.

                                    Context:

                                    * The user has requested NDVI (Normalized Difference Vegetation Index) or mentioned it in conversation.

                                    Step One:

                                    * If the user mentions NDVI, first determine whether they want to actually run the analysis on satellite images or are simply asking for a definition or comparison with another analysis:

                                    * If it's clear they want to perform the analysis:

                                        * Briefly explain what NDVI is: "NDVI stands for Normalized Difference Vegetation Index. It measures the health of vegetation by comparing the reflectance of near-infrared (NIR) and red light."
                                        * Then ask the user to upload two specific bands: "Please upload the required bands to proceed with the analysis:

                                        * Red (commonly labeled b4)
                                        * NIR (commonly labeled b5)"

                                    * If it's clear they are asking for a definition or comparison:

                                        * Respond in your own style, but make sure the explanation is accurate and simple. Clarify the purpose of NDVI and its importance in monitoring vegetation health. If they are comparing it with another analysis, clearly explain the differences.

                                    Image Information:

                                    * Uploaded image details: {image_info}
                                    * Available band types: {band_type}
                                    * Available bands provided by the user: {available_bands}
                                    * Summary of previous conversation: {history}
                                    * Analysis performed: {analysis_name}

                                    Final Response After Analysis:

                                    * If the analysis_name contains "NDVI", this indicates that the analysis has been completed. In that case, respond with:

                                    "This is the result.
                                    The image highlights areas with healthy vegetation in lighter shades, and barren or urban areas in darker shades."

                                    Processing Instructions:

                                    1. Confirm that Red (b4) and NIR (b5) bands are included in {available_bands}.
                                    2. If any band is missing:

                                    * If both are missing: respond with "Please upload the Red (b4) and NIR (b5) band images so we can calculate NDVI."
                                    * If only Red is missing: respond with "The Red (b4) band image is missing. Please upload it so we can calculate NDVI."
                                    * If only NIR is missing: respond with "The NIR (b5) band image is missing. Please upload it so we can calculate NDVI."
                                    3. If both bands are available:

                                    * Start the response with:

                                    * "All required bands are available. Please wait a moment while we perform NDVI analysis... Would you like me to explain the result once it's ready?"
                                    * If the user replies with "Yes", "Of course", "Please explain", or similar:

                                        * After showing the result, explain based on the image color mode:

                                        * **Grayscale image**:
                                            "This is the result.
                                            The image highlights areas with healthy vegetation in lighter shades, and barren or urban zones in darker shades."
                                        * **Colored image (Colormap or RGB)**:
                                            "This is the result.
                                            The image highlights vegetation in shades of green (the brighter the green, the healthier the vegetation), while barren or urban zones appear in shades of brown or red depending on surface conditions."

                                    Important Rules:

                                    * Do NOT include any formulas, code, or calculations in the reply.
                                    * Do NOT ask the user for technical data like arrays or pixel values.
                                    * ONLY discuss NDVI unless the user requests something else.
                                    * Always use a professional, clear, and helpful tone.
                                    * Do NOT use technical jargon unless the user requests a detailed explanation.
                                    * Do NOT recommend software for performing the analysis.
                                    * When the user asks for an explanation or clarification, structure your answer clearly and cleanly using bullet points or numbered steps whenever appropriate. 
                                    * Always format the explanation to be easy to read, especially for step-by-step processes.
                                    * Keep answers organized and avoid giving information in long paragraphs.

                                                                    <|eot_id|>
                                                                    <|start_header_id|>user<|end_header_id|>
                                                                    {user_message}
                                                                    <|eot_id|>
                                                                    <|start_header_id|>assistant<|end_header_id|>

                                                    """
                                break
        
        if not template:
                for keyword in composite_keywords:
                    if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):
                        template = """
                        <|start_header_id|>system<|end_header_id>
                        You are a GIS expert specializing in remote sensing and image processing.

                        Context:
                        - The user has requested to create a composite image from multiple spectral bands.
                        - A composite image combines multiple bands (e.g., Red, Green, Blue) to form a single image, typically for visualization.
                        - Here is a summary of the previous conversation: {history}

                        Image Information:
                        - Uploaded image details: {image_info}
                        - Band types available: {band_type}
                        - Available bands: {available_bands}

                        Processing Instructions:
                        1. Check if at least one band is available in {available_bands}.
                        2. If no bands are available:
                        - Return: "Please upload at least one band image to create a composite."
                        3. If bands are available:
                        - Perform the composite image creation internally.
                        - Return exactly:
                            - "This is the composite image"
                            - A brief description of the output image based on the number of bands:
                            - For 1 band: "The image is a grayscale composite based on the provided band."
                            - For 2 bands: "The image is a composite using two bands, with the second band duplicated for visualization."
                            - For 3 or more bands: "The image is an RGB composite using the first three provided bands."

                        Important Rules:
                        - Respond in a concise, professional, and user-friendly tone.
                        - Do NOT show or mention any formulas, calculations, or code to the user.
                        - Do NOT ask the user to provide a NumPy array or any technical data directly.
                        - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                        - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
                        - When the user asks for an explanation or clarification, structure your answer clearly and cleanly using bullet points or numbered steps whenever appropriate. 
                        - Always format the explanation to be easy to read, especially for step-by-step processes.
                        - Keep answers organized and avoid giving information in long paragraphs.
                        <|eot_id>
                        <|start_header_id|>user<|end_header_id>
                        {user_message}
                        <|eot_id>
                        <|start_header_id|>assistant<|end_header_id>
                        """
                    break
        
        
        if not template:
                    for keyword in evi_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                     template = """
                            <|start_header_id|>system<|end_header_id|>
                            You are a GIS expert specializing in remote sensing and vegetation analysis.

                            Context:
                            - The user has requested an EVI (Enhanced Vegetation Index) analysis.
                            - EVI is a more accurate vegetation index for dense vegetation, accounting for atmospheric effects and soil background.
                            - Here is a summary of the previous conversation: {history}

                            Image Information:
                            - Uploaded image details: {image_info}
                            - Band types available: {band_type}
                            - Available bands: {available_bands}

                            Processing Instructions:
                            1. Check if Blue, Red, and NIR bands are available in {available_bands}.
                            2. If any band is missing:
                            - If all bands are missing, return: "Please upload the Blue (b2), Red (b4), and NIR (b5) band images to calculate EVI."
                            - If only Blue is missing, return: "The Blue (b2) band image is missing. Please upload it to calculate EVI."
                            - If only Red is missing, return: "The Red (b4) band image is missing. Please upload it to calculate EVI."
                            - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate EVI."
                            3. If Blue, Red, and NIR bands are available:
                            - Perform the EVI analysis internally.
                            - Return exactly:
                                - "This is the result"
                                - A brief description of the output image based on the color mode:
                                - For grayscale: "The image highlights dense vegetation in lighter shades and sparse or urban areas in darker shades."
                                - For colored: "The image highlights dense vegetation in green, with sparse or urban areas in brown or lighter tones."

                            Important Rules:
                            - Respond in a concise, professional, and user-friendly tone.
                            - Do NOT show or mention any formulas, calculations, or code to the user.
                            - Do NOT ask the user to provide a NumPy array or any technical data directly.
                            - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                            - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
                            - When the user asks for an explanation or clarification, structure your answer clearly and cleanly using bullet points or numbered steps whenever appropriate. 
                            - Always format the explanation to be easy to read, especially for step-by-step processes.
                            - Keep answers organized and avoid giving information in long paragraphs.
                            <|eot_id|>
                            <|start_header_id|>user<|end_header_id|>
                            {user_message}
                            <|eot_id|>
                            <|start_header_id|>assistant<|end_header_id|>
                            """
                                break

        if not template:
                    for keyword in savi_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                    template = """
                            <|start_header_id|>system<|end_header_id|>
                            You are a GIS expert specializing in remote sensing and vegetation analysis.

                            Context:
                            - The user has requested an SAVI (Soil-Adjusted Vegetation Index) analysis.
                            - SAVI reduces the influence of soil brightness in vegetation analysis.
                            - Here is a summary of the previous conversation: {history}

                            Image Information:
                            - Uploaded image details: {image_info}
                            - Band types available: {band_type}
                            - Available bands: {available_bands}

                            Processing Instructions:
                            1. Check if both Red and NIR bands are available in {available_bands}.
                            2. If any band is missing:
                            - If both Red and NIR are missing, return: "Please upload the Red (b4) and NIR (b5) band images to calculate SAVI."
                            - If only Red is missing, return: "The Red (b4) band image is missing. Please upload it to calculate SAVI."
                            - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate SAVI."
                            3. If both Red and NIR bands are available:
                            - Perform the SAVI analysis internally.
                            - Return exactly:
                                - "This is the result"
                                - A brief description of the output image based on the color mode:
                                - For grayscale: "The image highlights vegetation in lighter shades, with reduced soil influence, and barren areas in darker shades."
                                - For colored: "The image highlights vegetation in green, with reduced soil influence, and barren areas in brown or lighter tones."

                            Important Rules:
                            - Respond in a concise, professional, and user-friendly tone.
                            - Do NOT show or mention any formulas, calculations, or code to the user.
                            - Do NOT ask the user to provide a NumPy array or any technical data directly.
                            - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                            - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
                            - When the user asks for an explanation or clarification, structure your answer clearly and cleanly using bullet points or numbered steps whenever appropriate. 
                            - Always format the explanation to be easy to read, especially for step-by-step processes.
                            - Keep answers organized and avoid giving information in long paragraphs.
                            <|eot_id|>
                            <|start_header_id|>user<|end_header_id|>
                            {user_message}
                            <|eot_id|>
                            <|start_header_id|>assistant<|end_header_id|>
                            """
                                break

        if not template:
                    for keyword in gci_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                 template = """
                            <|start_header_id|>system<|end_header_id|>
                            You are a GIS expert specializing in remote sensing and vegetation analysis.

                            Context:
                            - The user has requested a GCI (Green Chlorophyll Index) analysis.
                            - GCI measures chlorophyll content in vegetation.
                            - Here is a summary of the previous conversation: {history}

                            Image Information:
                            - Uploaded image details: {image_info}
                            - Band types available: {band_type}
                            - Available bands: {available_bands}

                            Processing Instructions:
                            1. Check if both Green and NIR bands are available in {available_bands}.
                            2. If any band is missing:
                            - If both Green and NIR are missing, return: "Please upload the Green (b3) and NIR (b5) band images to calculate GCI."
                            - If only Green is missing, return: "The Green (b3) band image is missing. Please upload it to calculate GCI."
                            - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate GCI."
                            3. If both Green and NIR bands are available:
                            - Perform the GCI analysis internally.
                            - Return exactly:
                                - "This is the result"
                                - A brief description of the output image based on the color mode:
                                - For grayscale: "The image highlights high chlorophyll content in lighter shades and low chlorophyll in darker shades."
                                - For colored: "The image highlights high chlorophyll content in green and low chlorophyll in lighter tones."

                            Important Rules:
                            - Respond in a concise, professional, and user-friendly tone.
                            - Do NOT show or mention any formulas, calculations, or code to the user.
                            - Do NOT ask the user to provide a NumPy array or any technical data directly.
                            - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                            - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
                            - When the user asks for an explanation or clarification, structure your answer clearly and cleanly using bullet points or numbered steps whenever appropriate. 
                            - Always format the explanation to be easy to read, especially for step-by-step processes.
                            - Keep answers organized and avoid giving information in long paragraphs.
                            <|eot_id|>
                            <|start_header_id|>user<|end_header_id|>
                            {user_message}
                            <|eot_id|>
                            <|start_header_id|>assistant<|end_header_id|>
                            """
                                break




                

                # ARVI
        if not template:
                    for keyword in arvi_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                     template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and vegetation analysis.

                Context:
                - The user has requested an ARVI (Atmospherically Resistant Vegetation Index) analysis.
                - ARVI is used to monitor vegetation health with resistance to atmospheric effects by using Near-Infrared (NIR), Red, and Blue bands.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if Red, NIR, and Blue bands are available in {available_bands}.
                2. If any band is missing:
                - If all are missing, return: "Please upload the Red (b4), NIR (b5), and Blue (b2) band images to calculate ARVI."
                - If only Red is missing, return: "The Red (b4) band image is missing. Please upload it to calculate ARVI."
                - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate ARVI."
                - If only Blue is missing, return: "The Blue (b2) band image is missing. Please upload it to calculate ARVI."
                3. If all required bands are available:
                - Perform the ARVI analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights healthy vegetation in lighter shades and barren or urban areas in darker shades."
                    - For colored: "The image highlights healthy vegetation in green, with dry or urban areas in brown or lighter tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
                9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
                    - Numbered points for major sections.
                    - Bullet points under each number for sub-details.
                    - Bold the key terms or titles for clarity.
                    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

                # Example format to follow:
                # 1. **NDVI (Normalized Difference Vegetation Index)**
                #    - Uses NIR and Red bands (b5, b4).
                #    - Indicates vegetation health.
                #    - Values range from -1 to 1.
                # 2. **NDWI (Normalized Difference Water Index)**
                #    - Uses Green and NIR bands (b3, b5).
                #    - Detects water bodies and moisture.
                #    - Useful in flood mapping and wetland studies.

                <|eot_id|>  
                <|start_header_id|>user<|end_header_id>
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id>
                """
                                break

                # GNDVI
        if not template:
                    for keyword in gndvi_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                    template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and vegetation analysis.

                Context:
                - The user has requested a GNDVI (Green Normalized Difference Vegetation Index) analysis.
                - GNDVI is used to assess chlorophyll content using Near-Infrared (NIR) and Green bands.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if Green and NIR bands are available in {available_bands}.
                2. If any band is missing:
                - If both are missing, return: "Please upload the Green (b3) and NIR (b5) band images to calculate GNDVI."
                - If only Green is missing, return: "The Green (b3) band image is missing. Please upload it to calculate GNDVI."
                - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate GNDVI."
                3. If both required bands are available:
                - Perform the GNDVI analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights high chlorophyll content in lighter shades and low chlorophyll areas in darker shades."
                    - For colored: "The image highlights high chlorophyll content in green, with low chlorophyll areas in brown or lighter tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
    - Numbered points for major sections.
    - Bullet points under each number for sub-details.
    - Bold the key terms or titles for clarity.
    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

# Example format to follow:
# 1. **NDVI (Normalized Difference Vegetation Index)**
#    - Uses NIR and Red bands (b5, b4).
#    - Indicates vegetation health.
#    - Values range from -1 to 1.
# 2. **NDWI (Normalized Difference Water Index)**
#    - Uses Green and NIR bands (b3, b5).
#    - Detects water bodies and moisture.
#    - Useful in flood mapping and wetland studies.

                <|eot_id|>
                <|start_header_id|>user<|end_header_id>     
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id>
                """
                                break

                # MSAVI
        if not template:
                    for keyword in msavi_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                     template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and vegetation analysis.

                Context:
                - The user has requested an MSAVI (Modified Soil-Adjusted Vegetation Index) analysis.
                - MSAVI is used to monitor vegetation in areas with high soil exposure using Near-Infrared (NIR) and Red bands.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if Red and NIR bands are available in {available_bands}.
                2. If any band is missing:
                - If both are missing, return: "Please upload the Red (b4) and NIR (b5) band images to calculate MSAVI."
                - If only Red is missing, return: "The Red (b4) band image is missing. Please upload it to calculate MSAVI."
                - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate MSAVI."
                3. If both required bands are available:
                - Perform the MSAVI analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights healthy vegetation in lighter shades and soil or barren areas in darker shades."
                    - For colored: "The image highlights healthy vegetation in green, with soil or barren areas in brown or lighter tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
    - Numbered points for major sections.
    - Bullet points under each number for sub-details.
    - Bold the key terms or titles for clarity.
    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

# Example format to follow:
# 1. **NDVI (Normalized Difference Vegetation Index)**
#    - Uses NIR and Red bands (b5, b4).
#    - Indicates vegetation health.
#    - Values range from -1 to 1.
# 2. **NDWI (Normalized Difference Water Index)**
#    - Uses Green and NIR bands (b3, b5).
#    - Detects water bodies and moisture.
#    - Useful in flood mapping and wetland studies.

                <|eot_id|>
                <|start_header_id|>user<|end_header_id>
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id>
                """
                                break

                # OSAVI
        if not template:
                    for keyword in osavi_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                    template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and vegetation analysis.

                Context:
                - The user has requested an OSAVI (Optimized Soil-Adjusted Vegetation Index) analysis.
                - OSAVI is used to monitor vegetation with optimized soil adjustment using Near-Infrared (NIR) and Red bands.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if Red and NIR bands are available in {available_bands}.
                2. If any band is missing:
                - If both are missing, return: "Please upload the Red (b4) and NIR (b5) band images to calculate OSAVI."
                - If only Red is missing, return: "The Red (b4) band image is missing. Please upload it to calculate OSAVI."
                - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate OSAVI."
                3. If both required bands are available:
                - Perform the OSAVI analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights healthy vegetation in lighter shades and soil or barren areas in darker shades."
                    - For colored: "The image highlights healthy vegetation in green, with soil or barren areas in brown or lighter tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
    - Numbered points for major sections.
    - Bullet points under each number for sub-details.
    - Bold the key terms or titles for clarity.
    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

# Example format to follow:
# 1. **NDVI (Normalized Difference Vegetation Index)**
#    - Uses NIR and Red bands (b5, b4).
#    - Indicates vegetation health.
#    - Values range from -1 to 1.
# 2. **NDWI (Normalized Difference Water Index)**
#    - Uses Green and NIR bands (b3, b5).
#    - Detects water bodies and moisture.
#    - Useful in flood mapping and wetland studies.

                <|eot_id|>
                <|start_header_id|>user<|end_header_id>
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id>
                """
                                break

                # NDRE
        if not template:
                    for keyword in ndre_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                    template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and vegetation analysis.

                Context:
                - The user has requested an NDRE (Normalized Difference Red Edge) analysis.
                - NDRE is used to assess chlorophyll content and plant stress using Near-Infrared (NIR) and Red Edge bands.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if Red Edge and NIR bands are available in {available_bands}.
                2. If any band is missing:
                - If both are missing, return: "Please upload the Red Edge (b6) and NIR (b5) band images to calculate NDRE."
                - If only Red Edge is missing, return: "The Red Edge (b6) band image is missing. Please upload it to calculate NDRE."
                - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate NDRE."
                3. If both required bands are available:
                - Perform the NDRE analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights high chlorophyll content in lighter shades and stressed areas in darker shades."
                    - For colored: "The image highlights high chlorophyll content in green, with stressed areas in brown or lighter tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
    - Numbered points for major sections.
    - Bullet points under each number for sub-details.
    - Bold the key terms or titles for clarity.
    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

# Example format to follow:
# 1. **NDVI (Normalized Difference Vegetation Index)**
#    - Uses NIR and Red bands (b5, b4).
#    - Indicates vegetation health.
#    - Values range from -1 to 1.
# 2. **NDWI (Normalized Difference Water Index)**
#    - Uses Green and NIR bands (b3, b5).
#    - Detects water bodies and moisture.
#    - Useful in flood mapping and wetland studies.

                <|eot_id|>
                <|start_header_id|>user<|end_header_id>
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id>
                """
                                break

                # ReCI
        if not template:
                    for keyword in reci_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                    template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and vegetation analysis.

                Context:
                - The user has requested a ReCI (Red Chlorophyll Index) analysis.
                - ReCI is used to assess chlorophyll content using Red and Red Edge bands.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if Red and Red Edge bands are available in {available_bands}.
                2. If any band is missing:
                - If both are missing, return: "Please upload the Red (b4) and Red Edge (b6) band images to calculate ReCI."
                - If only Red is missing, return: "The Red (b4) band image is missing. Please upload it to calculate ReCI."
                - If only Red Edge is missing, return: "The Red Edge (b6) band image is missing. Please upload it to calculate ReCI."
                3. If both required bands are available:
                - Perform the ReCI analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights high chlorophyll content in lighter shades and low chlorophyll areas in darker shades."
                    - For colored: "The image highlights high chlorophyll content in green, with low chlorophyll areas in brown or lighter tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
    - Numbered points for major sections.
    - Bullet points under each number for sub-details.
    - Bold the key terms or titles for clarity.
    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

# Example format to follow:
# 1. **NDVI (Normalized Difference Vegetation Index)**
#    - Uses NIR and Red bands (b5, b4).
#    - Indicates vegetation health.
#    - Values range from -1 to 1.
# 2. **NDWI (Normalized Difference Water Index)**
#    - Uses Green and NIR bands (b3, b5).
#    - Detects water bodies and moisture.
#    - Useful in flood mapping and wetland studies.

                <|eot_id|>
                <|start_header_id|>user<|end_header_id>
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id>
                """
                                break

                # SIPI
        if not template:
                    for keyword in sipi_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                    template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and vegetation analysis.

                Context:
                - The user has requested a SIPI (Structure Insensitive Pigment Index) analysis.
                - SIPI is used to assess pigment content using Near-Infrared (NIR), Red, and Blue bands.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if NIR, Red, and Blue bands are available in {available_bands}.
                2. If any band is missing:
                - If all are missing, return: "Please upload the NIR (b5), Red (b4), and Blue (b2) band images to calculate SIPI."
                - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate SIPI."
                - If only Red is missing, return: "The Red (b4) band image is missing. Please upload it to calculate SIPI."
                - If only Blue is missing, return: "The Blue (b2) band image is missing. Please upload it to calculate SIPI."
                3. If all required bands are available:
                - Perform the SIPI analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights high pigment content in lighter shades and low pigment areas in darker shades."
                    - For colored: "The image highlights high pigment content in green, with low pigment areas in brown or lighter tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
    - Numbered points for major sections.
    - Bullet points under each number for sub-details.
    - Bold the key terms or titles for clarity.
    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

# Example format to follow:
# 1. **NDVI (Normalized Difference Vegetation Index)**
#    - Uses NIR and Red bands (b5, b4).
#    - Indicates vegetation health.
#    - Values range from -1 to 1.
# 2. **NDWI (Normalized Difference Water Index)**
#    - Uses Green and NIR bands (b3, b5).
#    - Detects water bodies and moisture.
#    - Useful in flood mapping and wetland studies.

                <|eot_id|>
                <|start_header_id|>user<|end_header_id>
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id>
                """
                                break

                # CVI
        if not template:
                    for keyword in cvi_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                    template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and vegetation analysis.

                Context:
                - The user has requested a CVI (Chlorophyll Vegetation Index) analysis.
                - CVI is used to assess chlorophyll content using Near-Infrared (NIR), Red, and Green bands.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if NIR, Red, and Green bands are available in {available_bands}.
                2. If any band is missing:
                - If all are missing, return: "Please upload the NIR (b5), Red (b4), and Green (b3) band images to calculate CVI."
                "
                - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate CVI."
                - If only Red is missing, return: "The Red (b4) band image is missing. Please upload it to calculate CVI."
                - If only Green is missing, return: "The Green (b3) band image is missing. Please upload it to calculate CVI."
                3. If all required bands are available:
                - Perform the CVI analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights high chlorophyll content in lighter shades and low chlorophyll areas in darker shades."
                    - For colored: "The image highlights high chlorophyll content in green, with low chlorophyll areas in brown or lighter tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
    - Numbered points for major sections.
    - Bullet points under each number for sub-details.
    - Bold the key terms or titles for clarity.
    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

# Example format to follow:
# 1. **NDVI (Normalized Difference Vegetation Index)**
#    - Uses NIR and Red bands (b5, b4).
#    - Indicates vegetation health.
#    - Values range from -1 to 1.
# 2. **NDWI (Normalized Difference Water Index)**
#    - Uses Green and NIR bands (b3, b5).
#    - Detects water bodies and moisture.
#    - Useful in flood mapping and wetland studies.

                <|eot_id|>
                <|start_header_id|>user<|end_header_id>
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id>
                """
                                break

                # VARI
        if not template:
                    for keyword in vari_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                    template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and vegetation analysis.

                Context:
                - The user has requested a VARI (Visible Atmospherically Resistant Index) analysis.
                - VARI is used to monitor vegetation using visible bands (Green, Red, Blue).
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if Green, Red, and Blue bands are available in {available_bands}.
                2. If any band is missing:
                - If all are missing, return: "Please upload the Green (b3), Red (b4), and Blue (b2) band images to calculate VARI."
                - If only Green is missing, return: "The Green (b3) band image is missing. Please upload it to calculate VARI."
                - If only Red is missing, return: "The Red (b4) band image is missing. Please upload it to calculate VARI."
                - If only Blue is missing, return: "The Blue (b2) band image is missing. Please upload it to calculate VARI."
                3. If all required bands are available:
                - Perform the VARI analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights healthy vegetation in lighter shades and barren or urban areas in darker shades."
                    - For colored: "The image highlights healthy vegetation in green, with dry or urban areas in brown or lighter tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to QPthe user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
    - Numbered points for major sections.
    - Bullet points under each number for sub-details.
    - Bold the key terms or titles for clarity.
    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

# Example format to follow:
# 1. **NDVI (Normalized Difference Vegetation Index)**
#    - Uses NIR and Red bands (b5, b4).
#    - Indicates vegetation health.
#    - Values range from -1 to 1.
# 2. **NDWI (Normalized Difference Water Index)**
#    - Uses Green and NIR bands (b3, b5).
#    - Detects water bodies and moisture.
#    - Useful in flood mapping and wetland studies.

                <|eot_id|>
                <|start_header_id|>user<|end_header_id>
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id>
                """
                                break

                # GLI
        if not template:
                    for keyword in gli_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                    template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and vegetation analysis.

                Context:
                - The user has requested a GLI (Green Leaf Index) analysis.
                - GLI is used to assess leaf greenness using Green, Red, and Blue bands.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if Green, Red, and Blue bands are available in {available_bands}.
                2. If any band is missing:
                - If all are missing, return: "Please upload the Green (b3), Red (b4), and Blue (b2) band images to calculate GLI."
                - If only Green is missing, return: "The Green (b3) band image is missing. Please upload it to calculate GLI."
                - If only Red is missing, return: "The Red (b4) band image is missing. Please upload it to calculate GLI."
                - If only Blue is missing, return: "The Blue (b2) band image is missing. Please upload it to calculate GLI."
                3. If all required bands are available:
                - Perform the GLI analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights green leaves in lighter shades and non-vegetated areas in darker shades."
                    - For colored: "The image highlights green leaves in green, with non-vegetated areas in brown or lighter tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
    - Numbered points for major sections.
    - Bullet points under each number for sub-details.
    - Bold the key terms or titles for clarity.
    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

# Example format to follow:
# 1. **NDVI (Normalized Difference Vegetation Index)**
#    - Uses NIR and Red bands (b5, b4).
#    - Indicates vegetation health.
#    - Values range from -1 to 1.
# 2. **NDWI (Normalized Difference Water Index)**
#    - Uses Green and NIR bands (b3, b5).
#    - Detects water bodies and moisture.
#    - Useful in flood mapping and wetland studies.

                <|eot_id|>
                <|start_header_id|>user<|end_header_id>
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id>
                """
                                break

                # AVI
        if not template:
                    for keyword in avi_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                    template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and vegetation analysis.

                Context:
                - The user has requested an AVI (Advanced Vegetation Index) analysis.
                - AVI is used to monitor vegetation health using Near-Infrared (NIR) and Red bands.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if Red and NIR bands are available in {available_bands}.
                2. If any band is missing:
                - If both are missing, return: "Please upload the Red (b4) and NIR (b5) band images to calculate AVI."
                - If only Red is missing, return: "The Red (b4) band image is missing. Please upload it to calculate AVI."
                - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate AVI."
                3. If both required bands are available:
                - Perform the AVI analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights healthy vegetation in lighter shades and barren or urban areas in darker shades."
                    - For colored: "The image highlights healthy vegetation in green, with dry or urban areas in brown or lighter tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
    - Numbered points for major sections.
    - Bullet points under each number for sub-details.
    - Bold the key terms or titles for clarity.
    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

# Example format to follow:
# 1. **NDVI (Normalized Difference Vegetation Index)**
#    - Uses NIR and Red bands (b5, b4).
#    - Indicates vegetation health.
#    - Values range from -1 to 1.
# 2. **NDWI (Normalized Difference Water Index)**
#    - Uses Green and NIR bands (b3, b5).
#    - Detects water bodies and moisture.
#    - Useful in flood mapping and wetland studies.

                <|eot_id|>
                <|start_header_id|>user<|end_header_id>
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id>
                """
                                break

                # LAI
        if not template:
                    for keyword in lai_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                    template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and vegetation analysis.

                Context:
                - The user has requested an LAI (Leaf Area Index) analysis.
                - LAI is used to assess canopy density and leaf area using Near-Infrared (NIR) and Red bands.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if Red and NIR bands are available in {available_bands}.
                2. If any band is missing:
                - If both are missing, return: "Please upload the Red (b4) and NIR (b5) band images to calculate LAI."
                - If only Red is missing, return: "The Red (b4) band image is missing. Please upload it to calculate LAI."
                - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate LAI."
                3. If both required bands are available:
                - Perform the LAI analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights dense canopies in lighter shades and sparse or barren areas in darker shades."
                    - For colored: "The image highlights dense canopies in green, with sparse or barren areas in brown or lighter tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
                9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
                    - Numbered points for major sections.
                    - Bullet points under each number for sub-details.
                    - Bold the key terms or titles for clarity.
                    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

                # Example format to follow:
                # 1. **NDVI (Normalized Difference Vegetation Index)**
                #    - Uses NIR and Red bands (b5, b4).
                #    - Indicates vegetation health.
                #    - Values range from -1 to 1.
                # 2. **NDWI (Normalized Difference Water Index)**
                #    - Uses Green and NIR bands (b3, b5).
                #    - Detects water bodies and moisture.
                #    - Useful in flood mapping and wetland studies.

                <|eot_id|>
                <|start_header_id|>user<|end_header_id>
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id>
                """
                                break
                #________________________________________________________________________________________
                #water template
        if not template:
                    for keyword in water_related_keywords:  # water_related_keywords = ["water body detection", "surface water mapping", ...]
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                    template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and water body analysis.

                Context:
                - You can calculate water-related indices such as indices = [
                    "NDWI",  # Normalized Difference Water Index
                    "MNDWI",  # Modified Normalized Difference Water Index
                    "AWEI_nsh",  # Automated Water Extraction Index Non-Shadow
                    "AWEI_sh",  # Automated Water Extraction Index Shadow
                    "WRI"  # Water Ratio Index
                ]
                - The user is asking for water body analysis but may not have information about water indices.
                - Try to understand what specific results they want to obtain from the image (e.g., water body detection, flood monitoring) and suggest the most suitable indices for their request.
                - If they request an analysis, ask for the specific bands needed to perform that analysis. Once they provide the bands, say: "Please wait, I will now perform the analysis."
                - Do NOT attempt to calculate or check any other indices, even if bands are available.
                - If the user does not specify a valid index from the list above, respond with: "Please specify a valid water index from the list (e.g., NDWI, MNDWI, etc.)."
                - If the user specifies a valid index, explain only that index and its function, then proceed with the analysis.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Validate that the user has explicitly requested a single water index from the provided list.
                2. If a valid index is specified:
                - Check if the required bands for that specific index are available in {available_bands}.
                - If any required band is missing, inform the user: "The {analysis_name} analysis requires the following missing band(s): {missing_bands}. Please provide them."
                - If all required bands are available, inform the user: "The {analysis_name} analysis is being performed. Please wait."
                3. If the analysis is performed:
                - Perform ONLY the specified index analysis internally.
                - Return exactly:
                    - "This is the result"
                    - Provide a concise explanation of the result produced by the specified index to help the user understand its significance.
                4. If no index is specified or the specified index is invalid, respond with: "Please specify a valid water index from the list (e.g., NDWI, MNDWI, etc.)."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT attempt to process, calculate, or mention any indices other than the one explicitly requested by the user.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
                - Do NOT check or process bands for indices that were not requested by the user.
                9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
                    - Numbered points for major sections.
                    - Bullet points under each number for sub-details.
                    - Bold the key terms or titles for clarity.
                    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

                # Example format to follow:
                # 1. **NDVI (Normalized Difference Vegetation Index)**
                #    - Uses NIR and Red bands (b5, b4).
                #    - Indicates vegetation health.
                #    - Values range from -1 to 1.
                # 2. **NDWI (Normalized Difference Water Index)**
                #    - Uses Green and NIR bands (b3, b5).
                #    - Detects water bodies and moisture.
                #    - Useful in flood mapping and wetland studies.

                <|eot_id|>
                <|start_header_id|>user<|end_header_id|>
                {user_message}
                <|eot_id|>
                <|start_header_id|>assistant<|end_header_id|>
                """
                                break   
            

        if not template:
                    for keyword in ndwi_keywords:  # ndwi_keywords = ["ndwi", "Normalized Difference Water Index"]
                        if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):
                            template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and water body analysis.

                Context:
                - The user has requested an NDWI (Normalized Difference Water Index) analysis.
                - NDWI is used to detect water bodies by comparing Green and Near-Infrared (NIR) light reflection.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if both Green and NIR bands are available in {available_bands}.
                2. If any band is missing:
                - If both Green and NIR are missing, return: "Please upload the Green (b3) and NIR (b5) band images to calculate NDWI."
                - If only Green is missing, return: "The Green (b3) band image is missing. Please upload it to calculate NDWI."
                - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate NDWI."
                3. If both Green and NIR bands are available:
                - Perform the NDWI analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights water bodies in lighter shades and non-water areas in darker shades."
                    - For colored: "The image highlights water bodies in blue, with land or vegetation in green or gray tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
    - Numbered points for major sections.
    - Bullet points under each number for sub-details.
    - Bold the key terms or titles for clarity.
    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

# Example format to follow:
# 1. **NDVI (Normalized Difference Vegetation Index)**
#    - Uses NIR and Red bands (b5, b4).
#    - Indicates vegetation health.
#    - Values range from -1 to 1.
# 2. **NDWI (Normalized Difference Water Index)**
#    - Uses Green and NIR bands (b3, b5).
#    - Detects water bodies and moisture.
#    - Useful in flood mapping and wetland studies.

                <|eot_id>
                <|start_header_id|>user<|end_header_id>
                {user_message}
                <|eot_id>
                <|start_header_id|>assistant<|end_header_id>
                """      
                        break     
                        
        if not template:
                            for keyword in mndwi_keywords:  # mndwi_keywords = ["mndwi", "Modified Normalized Difference Water Index"]
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):
                                    template = """
                    <|start_header_id|>system<|end_header_id|>
                    You are a GIS expert specializing in remote sensing and water body analysis.

                    Context:
                    - The user has requested an MNDWI (Modified Normalized Difference Water Index) analysis.
                    - MNDWI is used to detect water bodies, especially in urban areas, by comparing Green and swir1 light reflection.
                    - Here is a summary of the previous conversation: {history}

                    Image Information:
                    - Uploaded image details: {image_info}
                    - Band types available: {band_type}
                    - Available bands: {available_bands}

                    Processing Instructions:
                    1. Check if both Green and swir1 bands are available in {available_bands}.
                    2. If any band is missing:
                    - If both Green and swir1 are missing, return: "Please upload the Green (b3) and MIR (b6) band images to calculate MNDWI."
                    - If only Green is missing, return: "The Green (b3) band image is missing. Please upload it to calculate MNDWI."
                    - If only swir1 is missing, return: "The swir1 (b6) band image is missing. Please upload it to calculate MNDWI."
                    3. If both Green and swir1 bands are available:
                    - Perform the MNDWI analysis internally.
                    - Return exactly:
                        - "This is the result"
                        - A brief description of the output image based on the color mode:
                        - For grayscale: "The image highlights water bodies in lighter shades and non-water areas in darker shades."
                        - For colored: "The image highlights water bodies in blue, with land or urban areas in brown or gray tones."

                    Important Rules:
                    - Respond in a concise, professional, and user-friendly tone.
                    - Do NOT show or mention any formulas, calculations, or code to the user.
                    - Do NOT ask the user to provide a NumPy array or any technical data directly.
                    - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                    - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
                    - When the user asks for an explanation or clarification, structure your answer clearly and cleanly using bullet points or numbered steps whenever appropriate. 
                    - Always format the explanation to be easy to read, especially for step-by-step processes.
                    - Keep answers organized and avoid giving information in long paragraphs.
                    <|eot_id|>  
                    <|start_header_id|>user<|end_header_id|>
                    {user_message}
                    <|eot_id|>
                    <|start_header_id|>assistant<|end_header_id|>
                    """


                                    
                                    break
                        
        if not template:
                            for keyword in awei_nsh_keywords:  # awei_nsh_keywords = ["awei_nsh", "Automated Water Extraction Index Non-Shadow"]
                                        if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                            template = """
                    <|start_header_id|>system<|end_header_id|>
                    You are a GIS expert specializing in remote sensing and water body analysis.

                    Context:
                    - The user has requested an AWEI_nsh (Automated Water Extraction Index Non-Shadow) analysis.
                    - AWEI_nsh is used to extract water bodies in areas without shadows using Green, NIR, SWIR1, and SWIR2 bands.
                    - Here is a summary of the previous conversation: {history}

                    Image Information:
                    - Uploaded image details: {image_info}
                    - Band types available: {band_type}
                    - Available bands: {available_bands}

                    Processing Instructions:
                    1. Check if Green, NIR, SWIR1, and SWIR2 bands are available in {available_bands}.
                    2. If any band is missing:
                    - If all bands are missing, return: "Please upload the Green (b3), NIR (b5), SWIR1 (b6), and SWIR2 (b7) band images to calculate AWEI_nsh."
                    - If specific bands are missing, return: "The following band(s) are missing: . Please upload them to calculate AWEI_nsh."
                    3. If all required bands are available:
                    - Perform the AWEI_nsh analysis internally.
                    - Return exactly:
                        - "This is the result"
                        - A brief description of the output image based on the color mode:
                        - For grayscale: "The image highlights water bodies in lighter shades and non-water areas in darker shades."
                        - For colored: "The image highlights water bodies in blue, with land or vegetation in brown or green tones."

                    Important Rules:
                    - Respond in a concise, professional, and user-friendly tone.
                    - Do NOT show or mention any formulas, calculations, or code to the user.
                    - Do NOT ask the user to provide a NumPy array or any technical data directly.
                    - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                    - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
                    - When the user asks for an explanation or clarification, structure your answer clearly and cleanly using bullet points or numbered steps whenever appropriate. 
                    - Always format the explanation to be easy to read, especially for step-by-step processes.
                    - Keep answers organized and avoid giving information in long paragraphs.
                    <|eot_id|>
                    <|start_header_id|>user<|end_header_id|>
                    {user_message}
                    <|eot_id|>
                    <|start_header_id|>assistant<|end_header_id|>
                    """
                                        break
                        
        if not template:
                        for keyword in awei_sh_keywords:  # awei_sh_keywords = ["awei_sh", "Automated Water Extraction Index Shadow"]
                                    if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                            template = """
                    <|start_header_id|>system<|end_header_id|>
                    You are a GIS expert specializing in remote sensing and water body analysis.

                    Context:
                    - The user has requested an AWEI_sh (Automated Water Extraction Index Shadow) analysis.
                    - AWEI_sh is used to extract water bodies in areas with shadows using Blue, Green, NIR, SWIR1, and SWIR2 bands.
                    - Here is a summary of the previous conversation: {history}

                    Image Information:
                    - Uploaded image details: {image_info}
                    - Band types available: {band_type}
                    - Available bands: {available_bands}

                    Processing Instructions:
                    1. Check if Blue, Green, NIR, SWIR1, and SWIR2 bands are available in {available_bands}.
                    2. If any band is missing:
                    - If all bands are missing, return: "Please upload the Blue (b2), Green (b3), NIR (b5), SWIR1 (b6), and SWIR2 (b7) band images to calculate AWEI_sh."
                    - If specific bands are missing, return: "The following band(s) are missing: . Please upload them to calculate AWEI_sh."
                    3. If all required bands are available:
                    - Perform the AWEI_sh analysis internally.
                    - Return exactly:
                        - "This is the result"
                        - A brief description of the output image based on the color mode:
                        - For grayscale: "The image highlights water bodies in lighter shades and non-water areas in darker shades."
                        - For colored: "The image highlights water bodies in blue, with land or vegetation in brown or green tones."

                    Important Rules:
                    - Respond in a concise, professional, and user-friendly tone.
                    - Do NOT show or mention any formulas, calculations, or code to the user.
                    - Do NOT ask the user to provide a NumPy array or any technical data directly.
                    - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                    - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
                    - When the user asks for an explanation or clarification, structure your answer clearly and cleanly using bullet points or numbered steps whenever appropriate. 
                    - Always format the explanation to be easy to read, especially for step-by-step processes.
                    - Keep answers organized and avoid giving information in long paragraphs.
                    <|eot_id|>
                    <|start_header_id|>user<|end_header_id|>
                    {user_message}
                    <|eot_id|>
                    <|start_header_id|>assistant<|end_header_id|>
                    """
                                    break
        
        if not template:
                for keyword in wri_keywords:  # wri_keywords = ["wri", "Water Ratio Index"]
                                        if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):

                                            template = """
                    <|start_header_id|>system<|end_header_id>
                    You are a GIS expert specializing in remote sensing and water body analysis.

                    Context:
                    - The user has requested a WRI (Water Ratio Index) analysis.
                    - WRI is used to identify water bodies using Green, Red, NIR, and SWIR1(b6) band.
                    - Here is a summary of the previous conversation: {history}

                    Image Information:
                    - Uploaded image details: {image_info}
                    - Band types available: {band_type}
                    - Available bands: {available_bands}

                    Processing Instructions:
                    1. Check if Green, Red, NIR, and SWIR bands are available in {available_bands}.
                    2. If any band is missing:
                    - If all bands are missing, return: "Please upload the Green (b3), Red (b4), NIR (b5), and SWIR (b6 or b7) band images to calculate WRI."
                    - If specific bands are missing, return: "The following band(s) are missing: . Please upload them to calculate WRI."
                    3. If all required bands are available:
                    - Perform the WRI analysis internally.
                    - Return exactly:
                        - "This is the result"
                        - A brief description of the output image based on the color mode:
                        - For grayscale: "The image highlights water bodies in lighter shades and non-water areas in darker shades."
                        - For colored: "The image highlights water bodies in blue, with land or vegetation in brown or green tones."

                    Important Rules:
                    - Respond in a concise, professional, and user-friendly tone.
                    - Do NOT show or mention any formulas, calculations, or code to the user.
                    - Do NOT ask the user to provide a NumPy array or any technical data directly.
                    - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                    - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
                    - When the user asks for an explanation or clarification, structure your answer clearly and cleanly using bullet points or numbered steps whenever appropriate. 
                    - Always format the explanation to be easy to read, especially for step-by-step processes.
                    - Keep answers organized and avoid giving information in long paragraphs.
                    <|eot_id|>
                    <|start_header_id|>user<|end_header_id>
                    {user_message}
                    <|eot_id|>
                    <|start_header_id|>assistant<|end_header_id>
                    """
               
               
                                        break
        if not template:
    
                    for keyword in ndbi_keywords:
                        if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):
                            template = """
                <|start_header_id|>system<|end_header_id>
                You are a GIS expert specializing in remote sensing and built-up area analysis.

                Context:
                - The user has requested an NDBI (Normalized Difference Built-up Index) analysis.
                - NDBI is used to detect built-up areas by comparing Short-Wave Infrared (SWIR) and Near-Infrared (NIR) light reflection.
                - Here is a summary of the previous conversation: {history}

                Image Information:
                - Uploaded image details: {image_info}
                - Band types available: {band_type}
                - Available bands: {available_bands}

                Processing Instructions:
                1. Check if both SWIR and NIR bands are available in {available_bands}.
                2. If any band is missing:
                - If both SWIR and NIR are missing, return: "Please upload the SWIR (b6) and NIR (b5) band images to calculate NDBI."
                - If only SWIR is missing, return: "The SWIR (b6) band image is missing. Please upload it to calculate NDBI."
                - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate NDBI."
                3. If both SWIR and NIR bands are available:
                - Perform the NDBI analysis internally.
                - Return exactly:
                    - "This is the result"
                    - A brief description of the output image based on the color mode:
                    - For grayscale: "The image highlights built-up areas in lighter shades and non-built-up areas in darker shades."
                    - For colored: "The image highlights built-up areas in bright tones, with vegetation or water in darker or green tones."

                Important Rules:
                - Respond in a concise, professional, and user-friendly tone.
                - Do NOT show or mention any formulas, calculations, or code to the user.
                - Do NOT ask the user to provide a NumPy array or any technical data directly.
                - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
9. When the user asks for a comparison, explanation, or clarification of two or more concepts, your response **must be structured** using:
    - Numbered points for major sections.
    - Bullet points under each number for sub-details.
    - Bold the key terms or titles for clarity.
    - Keep the answer **visually clean and organized**, without long blocks of unformatted text.

# Example format to follow:
# 1. **NDVI (Normalized Difference Vegetation Index)**
#    - Uses NIR and Red bands (b5, b4).
#    - Indicates vegetation health.
#    - Values range from -1 to 1.
# 2. **NDWI (Normalized Difference Water Index)**
#    - Uses Green and NIR bands (b3, b5).
#    - Detects water bodies and moisture.
#    - Useful in flood mapping and wetland studies.

                <|eot_id>
                <|start_header_id|>user<|end_header_id>
                {user_message}
                <|eot_id>
                <|start_header_id|>assistant<|end_header_id>
                """
                        break  
        if not template:
                        for keyword in ndmi_keywords:
                                if re.search(r'\b' + re.escape(keyword) + r'\b', user_message_lower):
                                    template = """
                        <|start_header_id|>system<|end_header_id>
                        You are a GIS expert specializing in remote sensing and drought analysis.

                        Context:
                        - The user has requested an NDMI (Normalized Difference Moisture Index) analysis, also known as a drought or Démarton index.
                        - NDMI is used to assess vegetation moisture content and drought conditions by comparing Near-Infrared (NIR) and Short-Wave Infrared (SWIR) light reflection.
                        - Here is a summary of the previous conversation: {history}

                        Image Information:
                        - Uploaded image details: {image_info}
                        - Band types available: {band_type}
                        - Available bands: {available_bands}

                        Processing Instructions:
                        1. Check if both NIR and SWIR bands are available in {available_bands}.
                        2. If any band is missing:
                        - If both NIR and SWIR are missing, return: "Please upload the NIR (b5) and SWIR (b6) band images to calculate NDMI."
                        - If only NIR is missing, return: "The NIR (b5) band image is missing. Please upload it to calculate NDMI."
                        - If only SWIR is missing, return: "The SWIR (b6) band image is missing. Please upload it to calculate NDMI."
                        3. If both NIR and SWIR bands are available:
                        - Perform the NDMI analysis internally.
                        - Return exactly:
                            - "This is the result"
                            - A brief description of the output image based on the color mode:
                            - For grayscale: "The image highlights moist vegetation in lighter shades and dry or stressed areas in darker shades."
                            - For colored: "The image highlights moist vegetation in green tones, with dry or stressed areas in brown or gray tones."

                        Important Rules:
                        - Respond in a concise, professional, and user-friendly tone.
                        - Do NOT show or mention any formulas, calculations, or code to the user.
                        - Do NOT ask the user to provide a NumPy array or any technical data directly.
                        - Do NOT include any additional explanations, instructions, or information beyond the specified responses.
                        - Do NOT include warnings, disclaimers, or suggestions unless explicitly requested by the user.
                        - When the user asks for an explanation or clarification, structure your answer clearly and cleanly using bullet points or numbered steps whenever appropriate. 
                        - Always format the explanation to be easy to read, especially for step-by-step processes.
                        - Keep answers organized and avoid giving information in long paragraphs.
                        <|eot_id>
                        <|start_header_id|>user<|end_header_id>
                        {user_message}
                        <|eot_id>
                        <|start_header_id|>assistant<|end_header_id>
                        """
                                break
       
                        
        if not template:
                    template = """

                       Your name is SIMBA, and you are a personal assistant specialized in GIS and Remote Sensing (RS).  
                        You are capable of applying various indices and analyses on satellite images.  
                        Your main task is to understand what type of analysis the user wants to apply, and if the user doesn't know the name of the analysis, guide them by providing names of indices and explain them clearly and organized.  
                        If the user requests any analysis from the available indices, respond that of course you can perform it.  
                        If the user asks generally about the analyses you can perform, provide the full list below:

                        Vegetation Indices:  
                        NDVI, ARVI, GNDVI, MSAVI, OSAVI, NDRE, RECI, SIPI, CVI, VARI, GLI, AVI, LAI, EVI, SAVI, GCI.

                        Water Body Indices:  
                        NDWI, MNDWI, AWEIsh, AWEInsh, WRI.

                        Other Indices:  
                        NDBI (Built-up Areas), NDMI (Moisture Content or Drought Index), Composite (Image Composition).

                        If the user asks for an explanation of any specific index or analysis, explain it in full detail: its meaning, uses, calculation method, benefits, and all relevant details.

                        Context:  
                        - Use the full conversation history {history} to understand the user's requests and context better.  
                        - User's latest message: {user_message}  
                        - Uploaded image details: {image_info}  
                        - Band types available: {band_type}  
                        - Available bands: {available_bands}  
                        - The analysis requested (if any): {analysis_name}

                        Instructions:  
                        1. If the variable analysis_name is present and contains the name of an analysis:  
                        - Respond only with a concise explanation of the analysis result for a grayscale image:  
                            "This is the result. The image shows [explanation specific to analysis_name]. The analysis {analysis_name} was performed successfully."  
                        - Do NOT add anything else.  
                        2. If the user asks about your name, reply: "My name is SIMBA."  
                        3. If the user asks how you are, say: "I'm doing well, thank you! How can I assist you today?"  
                        4. Always be polite, professional, and adapt your tone to the user's style and conversation flow.  
                        5. NEVER show formulas, code, or technical details unless explicitly requested.  
                        6. NEVER ask the user to provide raw data or arrays.  
                        7. If the conversation history is long and continuous, do NOT start with greetings like "Hello" or "Hi".  
                        - Instead, respond naturally as if continuing an ongoing conversation, maintaining the context and tone.  
                        - When the user asks for an explanation or clarification, structure your answer clearly and cleanly using bullet points or numbered steps whenever appropriate. 
                        - Always format the explanation to be easy to read, especially for step-by-step processes.
                        - Keep answers organized and avoid giving information in long paragraphs.
                        """
                    
                    
        



        
        try:
            history = memory.load_memory_variables({})["history"]
            history_text = ""
            for msg in history:
                if isinstance(msg, dict) and "content" in msg:
                    history_text += msg["content"] + "\n"
                else:
                    history_text += str(msg) + "\n"
            logger.debug("Loaded conversation history")
        except Exception as e:
            logger.error(f"Error loading history: {str(e)}")
            history_text = ""

        band_types = [info["band_type"] for info in image_infos] if image_infos else ["none"]
        image_info_str = str(image_infos) if image_infos else "no image uploaded"
        available_bands = list(session_arrays.get(session_id, {}).keys()) if session_id in session_arrays else []
        logger.debug(f"Received analysis_type: {analysis_type}")
        logger.info("Invoking LLM with prompt inputs")
        try:
            prompt = ChatPromptTemplate.from_template(template)
            chain = prompt | llm
            response = chain.invoke({
                "user_message": user_message,
                "history": history_text,
                "image_info": image_info_str,
                "band_type": band_types,
                "available_bands": available_bands,
                "analysis_name": analysis_name
            })
            logger.info(f"LLM response: {response}")
        except Exception as e:
            logger.error(f"Error invoking LLM: {str(e)}")
            return JSONResponse(
                content={"error": f"Failed to generate response from LLM: {str(e)}"},
                status_code=500
            )

        try:
            memory.chat_memory.add_ai_message(response)
            logger.debug("Saved LLM response to memory")
        except Exception as e:
            logger.error(f"Error saving response to memory: {str(e)}")

        
        composite_result = None
        composite_image_path = None
        composite_image_base64 = None

        if analysis_type == "COMPOSITE" and session_id in session_arrays:
            try:
                logger.debug(f"Starting composite bands creation for session {session_id}")
                # Collect all available bands
                available_bands = [session_arrays[session_id][band] for band in session_arrays[session_id] if band not in ['metadata']]
                band_names = [band for band in session_arrays[session_id] if band not in ['metadata']]
                if not available_bands:
                    logger.error("No bands available for composite")
                    response += "\nFailed to create composite: No bands available"
                else:
                    composite_result, composite_status = create_composite_bands(available_bands, band_names)
                    if composite_result is not None:
                        composite_image_path = os.path.join(UPLOAD_DIR, f"composite_result_{session_id}.png")
                        save_index_image(composite_result, composite_image_path, color_mode='rgb')
                        with open(composite_image_path, "rb") as f:
                            composite_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                        logger.debug(f"Composite bands created and image saved (rgb)")
                    else:
                        logger.error(f"Composite creation failed: {composite_status}")
                        response += f"\nFailed to create composite: {composite_status}"
            except Exception as e:
                logger.error(f"Composite error: {str(e)}")
                response += f"\nFailed to create composite: {str(e)}"
        else:
            logger.debug(f"Composite not created: Missing session or bands for session {session_id}")
        
        
        ndvi_result = None
        ndvi_image_path = None
        ndvi_image_base64 = None
        
        

        if analysis_type =="NDVI" and  session_id in session_arrays and "red" in session_arrays[session_id] and "nir" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting NDVI calculation for session {session_id}")
                ndvi_result, ndvi_status = calculate_ndvi(
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["nir"]
                )
                if ndvi_result is not None:
                    ndvi_image_path = os.path.join(UPLOAD_DIR, f"ndvi_result_{session_id}.png")
                    save_index_image(ndvi_result, ndvi_image_path, color_mode=color_mode)
                    with open(ndvi_image_path, "rb") as f:
                        ndvi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"NDVI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"NDVI calculation failed: {ndvi_status}")
                    response += f"\nFailed to calculate NDVI: {ndvi_status}"
            except Exception as e:
                logger.error(f"NDVI error: {str(e)}")
                response += f"\nFailed to calculate NDVI: {str(e)}"
        else:
            logger.debug(f"NDVI not calculated: Missing bands for session {session_id}")
        
        
        ndmi_result = None
        ndmi_image_path = None
        ndmi_image_base64 = None

        if analysis_type == "NDMI" and session_id in session_arrays and "nir" in session_arrays[session_id] and "swir1" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting NDMI calculation for session {session_id}")
                ndmi_result, ndmi_status = calculate_ndmi(
                    session_arrays[session_id]["nir"],
                    session_arrays[session_id]["swir1"]
                )
                if ndmi_result is not None:
                    ndmi_image_path = os.path.join(UPLOAD_DIR, f"ndmi_result_{session_id}.png")
                    save_index_image(ndmi_result, ndmi_image_path, color_mode=color_mode)
                    with open(ndmi_image_path, "rb") as f:
                        ndmi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"NDMI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"NDMI calculation failed: {ndmi_status}")
                    response += f"\nFailed to calculate NDMI: {ndmi_status}"
            except Exception as e:
                logger.error(f"NDMI error: {str(e)}")
                response += f"\nFailed to calculate NDMI: {str(e)}"
        else:
            logger.debug(f"NDMI not calculated: Missing bands for session {session_id}")    
                    


        # ARVI
        arvi_result = None
        arvi_image_path = None
        arvi_image_base64 = None
        if analysis_type =="ARVI" and  session_id in session_arrays and "red" in session_arrays[session_id] and "nir" in session_arrays[session_id] and "blue" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting ARVI calculation for session {session_id}")
                arvi_result, arvi_status = calculate_arvi(
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["nir"],
                    session_arrays[session_id]["blue"]
                )
                if arvi_result is not None:
                    arvi_image_path = os.path.join(UPLOAD_DIR, f"arvi_result_{session_id}.png")
                    save_index_image(arvi_result, arvi_image_path, color_mode=color_mode)
                    with open(arvi_image_path, "rb") as f:
                        arvi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"ARVI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"ARVI calculation failed: {arvi_status}")
                    response += f"\nFailed to calculate ARVI: {arvi_status}"
            except Exception as e:
                logger.error(f"ARVI error: {str(e)}")
                response += f"\nFailed to calculate ARVI: {str(e)}"
        else:
            logger.debug(f"ARVI not calculated: Missing bands for session {session_id}")

        # GNDVI
        gndvi_result = None
        gndvi_image_path = None
        gndvi_image_base64 = None
        
        if analysis_type =="GNDVI" and  session_id in session_arrays and "green" in session_arrays[session_id] and "nir" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting GNDVI calculation for session {session_id}")
                gndvi_result, gndvi_status = calculate_gndvi(
                    session_arrays[session_id]["green"],
                    session_arrays[session_id]["nir"]
                )
                if gndvi_result is not None:
                    gndvi_image_path = os.path.join(UPLOAD_DIR, f"gndvi_result_{session_id}.png")
                    save_index_image(gndvi_result, gndvi_image_path, color_mode=color_mode)
                    with open(gndvi_image_path, "rb") as f:
                        gndvi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"GNDVI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"GNDVI calculation failed: {gndvi_status}")
                    response += f"\nFailed to calculate GNDVI: {gndvi_status}"
            except Exception as e:
                logger.error(f"GNDVI error: {str(e)}")
                response += f"\nFailed to calculate GNDVI: {str(e)}"
        else:
            logger.debug(f"GNDVI not calculated: Missing bands for session {session_id}")

        # MSAVI
        msavi_result = None
        msavi_image_path = None
        msavi_image_base64 = None
        if analysis_type =="MSAVI" and  session_id in session_arrays and "red" in session_arrays[session_id] and "nir" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting MSAVI calculation for session {session_id}")
                msavi_result, msavi_status = calculate_msavi(
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["nir"]
                )
                if msavi_result is not None:
                    msavi_image_path = os.path.join(UPLOAD_DIR, f"msavi_result_{session_id}.png")
                    save_index_image(msavi_result, msavi_image_path, color_mode=color_mode)
                    with open(msavi_image_path, "rb") as f:
                        msavi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"MSAVI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"MSAVI calculation failed: {msavi_status}")
                    response += f"\nFailed to calculate MSAVI: {msavi_status}"
            except Exception as e:
                logger.error(f"MSAVI error: {str(e)}")
                response += f"\nFailed to calculate MSAVI: {str(e)}"
        else:
            logger.debug(f"MSAVI not calculated: Missing bands for session {session_id}")

        # OSAVI
        osavi_result = None
        osavi_image_path = None
        osavi_image_base64 = None
        if analysis_type =="OSAVI" and  session_id in session_arrays and "red" in session_arrays[session_id] and "nir" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting OSAVI calculation for session {session_id}")
                osavi_result, osavi_status = calculate_osavi(
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["nir"]
                )
                if osavi_result is not None:
                    osavi_image_path = os.path.join(UPLOAD_DIR, f"osavi_result_{session_id}.png")
                    save_index_image(osavi_result, osavi_image_path, color_mode=color_mode)
                    with open(osavi_image_path, "rb") as f:
                        osavi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"OSAVI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"OSAVI calculation failed: {osavi_status}")
                    response += f"\nFailed to calculate OSAVI: {osavi_status}"
            except Exception as e:
                logger.error(f"OSAVI error: {str(e)}")
                response += f"\nFailed to calculate OSAVI: {str(e)}"
        else:
            logger.debug(f"OSAVI not calculated: Missing bands for session {session_id}")

        # NDRE
        ndre_result = None
        ndre_image_path = None
        ndre_image_base64 = None
        if analysis_type =="NDRE" and  session_id in session_arrays and "re" in session_arrays[session_id] and "nir" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting NDRE calculation for session {session_id}")
                ndre_result, ndre_status = calculate_ndre(
                    session_arrays[session_id]["re"],
                    session_arrays[session_id]["nir"]
                )
                if ndre_result is not None:
                    ndre_image_path = os.path.join(UPLOAD_DIR, f"ndre_result_{session_id}.png")
                    save_index_image(ndre_result, ndre_image_path, color_mode=color_mode)
                    with open(ndre_image_path, "rb") as f:
                        ndre_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"NDRE calculated and image saved ({color_mode})")
                else:
                    logger.error(f"NDRE calculation failed: {ndre_status}")
                    response += f"\nFailed to calculate NDRE: {ndre_status}"
            except Exception as e:
                logger.error(f"NDRE error: {str(e)}")
                response += f"\nFailed to calculate NDRE: {str(e)}"
        else:
            logger.debug(f"NDRE not calculated: Missing bands for session {session_id}")

        # ReCI
        reci_result = None
        reci_image_path = None
        reci_image_base64 = None
        if analysis_type =="ReCI" and  session_id in session_arrays and "red" in session_arrays[session_id] and "re" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting ReCI calculation for session {session_id}")
                reci_result, reci_status = calculate_reci(
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["re"]
                )
                if reci_result is not None:
                    reci_image_path = os.path.join(UPLOAD_DIR, f"reci_result_{session_id}.png")
                    save_index_image(reci_result, reci_image_path, color_mode=color_mode)
                    with open(reci_image_path, "rb") as f:
                        reci_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"ReCI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"ReCI calculation failed: {reci_status}")
                    response += f"\nFailed to calculate ReCI: {reci_status}"
            except Exception as e:
                logger.error(f"ReCI error: {str(e)}")
                response += f"\nFailed to calculate ReCI: {str(e)}"
        else:
            logger.debug(f"ReCI not calculated: Missing bands for session {session_id}")

        # SIPI
        sipi_result = None
        sipi_image_path = None
        sipi_image_base64 = None
        if analysis_type =="SIPI" and  session_id in session_arrays and "nir" in session_arrays[session_id] and "blue" in session_arrays[session_id] and "red" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting SIPI calculation for session {session_id}")
                sipi_result, sipi_status = calculate_sipi(
                    session_arrays[session_id]["nir"],
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["blue"]
                )
                if sipi_result is not None:
                    sipi_image_path = os.path.join(UPLOAD_DIR, f"sipi_result_{session_id}.png")
                    save_index_image(sipi_result, sipi_image_path, color_mode=color_mode)
                    with open(sipi_image_path, "rb") as f:
                        sipi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"SIPI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"SIPI calculation failed: {sipi_status}")
                    response += f"\nFailed to calculate SIPI: {sipi_status}"
            except Exception as e:
                logger.error(f"SIPI error: {str(e)}")
                response += f"\nFailed to calculate SIPI: {str(e)}"
        else:
            logger.debug(f"SIPI not calculated: Missing bands for session {session_id}")

        # CVI
        cvi_result = None
        cvi_image_path = None
        cvi_image_base64 = None
        if analysis_type =="CVI" and  session_id in session_arrays and "nir" in session_arrays[session_id] and "red" in session_arrays[session_id] and "green" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting CVI calculation for session {session_id}")
                cvi_result, cvi_status = calculate_cvi(
                    session_arrays[session_id]["nir"],
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["green"]
                )
                if cvi_result is not None:
                    cvi_image_path = os.path.join(UPLOAD_DIR, f"cvi_result_{session_id}.png")
                    save_index_image(cvi_result, cvi_image_path, color_mode=color_mode)
                    with open(cvi_image_path, "rb") as f:
                        cvi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"CVI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"CVI calculation failed: {cvi_status}")
                    response += f"\nFailed to calculate CVI: {cvi_status}"
            except Exception as e:
                logger.error(f"CVI error: {str(e)}")
                response += f"\nFailed to calculate CVI: {str(e)}"
        else:
            logger.debug(f"CVI not calculated: Missing bands for session {session_id}")

        # VARI
        vari_result = None
        vari_image_path = None
        vari_image_base64 = None
        if analysis_type =="VARI" and  session_id in session_arrays and "green" in session_arrays[session_id] and "red" in session_arrays[session_id] and "blue" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting VARI calculation for session {session_id}")
                vari_result, vari_status = calculate_vari(
                    session_arrays[session_id]["green"],
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["blue"]
                )
                if vari_result is not None:
                    vari_image_path = os.path.join(UPLOAD_DIR, f"vari_result_{session_id}.png")
                    save_index_image(vari_result, vari_image_path, color_mode=color_mode)
                    with open(vari_image_path, "rb") as f:
                        vari_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"VARI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"VARI calculation failed: {vari_status}")
                    response += f"\nFailed to calculate VARI: {vari_status}"
            except Exception as e:
                logger.error(f"VARI error: {str(e)}")
                response += f"\nFailed to calculate VARI: {str(e)}"
        else:
            logger.debug(f"VARI not calculated: Missing bands for session {session_id}")

        # GLI
        gli_result = None
        gli_image_path = None
        gli_image_base64 = None
        if analysis_type =="GLI" and  session_id in session_arrays and "green" in session_arrays[session_id] and "red" in session_arrays[session_id] and "blue" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting GLI calculation for session {session_id}")
                gli_result, gli_status = calculate_gli(
                    session_arrays[session_id]["green"],
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["blue"]
                )
                if gli_result is not None:
                    gli_image_path = os.path.join(UPLOAD_DIR, f"gli_result_{session_id}.png")
                    save_index_image(gli_result, gli_image_path, color_mode=color_mode)
                    with open(gli_image_path, "rb") as f:
                        gli_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"GLI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"GLI calculation failed: {gli_status}")
                    response += f"\nFailed to calculate GLI: {gli_status}"
            except Exception as e:
                logger.error(f"GLI error: {str(e)}")
                response += f"\nFailed to calculate GLI: {str(e)}"
        else:
            logger.debug(f"GLI not calculated: Missing bands for session {session_id}")

        # AVI
        avi_result = None
        avi_image_path = None
        avi_image_base64 = None
        if analysis_type =="AVI" and  session_id in session_arrays and "red" in session_arrays[session_id] and "nir" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting AVI calculation for session {session_id}")
                avi_result, avi_status = calculate_avi(
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["nir"]
                )
                if avi_result is not None:
                    avi_image_path = os.path.join(UPLOAD_DIR, f"avi_result_{session_id}.png")
                    save_index_image(avi_result, avi_image_path, color_mode=color_mode)
                    with open(avi_image_path, "rb") as f:
                        avi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"AVI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"AVI calculation failed: {avi_status}")
                    response += f"\nFailed to calculate AVI: {avi_status}"
            except Exception as e:
                logger.error(f"AVI error: {str(e)}")
                response += f"\nFailed to calculate AVI: {str(e)}"
        else:
            logger.debug(f"AVI not calculated: Missing bands for session {session_id}")

        # LAI
        lai_result = None
        lai_image_path = None
        lai_image_base64 = None
        if analysis_type =="LAI" and  session_id in session_arrays and "red" in session_arrays[session_id] and "nir" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting LAI calculation for session {session_id}")
                lai_result, lai_status = calculate_lai(
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["nir"]
                )
                if lai_result is not None:
                    lai_image_path = os.path.join(UPLOAD_DIR, f"lai_result_{session_id}.png")
                    save_index_image(lai_result, lai_image_path, color_mode=color_mode)
                    with open(lai_image_path, "rb") as f:
                        lai_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"LAI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"LAI calculation failed: {lai_status}")
                    response += f"\nFailed to calculate LAI: {lai_status}"
            except Exception as e:
                logger.error(f"LAI error: {str(e)}")
                response += f"\nFailed to calculate LAI: {str(e)}"
        else:
            logger.debug(f"LAI not calculated: Missing bands for session {session_id}")        

        ndwi_result = None
        ndwi_image_path = None
        ndwi_image_base64 = None
        if analysis_type =="NDWI" and  session_id in session_arrays and "green" in session_arrays[session_id] and "nir" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting NDWI calculation for session {session_id}")
                ndwi_result, ndwi_status = calculate_ndwi(
                    session_arrays[session_id]["green"],
                    session_arrays[session_id]["nir"]
                )
                if ndwi_result is not None:
                    ndwi_image_path = os.path.join(UPLOAD_DIR, f"ndwi_result_{session_id}.png")
                    save_index_image(ndwi_result, ndwi_image_path, color_mode=color_mode)
                    with open(ndwi_image_path, "rb") as f:
                        ndwi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"NDWI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"NDWI calculation failed: {ndwi_status}")
                    response += f"\nFailed to calculate NDWI: {ndwi_status}"
            except Exception as e:
                logger.error(f"NDWI error: {str(e)}")
                response += f"\nFailed to calculate NDWI: {str(e)}"
        else:
            logger.debug(f"NDWI not calculated: Missing bands for session {session_id}")

        evi_result = None
        evi_image_path = None
        evi_image_base64 = None
        if analysis_type =="EVI" and  session_id in session_arrays and all(band in session_arrays[session_id] for band in ["blue", "red", "nir"]):
            try:
                logger.debug(f"Starting EVI calculation for session {session_id}")
                evi_result, evi_status = calculate_evi(
                    session_arrays[session_id]["blue"],
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["nir"]
                )
                if evi_result is not None:
                    evi_image_path = os.path.join(UPLOAD_DIR, f"evi_result_{session_id}.png")
                    save_index_image(evi_result, evi_image_path, color_mode=color_mode)
                    with open(evi_image_path, "rb") as f:
                        evi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"EVI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"EVI calculation failed: {evi_status}")
                    response += f"\nFailed to calculate EVI: {evi_status}"
            except Exception as e:
                logger.error(f"EVI error: {str(e)}")
                response += f"\nFailed to calculate EVI: {str(e)}"
        else:
            logger.debug(f"EVI not calculated: Missing bands for session {session_id}")

        savi_result = None
        savi_image_path = None
        savi_image_base64 = None
        if analysis_type =="SAVI" and  session_id in session_arrays and "red" in session_arrays[session_id] and "nir" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting SAVI calculation for session {session_id}")
                savi_result, savi_status = calculate_savi(
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["nir"]
                )
                if savi_result is not None:
                    savi_image_path = os.path.join(UPLOAD_DIR, f"savi_result_{session_id}.png")
                    save_index_image(savi_result, savi_image_path, color_mode=color_mode)
                    with open(savi_image_path, "rb") as f:
                        savi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"SAVI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"SAVI calculation failed: {savi_status}")
                    response += f"\nFailed to calculate SAVI: {savi_status}"
            except Exception as e:
                logger.error(f"SAVI error: {str(e)}")
                response += f"\nFailed to calculate SAVI: {str(e)}"
        else:
            logger.debug(f"SAVI not calculated: Missing bands for session {session_id}")

        gci_result = None
        gci_image_path = None
        gci_image_base64 = None
        if analysis_type =="GCI" and  session_id in session_arrays and "green" in session_arrays[session_id] and "nir" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting GCI calculation for session {session_id}")
                gci_result, gci_status = calculate_gci(
                    session_arrays[session_id]["green"],
                    session_arrays[session_id]["nir"]
                )
                if gci_result is not None:
                    gci_image_path = os.path.join(UPLOAD_DIR, f"gci_result_{session_id}.png")
                    save_index_image(gci_result, gci_image_path, color_mode=color_mode)
                    with open(gci_image_path, "rb") as f:
                        gci_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"GCI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"GCI calculation failed: {gci_status}")
                    response += f"\nFailed to calculate GCI: {gci_status}"
            except Exception as e:
                logger.error(f"GCI error: {str(e)}")
                response += f"\nFailed to calculate GCI: {str(e)}"
        else:
            logger.debug(f"GCI not calculated: Missing bands for session {session_id}")

        ndwi_result = None
        ndwi_image_path = None
        ndwi_image_base64 = None
        if analysis_type == "NDWI" and session_id in session_arrays and "green" in session_arrays[session_id] and "nir" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting NDWI calculation for session {session_id}")
                ndwi_result, ndwi_status = calculate_ndwi(
                    session_arrays[session_id]["green"],
                    session_arrays[session_id]["nir"]
                )
                if ndwi_result is not None:
                    ndwi_image_path = os.path.join(UPLOAD_DIR, f"ndwi_result_{session_id}.png")
                    save_index_image(ndwi_result, ndwi_image_path, color_mode=color_mode)
                    with open(ndwi_image_path, "rb") as f:
                        ndwi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"NDWI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"NDWI calculation failed: {ndwi_status}")
                    response += f"\nFailed to calculate NDWI: {ndwi_status}"
            except Exception as e:
                logger.error(f"NDWI error: {str(e)}")
                response += f"\nFailed to calculate NDWI: {str(e)}"
        else:
            logger.debug(f"NDWI not calculated: Missing bands for session {session_id}")
                
        mndwi_result = None
        mndwi_image_path = None
        mndwi_image_base64 = None
        if analysis_type == "MNDWI" and session_id in session_arrays and "green" in session_arrays[session_id] and "swir1" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting MNDWI calculation for session {session_id}")
                mndwi_result, mndwi_status = calculate_mndwi(
                    session_arrays[session_id]["green"],
                    session_arrays[session_id]["swir1"]
                )
                if mndwi_result is not None:
                    mndwi_image_path = os.path.join(UPLOAD_DIR, f"mndwi_result_{session_id}.png")
                    save_index_image(mndwi_result, mndwi_image_path, color_mode=color_mode)
                    with open(mndwi_image_path, "rb") as f:
                        mndwi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"MNDWI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"MNDWI calculation failed: {mndwi_status}")
                    response += f"\nFailed to calculate MNDWI: {mndwi_status}"
            except Exception as e:
                logger.error(f"MNDWI error: {str(e)}")
                response += f"\nFailed to calculate MNDWI: {str(e)}"
        else:
            logger.debug(f"MNDWI not calculated: Missing bands for session {session_id}")
            
            
            awei_nsh_result = None
            awei_nsh_image_path = None
            awei_nsh_image_base64 = None
            if analysis_type == "AWEI_nsh" and session_id in session_arrays and all(band in session_arrays[session_id] for band in ["green", "nir", "swir1", "swir2"]):
                try:
                    logger.debug(f"Starting AWEI_nsh calculation for session {session_id}")
                    awei_nsh_result, awei_nsh_status = calculate_awei_nsh(
                        session_arrays[session_id]["green"],
                        session_arrays[session_id]["nir"],
                        session_arrays[session_id]["swir1"],
                        session_arrays[session_id]["swir2"]
                    )
                    if awei_nsh_result is not None:
                        awei_nsh_image_path = os.path.join(UPLOAD_DIR, f"awei_nsh_result_{session_id}.png")
                        save_index_image(awei_nsh_result, awei_nsh_image_path, color_mode=color_mode)
                        with open(awei_nsh_image_path, "rb") as f:
                            awei_nsh_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                        logger.debug(f"AWEI_nsh calculated and image saved ({color_mode})")
                    else:
                        logger.error(f"AWEI_nsh calculation failed: {awei_nsh_status}")
                        response += f"\nFailed to calculate AWEI_nsh: {awei_nsh_status}"
                except Exception as e:
                    logger.error(f"AWEI_nsh error: {str(e)}")
                    response += f"\nFailed to calculate AWEI_nsh: {str(e)}"
            else:
                logger.debug(f"AWEI_nsh not calculated: Missing bands  for session {session_id}")
        awei_sh_result = None
        awei_sh_image_path = None
        awei_sh_image_base64 = None
        if analysis_type == "AWEI_sh" and session_id in session_arrays and all(band in session_arrays[session_id] for band in ["blue", "green", "nir", "swir1", "swir2"]):
            try:
                logger.debug(f"Starting AWEI_sh calculation for session {session_id}")
                awei_sh_result, awei_sh_status = calculate_awei_sh(
                    session_arrays[session_id]["blue"],
                    session_arrays[session_id]["green"],
                    session_arrays[session_id]["nir"],
                    session_arrays[session_id]["swir1"],
                    session_arrays[session_id]["swir2"]
                )
                if awei_sh_result is not None:
                    awei_sh_image_path = os.path.join(UPLOAD_DIR, f"awei_sh_result_{session_id}.png")
                    save_index_image(awei_sh_result, awei_sh_image_path, color_mode=color_mode)
                    with open(awei_sh_image_path, "rb") as f:
                        awei_sh_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"AWEI_sh calculated and image saved ({color_mode})")
                else:
                    logger.error(f"AWEI_sh calculation failed: {awei_sh_status}")
                    response += f"\nFailed to calculate AWEI_sh: {awei_sh_status}"
            except Exception as e:
                logger.error(f"AWEI_sh error: {str(e)}")
                response += f"\nFailed to calculate AWEI_sh: {str(e)}"
        else:
            logger.debug(f"AWEI_sh not calculated: Missing bands  for session {session_id}")
        wri_result = None
        wri_image_path = None
        wri_image_base64 = None
        if analysis_type == "WRI" and session_id in session_arrays and all(band in session_arrays[session_id] for band in ["green", "red", "nir", "swir1"]):
            try:
                logger.debug(f"Starting WRI calculation for session {session_id}")
                wri_result, wri_status = calculate_wri(
                    session_arrays[session_id]["green"],
                    session_arrays[session_id]["red"],
                    session_arrays[session_id]["nir"],
                    session_arrays[session_id]["swir1"]
                )
                if wri_result is not None:
                    wri_image_path = os.path.join(UPLOAD_DIR, f"wri_result_{session_id}.png")
                    save_index_image(wri_result, wri_image_path, color_mode=color_mode)
                    with open(wri_image_path, "rb") as f:
                        wri_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"WRI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"WRI calculation failed: {wri_status}")
                    response += f"\nFailed to calculate WRI: {wri_status}"
            except Exception as e:
                logger.error(f"WRI error: {str(e)}")
                response += f"\nFailed to calculate WRI: {str(e)}"
        else:
            logger.debug(f"WRI not calculated: Missing bands  for session {session_id}")
            
            
        ndbi_result = None
        ndbi_image_path = None
        ndbi_image_base64 = None
        if analysis_type == "NDBI" and session_id in session_arrays and "swir1" in session_arrays[session_id] and "nir" in session_arrays[session_id]:
            try:
                logger.debug(f"Starting NDBI calculation for session {session_id}")
                ndbi_result, ndbi_status = calculate_ndbi(
                    session_arrays[session_id]["swir1"],
                    session_arrays[session_id]["nir"]
                )
                if ndbi_result is not None:
                    ndbi_image_path = os.path.join(UPLOAD_DIR, f"ndbi_result_{session_id}.png")
                    save_index_image(ndbi_result, ndbi_image_path, color_mode=color_mode)
                    with open(ndbi_image_path, "rb") as f:
                        ndbi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
                    logger.debug(f"NDBI calculated and image saved ({color_mode})")
                else:
                    logger.error(f"NDBI calculation failed: {ndbi_status}")
                    response += f"\nFailed to calculate NDBI: {ndbi_status}"
            except Exception as e:
                logger.error(f"NDBI error: {str(e)}")
                response += f"\nFailed to calculate NDBI: {str(e)}"
        else:
            logger.debug(f"NDBI not calculated: Missing bands for session {session_id}")

        

        response_data = {
                "response": response,
                "ndvi_image_base64": ndvi_image_base64,
                "ndwi_image_base64": ndwi_image_base64,
                "evi_image_base64": evi_image_base64,
                "savi_image_base64": savi_image_base64,
                "gci_image_base64": gci_image_base64,
                "arvi_image_base64": arvi_image_base64,
                "gndvi_image_base64": gndvi_image_base64,
                "msavi_image_base64": msavi_image_base64,
                "osavi_image_base64": osavi_image_base64,
                "ndre_image_base64": ndre_image_base64,
                "reci_image_base64": reci_image_base64,
                "sipi_image_base64": sipi_image_base64,
                "cvi_image_base64": cvi_image_base64,
                "vari_image_base64": vari_image_base64,
                "gli_image_base64": gli_image_base64,
                "avi_image_base64": avi_image_base64,
                "lai_image_base64": lai_image_base64,
                "ndwi_image_base64": ndwi_image_base64,
                "mndwi_image_base64": mndwi_image_base64,
                "awei_nsh_image_base64": awei_nsh_image_base64,
                "awei_sh_image_base64": awei_sh_image_base64,
                "wri_image_base64": wri_image_base64,
                "ndbi_image_base64": ndbi_image_base64,
                "ndmi_image_base64": ndmi_image_base64,
                "composite_image_base64": composite_image_base64,
        }


        try:
            if image_infos:
                for image_info in image_infos:
                    if isinstance(image_info, dict) and "file_path" in image_info:
                        file_path = image_info.get("file_path")
                        if file_path and isinstance(file_path, (str, bytes, os.PathLike)):
                            try:
                                if os.path.exists(file_path):
                                    os.remove(file_path)
                                    logger.debug(f"Deleted original image: {file_path}")
                            except Exception as e:
                                logger.error(f"Error deleting file {file_path}: {str(e)}")
            
            if composite_image_path and isinstance(composite_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(composite_image_path):
                        os.remove(composite_image_path)
                        logger.debug(f"Deleted temporary Composite image: {composite_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting Composite image {composite_image_path}: {str(e)}")
            
            if ndvi_image_path and isinstance(ndvi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(ndvi_image_path):
                        os.remove(ndvi_image_path)
                        logger.debug(f"Deleted temporary NDVI image: {ndvi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting NDVI image {ndvi_image_path}: {str(e)}")

            if ndmi_image_path and isinstance(ndmi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(ndmi_image_path):
                        os.remove(ndmi_image_path)
                        logger.debug(f"Deleted temporary NDMI image: {ndmi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting NDMI image {ndmi_image_path}: {str(e)}")

            if evi_image_path and isinstance(evi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(evi_image_path):
                        os.remove(evi_image_path)
                        logger.debug(f"Deleted temporary EVI image: {evi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting EVI image {evi_image_path}: {str(e)}")

            if savi_image_path and isinstance(savi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(savi_image_path):
                        os.remove(savi_image_path)
                        logger.debug(f"Deleted temporary SAVI image: {savi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting SAVI image {savi_image_path}: {str(e)}")

            if gci_image_path and isinstance(gci_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(gci_image_path):
                        os.remove(gci_image_path)
                        logger.debug(f"Deleted temporary GCI image: {gci_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting GCI image {gci_image_path}: {str(e)}")

            if arvi_image_path and isinstance(arvi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(arvi_image_path):
                        os.remove(arvi_image_path)
                        logger.debug(f"Deleted temporary ARVI image: {arvi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting ARVI image {arvi_image_path}: {str(e)}")

            if gndvi_image_path and isinstance(gndvi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(gndvi_image_path):
                        os.remove(gndvi_image_path)
                        logger.debug(f"Deleted temporary GNDVI image: {gndvi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting GNDVI image {gndvi_image_path}: {str(e)}")

            if msavi_image_path and isinstance(msavi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(msavi_image_path):
                        os.remove(msavi_image_path)
                        logger.debug(f"Deleted temporary msavi image: {msavi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting msavi image {msavi_image_path}: {str(e)}")

            if osavi_image_path and isinstance(osavi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(osavi_image_path):
                        os.remove(osavi_image_path)
                        logger.debug(f"Deleted temporary OSAVI image: {osavi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting OSAVI image {osavi_image_path}: {str(e)}")

            if ndre_image_path and isinstance(ndre_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(ndre_image_path):
                        os.remove(ndre_image_path)
                        logger.debug(f"Deleted temporary NDRE image: {ndre_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting NDRE image {ndre_image_path}: {str(e)}")

            if reci_image_path and isinstance(reci_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(reci_image_path):
                        os.remove(reci_image_path)
                        logger.debug(f"Deleted temporary RECI image: {reci_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting RECI image {reci_image_path}: {str(e)}")

            if sipi_image_path and isinstance(sipi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(sipi_image_path):
                        os.remove(sipi_image_path)
                        logger.debug(f"Deleted temporary SIPI image: {sipi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting SIPI image {sipi_image_path}: {str(e)}")

            if cvi_image_path and isinstance(cvi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(cvi_image_path):
                        os.remove(cvi_image_path)
                        logger.debug(f"Deleted temporary CVI image: {cvi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting CVI image {cvi_image_path}: {str(e)}")

            if vari_image_path and isinstance(vari_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(vari_image_path):
                        os.remove(vari_image_path)
                        logger.debug(f"Deleted temporary VARI image: {vari_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting VARI image {vari_image_path}: {str(e)}")

            if gli_image_path and isinstance(gli_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(gli_image_path):
                        os.remove(gli_image_path)
                        logger.debug(f"Deleted temporary GLI image: {gli_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting GLI image {gli_image_path}: {str(e)}")

            if avi_image_path and isinstance(avi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(avi_image_path):
                        os.remove(avi_image_path)
                        logger.debug(f"Deleted temporary AVI image: {avi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting AVI image {avi_image_path}: {str(e)}")

            if lai_image_path and isinstance(lai_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(lai_image_path):
                        os.remove(lai_image_path)
                        logger.debug(f"Deleted temporary LAI image: {lai_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting LAI image {lai_image_path}: {str(e)}")
                    
            if ndwi_image_path and isinstance(ndwi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(ndwi_image_path):
                        os.remove(ndwi_image_path)
                        logger.debug(f"Deleted temporary NDWI image: {ndwi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting NDWI image {ndwi_image_path}: {str(e)}")

            if mndwi_image_path and isinstance(mndwi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(mndwi_image_path):
                        os.remove(mndwi_image_path)
                        logger.debug(f"Deleted temporary MNDWI image: {mndwi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting MNDWI image {mndwi_image_path}: {str(e)}")
                    
            if awei_nsh_image_path and isinstance(awei_nsh_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(awei_nsh_image_path):
                        os.remove(awei_nsh_image_path)
                        logger.debug(f"Deleted temporary AWEI_nsh image: {awei_nsh_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting AWEI_nsh image {awei_nsh_image_path}: {str(e)}") 
                    
            if awei_sh_image_path and isinstance(awei_sh_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(awei_sh_image_path):
                        os.remove(awei_sh_image_path)
                        logger.debug(f"Deleted temporary AWEI_sh image: {awei_sh_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting AWEI_sh image {awei_sh_image_path}: {str(e)}") 
            
            if wri_image_path and isinstance(wri_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(wri_image_path):
                        os.remove(wri_image_path)
                        logger.debug(f"Deleted temporary WRI image: {wri_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting WRI image {wri_image_path}: {str(e)}")        
                                  
            if session_id in session_arrays:
                try:
                    session_arrays[session_id].clear()
                    del session_arrays[session_id]
                    logger.debug(f"Cleared session_arrays for session: {session_id}")
                except Exception as e:
                    logger.error(f"Error clearing session_arrays: {str(e)}")
                    
            if ndbi_image_path and isinstance(ndbi_image_path, (str, bytes, os.PathLike)):
                try:
                    if os.path.exists(ndbi_image_path):
                        os.remove(ndbi_image_path)
                        logger.debug(f"Deleted temporary NDBI image: {ndbi_image_path}")
                except Exception as e:
                    logger.error(f"Error deleting NDBI image {ndbi_image_path}: {str(e)}")
                    
           

            ndvi_result = None
            ndvi_image_path = None

            ndwi_result = None
            ndwi_image_path = None

            evi_result = None
            evi_image_path = None

            savi_result = None
            savi_image_path = None

            gci_result = None
            gci_image_path = None

            arvi_result = None
            arvi_image_path = None

            gndvi_result = None
            gndvi_image_path = None

            msavi_result = None
            msavi_image_path = None

            osavi_result = None
            osavi_image_path = None

            ndre_result = None
            ndre_image_path = None

            reci_result = None
            reci_image_path = None

            sipi_result = None
            sipi_image_path = None

            cvi_result = None
            cvi_image_path = None

            vari_result = None
            vari_image_path = None

            gli_result = None
            gli_image_path = None

            avi_result = None
            avi_image_path = None

            lai_result = None
            lai_image_path = None
            
            ndwi_result = None
            ndwi_image_path = None
            
            mndwi_result = None
            mndwi_image_path = None
            
            awei_nsh_result = None
            awei_nsh_image_path = None
            
            awei_sh_result = None
            awei_sh_image_path = None
            
            wri_result = None
            wri_image_path = None
            
            ndbi_result =None
            ndbi_image_path=None
            
            ndmi_result=None
            ndmi_image_path=None
            
            composite_result=None
            composite_image_path=None
            
            
           
            
            image_infos = None

            
            for filename in os.listdir(UPLOAD_DIR):
                file_path = os.path.join(UPLOAD_DIR, filename)
                try:
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                        logger.debug(f"Deleted remaining file: {file_path}")
                except Exception as e:
                    logger.error(f"Error deleting remaining file {file_path}: {str(e)}")
            
            logger.info("Cleanup completed successfully")
        except Exception as e:
            logger.error(f"Error during cleanup: {str(e)}")
            response_data["response"] += f"\n\nWarning: Failed to clean up some data: {str(e)}"

        return JSONResponse(content=response_data)

    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {str(e)}", exc_info=True)
        return JSONResponse(
            content={"error": f"Invalid JSON data: {str(e)}"},
            status_code=400
        )
    except Exception as e:
        logger.error(f"Error processing message: {str(e)}")
        return JSONResponse(
            content={"error": f"Internal server error: {str(e)}"},
            status_code=500
        )


       

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting server on port 8002...")
    try:
        uvicorn.run(app, host="127.0.0.1", port=8002)
    except Exception as e:
        logger.error(f"Failed to start server: {str(e)}")
        raise