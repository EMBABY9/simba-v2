import os
import io
import base64
import uuid
import rasterio
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from sklearn.cluster import KMeans
from matplotlib import cm # For colormaps
import uvicorn
from fastapi.middleware.cors import CORSMiddleware # Import CORSMiddleware
import jenkspy # Import jenkspy
from fastapi.responses import FileResponse
import zipfile
import tempfile

app = FastAPI()

# Add CORS middleware to allow cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://192.168.1.17:8080",  # أضف هذا السطر
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        "*"  # يمكنك إبقاء هذا للسماح للجميع (أقل أمانًا)
    ],    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"]
)

# Directory to store uploaded and processed images temporarily
# In a real application, consider a more robust storage solution like cloud storage
UPLOAD_FOLDER = 'temp_images'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# In-memory storage for active images during a session.
# This avoids frequent disk I/O and simplifies handling for this example.
# Key: image_id (UUID), Value: dictionary containing 'data' (numpy array), 'profile' (rasterio profile)
image_store = {}

# Colormaps supported by matplotlib for visualization
COLORMAPS = {
    'viridis': cm.viridis,
    'plasma': cm.plasma,
    'inferno': cm.inferno,
    'magma': cm.magma,
    'cividis': cm.cividis,
    'gray': cm.gray,
    'jet': cm.jet,
    # Add more as needed
}

# --- Index Descriptions for Classification Legend ---
INDEX_DESCRIPTIONS = {
    "ndvi": [
        "Very Low Vegetation (e.g., bare soil, water)",
        "Sparse Vegetation",
        "Moderate Vegetation",
        "Dense Vegetation",
        "Very Dense Vegetation"
    ],
    "evi": [
        "Very Low Vegetation",
        "Low Vegetation",
        "Moderate Vegetation",
        "High Vegetation",
        "Very High Vegetation"
    ],
    "savi": [
        "Very Low Vegetation (soil adjusted)",
        "Low Vegetation (soil adjusted)",
        "Moderate Vegetation (soil adjusted)",
        "Dense Vegetation (soil adjusted)",
        "Very Dense Vegetation (soil adjusted)"
    ],
    "gci": [
        "Low Chlorophyll Content",
        "Moderate Chlorophyll Content",
        "High Chlorophyll Content",
        "Very High Chlorophyll Content",
        "Extremely High Chlorophyll Content"
    ],
    "arvi": [
        "Very Low Vegetation (atmosphere resistant)",
        "Low Vegetation (atmosphere resistant)",
        "Moderate Vegetation (atmosphere resistant)",
        "Dense Vegetation (atmosphere resistant)",
        "Very Dense Vegetation (atmosphere resistant)"
    ],
    "gndvi": [
        "Very Low Green Vegetation",
        "Low Green Vegetation",
        "Moderate Green Vegetation",
        "Dense Green Vegetation",
        "Very Dense Green Vegetation"
    ],
    "msavi": [
        "Very Low Vegetation (modified soil adjusted)",
        "Low Vegetation (modified soil adjusted)",
        "Moderate Vegetation (modified soil adjusted)",
        "Dense Vegetation (modified soil adjusted)",
        "Very Dense Vegetation (modified soil adjusted)"
    ],
    "osavi": [
        "Very Low Vegetation (optimized soil adjusted)",
        "Low Vegetation (optimized soil adjusted)",
        "Moderate Vegetation (optimized soil adjusted)",
        "Dense Vegetation (optimized soil adjusted)",
        "Very Dense Vegetation (optimized soil adjusted)"
    ],
    "ndre": [
        "Low Nitrogen Content / Early Growth",
        "Moderate Nitrogen Content",
        "High Nitrogen Content",
        "Very High Nitrogen Content",
        "Peak Nitrogen Content"
    ],
    "reci": [
        "Low Chlorophyll Red Edge Index",
        "Moderate Chlorophyll Red Edge Index",
        "High Chlorophyll Red Edge Index",
        "Very High Chlorophyll Red Edge Index",
        "Peak Chlorophyll Red Edge Index"
    ],
    "sipi": [
        "Low Plant Stress / High Carotenoids",
        "Moderate Plant Stress",
        "High Plant Stress",
        "Very High Plant Stress",
        "Extreme Plant Stress / Low Carotenoids"
    ],
    "cvi": [
        "Low Vegetation Vigor",
        "Moderate Vegetation Vigor",
        "High Vegetation Vigor",
        "Very High Vegetation Vigor",
        "Excellent Vegetation Vigor"
    ],
    "vari": [
        "Low Vegetation Greenness",
        "Moderate Vegetation Greenness",
        "High Vegetation Greenness",
        "Very High Vegetation Greenness",
        "Excellent Vegetation Greenness"
    ],
    "gli": [
        "Low Green Leaf Index",
        "Moderate Green Leaf Index",
        "High Green Leaf Index",
        "Very High Green Leaf Index",
        "Excellent Green Leaf Index"
    ],
    "avi": [
        "Low Vegetation Amount",
        "Moderate Vegetation Amount",
        "High Vegetation Amount",
        "Very High Vegetation Amount",
        "Excellent Vegetation Amount"
    ],
    "lai": [
        "Low Leaf Area Index",
        "Moderate Leaf Area Index",
        "High Leaf Area Index",
        "Very High Leaf Area Index",
        "Excellent Leaf Area Index"
    ],
    "ndwi": [
        "Non-water Features",
        "Low Moisture / Damp Soil",
        "Moderate Water Presence",
        "High Water Presence",
        "Open Water Bodies"
    ],
    "aweish": [
        "Non-water / Dry Land",
        "Low Water / Moist Land",
        "Moderate Water",
        "High Water",
        "Open Water"
    ],
    "aweinsh": [
        "Non-water / Dry Land",
        "Low Water / Moist Land",
        "Moderate Water",
        "High Water",
        "Open Water"
    ],
    "wri": [
        "Dry Areas",
        "Low Moisture",
        "Moderate Moisture",
        "High Moisture",
        "Water Bodies"
    ],
    "ndbi": [
        "Non-Built-up Areas (vegetation/water)",
        "Sparse Built-up Areas",
        "Moderate Built-up Areas",
        "Dense Built-up Areas",
        "Very Dense Built-up Areas"
    ],
    # Default descriptions if index not found or for other classifications
    "default": [
        "Class 1",
        "Class 2",
        "Class 3",
        "Class 4",
        "Class 5"
    ]
}

def get_class_description(index_type, class_index, n_classes, breaks=None):
    """
    Returns a descriptive label for a given class based on index type.
    For Jenks, it can also include the value range.
    """
    # Normalize index type to handle variations in naming
    index_type = index_type.lower().strip()
    
    # Map common variations to standard names
    index_mapping = {
        'awei_nsh': 'aweinsh',
        'awei_sh': 'aweish',
        'ndvi': 'ndvi',
        'ndwi': 'ndwi',
        'evi': 'evi',
        'savi': 'savi',
        'gci': 'gci',
        'arvi': 'arvi',
        'gndvi': 'gndvi',
        'msavi': 'msavi',
        'osavi': 'osavi',
        'ndre': 'ndre',
        'reci': 'reci',
        'sipi': 'sipi',
        'cvi': 'cvi',
        'vari': 'vari',
        'gli': 'gli',
        'avi': 'avi',
        'lai': 'lai',
        'mndwi': 'mndwi',
        'wri': 'wri',
        'ndbi': 'ndbi',
        'ndmi': 'ndmi',
        'composite': 'composite'
    }
    
    # Get the standardized index type
    standardized_index = index_mapping.get(index_type, 'default')
    descriptions = INDEX_DESCRIPTIONS.get(standardized_index, INDEX_DESCRIPTIONS["default"])
    
    # If the number of provided descriptions doesn't match n_classes,
    # or if we are out of bounds, fallback to a generic description.
    if class_index >= len(descriptions):
        return f"Class {class_index + 1}"
    
    base_description = descriptions[class_index]

    # Add value range for Jenks classification
    if breaks and len(breaks) == n_classes + 1:
        lower_bound = breaks[class_index]
        upper_bound = breaks[class_index + 1]
        return f"{base_description} ({lower_bound:.4f} - {upper_bound:.4f})"
    
    return base_description

def create_preview_image(data_array, is_classified_output=False, n_classes=None):
    """
    Creates a base64 encoded PNG preview from a numpy array.
    Normalizes data to 0-255 for visualization.
    If the image is multi-band, converts to RGB (first 3 bands).
    Handles single-band (grayscale) images directly.
    If is_classified_output is True, applies a colormap for visualization.
    """
    # Handle NaN values first
    data_array = np.nan_to_num(data_array, nan=0)
    
    if is_classified_output:
        if n_classes is None:
            raise ValueError("n_classes must be provided for classified output.")
        cmap = cm.get_cmap('viridis', n_classes) # Use viridis for classification preview
        # Normalize labels to [0, 1] for colormap application
        # Handle cases where n_classes is 1 (though n_clusters >= 2)
        if n_classes > 1:
            norm_data = data_array / (n_classes - 1)
        else:
            norm_data = np.zeros_like(data_array)
        rgba_image = cmap(norm_data)
        preview_data = (rgba_image[:, :, :3] * 255).astype(np.uint8) # Take RGB and scale to 0-255
        img = Image.fromarray(preview_data, 'RGB')
    else:
        # Existing logic for non-classified images
        if data_array.ndim == 3: # Multi-band image
            # Take the first 3 bands for RGB preview, if available
            if data_array.shape[0] >= 3:
                preview_data = data_array[:3, :, :]
                # Transpose to (height, width, channels) for PIL
                preview_data = np.transpose(preview_data, (1, 2, 0))
            else: # Handle cases with fewer than 3 bands, e.g., 1 band
                preview_data = data_array[0, :, :] # Take the first band
        else: # Single-band image
            preview_data = data_array

        # Normalize data to 0-255 for image display
        min_val = np.min(preview_data)
        max_val = np.max(preview_data)

        if max_val - min_val > 0:
            preview_data = (preview_data - min_val) / (max_val - min_val) * 255
        else:
            preview_data = np.zeros_like(preview_data) # All zeros if no variation

        preview_data = preview_data.astype(np.uint8)

        if preview_data.ndim == 3 and preview_data.shape[2] == 3:
            img = Image.fromarray(preview_data, 'RGB')
        else: # Treat as grayscale if not 3 bands (or if originally single band)
            img = Image.fromarray(preview_data, 'L') # 'L' for grayscale

    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='PNG')
    img_byte_arr = img_byte_arr.getvalue()
    return base64.b64encode(img_byte_arr).decode('utf-8')

def save_tiff_to_base64(data_array, profile):
    """
    Saves a numpy array to a TIFF file in memory and returns its base64 encoding.
    """
    save_profile = profile.copy()

    # Force data to uint8 if float (for PNG/TIFF compatibility)
    if np.issubdtype(data_array.dtype, np.floating):
        data_min = np.nanmin(data_array)
        data_max = np.nanmax(data_array)
        if data_max - data_min > 0:
            scaled = (data_array - data_min) / (data_max - data_min)
        else:
            scaled = np.zeros_like(data_array)
        data_array = (scaled * 255).astype('uint8')
        save_profile.update(dtype='uint8')
    else:
        save_profile.update(dtype=data_array.dtype.name)

    # Remove or adjust nodata value if it's incompatible with the data type
    if 'nodata' in save_profile:
        nodata_value = save_profile['nodata']
        if np.issubdtype(data_array.dtype, np.unsignedinteger) and nodata_value is not None and nodata_value < 0:
            save_profile['nodata'] = 0
        elif np.issubdtype(data_array.dtype, np.integer) and nodata_value is not None and (nodata_value < np.iinfo(data_array.dtype).min or nodata_value > np.iinfo(data_array.dtype).max):
            save_profile['nodata'] = np.iinfo(data_array.dtype).min

    # Update profile to match the new data shape if it changed (e.g., single band classification)
    if data_array.ndim == 2: # Single band
        save_profile.update(
            count=1,
            height=data_array.shape[0],
            width=data_array.shape[1],
            compress='lzw' # Add compression
        )
        data_array_for_save = data_array[np.newaxis, :, :]
    else: # Multi-band
        save_profile.update(
            count=data_array.shape[0],
            height=data_array.shape[1],
            width=data_array.shape[2],
            compress='lzw'
        )
        data_array_for_save = data_array

    tiff_byte_arr = io.BytesIO()
    with rasterio.open(tiff_byte_arr, 'w', **save_profile) as dst:
        dst.write(data_array_for_save) # Write expects (bands, height, width)

    tiff_byte_arr.seek(0)
    return base64.b64encode(tiff_byte_arr.getvalue()).decode('utf-8')

# Pydantic models for request bodies
class ClipParams(BaseModel):
    min_x: int
    min_y: int
    max_x: int
    max_y: int

class ClassifyParams(BaseModel):
    n_clusters: int
    method: str = "kmeans" # Add a method parameter with default kmeans

class ColormapParams(BaseModel):
    color_map: str

@app.post('/upload')
async def upload_image(file: UploadFile = File(...)):
    """
    Handles image upload, reads the TIFF, stores it, and returns a preview.
    """
    if not file.filename.lower().endswith(('.tif', '.tiff')):
        raise HTTPException(status_code=400, detail='Invalid file type. Please upload a .tif or .tiff file.')

    try:
        # Read the file content
        file_content = await file.read()
        file_stream = io.BytesIO(file_content)

        with rasterio.open(file_stream) as src:
            data = src.read()
            profile = src.profile.copy() # Get the metadata (profile)

        # Handle nodata values
        if profile.get('nodata') is not None:
            nodata_value = profile['nodata']
            data = np.where(data == nodata_value, np.nan, data)

        # Normalize data to 0-1, handling NaN values
        data = data.astype('float32')
        valid_data = data[~np.isnan(data)]
        
        if valid_data.size > 0:
            min_val = np.min(valid_data)
            max_val = np.max(valid_data)
            if max_val - min_val > 0:
                data = (data - min_val) / (max_val - min_val)
            else:
                data = np.zeros_like(data)
        else:
            data = np.zeros_like(data)

        image_id = str(uuid.uuid4())
        
        # Attempt to detect index type from filename (e.g., ndvi_image.tif)
        filename_parts = file.filename.lower().split('_')
        detected_index_type = "default"
        
        # Check for common index patterns in filename
        index_keywords = [
            'ndvi', 'ndwi', 'evi', 'savi', 'gci', 'arvi', 'gndvi', 'msavi',
            'osavi', 'ndre', 'reci', 'sipi', 'cvi', 'vari', 'gli', 'avi', 'lai', 
            'mndwi', 'awei_nsh', 'awei_sh', 'wri', 'ndbi', 'ndmi', 'composite'
        ]
        
        for part in filename_parts:
            part_clean = part.replace('.tif', '').replace('.tiff', '').strip()
            if part_clean in index_keywords:
                detected_index_type = part_clean
                break
        
        # Also check if the filename contains any index name
        if detected_index_type == "default":
            for index_name in index_keywords:
                if index_name in file.filename.lower():
                    detected_index_type = index_name
                    break

        image_store[image_id] = {'data': data, 'profile': profile, 'index_type': detected_index_type}

        preview_base64 = create_preview_image(data)

        return {
            'message': 'File uploaded and processed successfully',
            'image_id': image_id,
            'preview_image_base64': preview_base64
        }
    except rasterio.errors.RasterioIOError as e:
        raise HTTPException(status_code=400, detail=f'Could not read TIFF file: {str(e)}')
    except Exception as e:
        # Log the full exception for debugging
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f'Server error during file upload: {str(e)}')


@app.post('/process/{image_id}/clip')
async def process_clip(image_id: str, params: ClipParams):
    """
    Applies clip tool to the image identified by image_id.
    """
    if image_id not in image_store:
        raise HTTPException(status_code=404, detail='Image not found. Please upload it again.')

    original_data = image_store[image_id]['data']
    original_profile = image_store[image_id]['profile']
    
    min_x = params.min_x
    min_y = params.min_y
    max_x = params.max_x
    max_y = params.max_y

    # Ensure coordinates are within image bounds
    height, width = original_data.shape[-2:]
    min_x = max(0, min_x)
    min_y = max(0, min_y)
    max_x = min(width, max_x)
    max_y = min(height, max_y)

    if min_x >= max_x or min_y >= max_y:
        raise HTTPException(status_code=400, detail='Invalid clip coordinates. Min must be less than Max.')

    # Clip the data: [bands, rows, columns]
    processed_data = original_data[:, min_y:max_y, min_x:max_x]

    # Update profile for clipped image
    processed_profile = original_profile.copy()
    transform = processed_profile['transform']
    new_transform = rasterio.transform.from_bounds(
        transform.xoff + min_x * transform.a, # new_x_min
        transform.yoff + max_y * transform.f, # new_y_max
        transform.xoff + max_x * transform.a, # new_x_max
        transform.yoff + min_y * transform.f, # new_y_min
        width=(max_x - min_x), height=(max_y - min_y)
    )
    processed_profile.update({
        'height': max_y - min_y,
        'width': max_x - min_x,
        'transform': new_transform
    })
    
    image_store[image_id] = {'data': processed_data, 'profile': processed_profile}

    preview_base64 = create_preview_image(processed_data)
    processed_tiff_base64 = save_tiff_to_base64(processed_data, processed_profile)

    return {
        'message': "Image clipped successfully.",
        'preview_image_base64': preview_base64,
        'processed_image_base64': processed_tiff_base64
    }

@app.post('/process/{image_id}/classify')
async def process_classify(image_id: str, params: ClassifyParams):
    """
    Applies classification tool to the image identified by image_id.
    Supports classification for all types of satellite image analysis indices.
    """
    if image_id not in image_store:
        raise HTTPException(status_code=404, detail='Image not found. Please upload it again.')

    original_data = image_store[image_id]['data']
    original_profile = image_store[image_id]['profile']
    processed_profile = original_profile.copy()
    index_type = image_store[image_id].get('index_type', 'default')

    n_clusters = params.n_clusters
    classification_method = params.method.lower()

    if not (2 <= n_clusters <= 20):
        raise HTTPException(status_code=400, detail='Number of classes must be between 2 and 20.')

    # Reshape data for clustering: (pixels, bands)
    if original_data.ndim == 3:
        flat_data = original_data.reshape(original_data.shape[0], -1).T
    else: # Single band image, just flatten
        flat_data = original_data.flatten().reshape(-1, 1)

    # Remove NaN values before clustering to prevent errors, keep original shape for masking
    valid_pixels_mask = ~np.isnan(flat_data).any(axis=1)
    clean_flat_data = flat_data[valid_pixels_mask]

    if clean_flat_data.size == 0:
        raise HTTPException(status_code=400, detail='Image contains no valid data for classification.')

    # Check if we have enough unique values for classification
    if clean_flat_data.size < n_clusters:
        raise HTTPException(status_code=400, detail=f'Not enough data points ({clean_flat_data.size}) for {n_clusters} classes. Please reduce the number of classes.')

    # For single-band data, check unique values
    if clean_flat_data.shape[1] == 1:
        unique_values = np.unique(clean_flat_data)
        if len(unique_values) < n_clusters:
            raise HTTPException(status_code=400, detail=f'Not enough unique values ({len(unique_values)}) for {n_clusters} classes. Please reduce the number of classes.')

    processed_data = None
    breaks = []
    classification_details = {}

    if classification_method == "kmeans":
        kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init='auto')
        kmeans.fit(clean_flat_data)
        labels = kmeans.predict(clean_flat_data)
        
        full_labels = np.full(flat_data.shape[0], np.nan)
        full_labels[valid_pixels_mask] = labels
        processed_data = full_labels.reshape(original_data.shape[-2], original_data.shape[-1])
        classification_details = {'method': 'kmeans', 'n_classes': n_clusters, 'breaks': []}

    elif classification_method == "jenks":
        # For Jenks, we typically classify a single band. Using the first band if multi-band.
        if original_data.ndim == 3 and original_data.shape[0] > 1:
            jenks_input_data = original_data[0, :, :].flatten()
        else:
            jenks_input_data = original_data.flatten()

        # Filter out NaN values for jenkspy
        jenks_input_data_clean = jenks_input_data[~np.isnan(jenks_input_data)]
        if jenks_input_data_clean.size < n_clusters:
            raise HTTPException(status_code=400, detail=f'Not enough unique data points for {n_clusters} Jenks classes.')

        breaks = jenkspy.jenks_breaks(jenks_input_data_clean, n_classes=n_clusters)

        # Assign labels based on breaks
        labels_jenks = np.zeros_like(jenks_input_data, dtype=int)
        for i in range(len(breaks) - 1):
            if i == 0:
                labels_jenks[(jenks_input_data >= breaks[i]) & (jenks_input_data <= breaks[i+1])] = i
            else:
                labels_jenks[(jenks_input_data > breaks[i]) & (jenks_input_data <= breaks[i+1])] = i
        
        full_labels = np.full(jenks_input_data.shape[0], np.nan)
        full_labels[~np.isnan(jenks_input_data)] = labels_jenks[~np.isnan(jenks_input_data)]
        processed_data = full_labels.reshape(original_data.shape[-2], original_data.shape[-1])
        classification_details = {'method': 'jenks', 'n_classes': n_clusters, 'breaks': [round(b, 4) for b in breaks]}

    else:
        raise HTTPException(status_code=400, detail="Invalid classification method. Choose 'kmeans' or 'jenks'.")
    
    # For classification, the output is a single-band image of class labels
    processed_profile.update({
        'count': 1,
        'dtype': processed_data.dtype.name
    })

    image_store[image_id] = {'data': processed_data, 'profile': processed_profile}

    preview_base64 = create_preview_image(processed_data, is_classified_output=True, n_classes=n_clusters)
    processed_tiff_base64 = save_tiff_to_base64(processed_data, processed_profile)

    # Get classification legend details based on index type
    classification_legend_items = []
    for i in range(n_clusters):
        description = get_class_description(index_type, i, n_clusters, breaks if classification_method == "jenks" else None)
        classification_legend_items.append({'class_index': i, 'description': description})

    return {
        'message': f"Image classified successfully using {classification_method.upper()} method.",
        'preview_image_base64': preview_base64,
        'processed_image_base64': processed_tiff_base64,
        'classification_details': {
            'method': classification_method,
            'n_classes': n_clusters,
            'index_type': index_type,
            'breaks': [round(b, 4) for b in breaks] if classification_method == "jenks" else [],
            'legend_items': classification_legend_items
        }
    }
    
@app.get('/classification/latest_zip')
async def get_latest_classification_zip():
    results_dir = 'classification_tif_results'
    try:
        files = [f for f in os.listdir(results_dir) if f.endswith('.tif')]
        if not files:
            raise HTTPException(status_code=404, detail='No classification TIFF files found')
        latest_file = max(files, key=lambda x: os.path.getmtime(os.path.join(results_dir, x)))
        file_path = os.path.join(results_dir, latest_file)
        tmp_zip = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
        with zipfile.ZipFile(tmp_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
            zipf.write(file_path, arcname=latest_file)
        tmp_zip.close()
        return FileResponse(
            tmp_zip.name,
            media_type='application/zip',
            filename=f"{os.path.splitext(latest_file)[0]}.zip"
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f'Error creating ZIP: {str(e)}')


@app.post('/process/{image_id}/colormap')
async def process_colormap(image_id: str, params: ColormapParams):
    """
    Applies colormap tool to the image identified by image_id.
    """
    if image_id not in image_store:
        raise HTTPException(status_code=404, detail='Image not found. Please upload it again.')

    original_data = image_store[image_id]['data']
    original_profile = image_store[image_id]['profile']
    processed_profile = original_profile.copy()

    color_map_name = params.color_map
    if color_map_name not in COLORMAPS:
        raise HTTPException(status_code=400, detail=f'Unknown color map: {color_map_name}')

    if original_data.ndim > 2 and original_data.shape[0] > 1:
        # If multi-band, convert to grayscale or take the first band for colormap
        data_for_colormap = original_data[0, :, :]
    else:
        data_for_colormap = original_data.squeeze() # Remove single-dimensional entries

    # Handle NaN values
    data_for_colormap = np.nan_to_num(data_for_colormap, nan=0)

    # Normalize data to [0, 1] for colormap application
    min_val = np.min(data_for_colormap)
    max_val = np.max(data_for_colormap)
    if max_val - min_val > 0:
        normalized_data = (data_for_colormap - min_val) / (max_val - min_val)
    else:
        normalized_data = np.zeros_like(data_for_colormap)

    # Apply the colormap (returns RGBA array)
    cmap = COLORMAPS[color_map_name]
    rgba_image = cmap(normalized_data) # This is (height, width, 4)

    # Convert to (bands, height, width) for rasterio (dropping alpha channel)
    processed_data = (rgba_image[:, :, :3] * 255).astype(np.uint8) # Take RGB and scale to 0-255
    processed_data = np.transpose(processed_data, (2, 0, 1)) # Transpose to (channels, height, width)

    processed_profile.update({
        'count': 3, # Now 3 bands (RGB)
        'dtype': processed_data.dtype.name # Should be uint8
    })

    image_store[image_id] = {'data': processed_data, 'profile': processed_profile}

    preview_base64 = create_preview_image(processed_data, is_classified_output=True, n_classes=256)
    processed_tiff_base64 = save_tiff_to_base64(processed_data, processed_profile)

    return {
        'message': f"Color map '{color_map_name}' applied successfully.",
        'preview_image_base64': preview_base64,
        'processed_image_base64': processed_tiff_base64
    }

if __name__ == '__main__':
    # To run the FastAPI application, use Uvicorn
    # Make sure to install it: pip install uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)
