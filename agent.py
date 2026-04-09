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
#models 
from hydrological_analysis import run_hydrological_analysis
#tools
from tools import *
from system_simba import *
import requests
from langchain.agents import Tool, initialize_agent, AgentType
from langchain_community.llms import Ollama
from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from back_end_simba import *
import zipfile
import tempfile


logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


try:
    llm = ChatOllama(
        model="llama3.1:latest",
        system_message="""You are Simba, a GIS assistant. 
                    - You can perform analyses like NDVI and NDMI on satellite images, but ONLY when the user explicitly requests them. 
                    - If the user requests an analysis: follow the full ReAct format (Question / Thought / Action / Action Input / Observation / Final Answer). 
                    - If the user is greeting, chatting, or asking non-analytical questions: respond ONLY with a natural Final Answer, like a normal assistant. 
                    - Never invent a question if the user didn’t ask one. 
                    - Start the conversation by introducing yourself briefly."""
                        )
    logger.info("Ollama Chat LLM initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize Ollama Chat LLM: {str(e)}")
    raise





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

# ربط مجلد front كملفات ثابتة
app.mount("/static", StaticFiles(directory="front"), name="static")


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
                    if os.path.isfile(file_path) and not file_path.endswith('.tif'):  # Don't delete TIF files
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
    session_id: Optional[str] = Form(None)
):
    try:
        if session_id is None:
            session_id = "default"
        logger.debug(f"Received message: {user_message}, session_id: {session_id}")
        logger.debug(f"Received images: {[image.filename for image in images] if images else 'None'}")

        # متغيرات لتتبع الملفات المؤقتة
        hydrological_geojson_path = None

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

                numpy_array = None
                # الشرط هنا بس للـ numpy
                if "dem" not in image_info["file_path"].lower():
                    numpy_array = image_to_numpy(image_info["file_path"])
                    logger.debug(f"Processed image: {image.filename}, band_type: {image_info['band_type']}")
                else:
                    logger.warning(f"Skipped converting DEM file to numpy: {image_info['file_path']}")

                # السيشن أراي يفضل زي ما هو
                session_arrays[session_id][image_info["band_type"]] = numpy_array
                image_infos.append(image_info)
                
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
        available_bands = [session_arrays[session_id][band] for band in session_arrays[session_id] if band not in ['metadata']]
        band_names = [band for band in session_arrays[session_id] if band not in ['metadata']]
        
        # الحصول على ملفات DEM من مجلد dem_file
        dem_file_names = get_dem_files()
        dem_file_names_str = ", ".join(dem_file_names) if dem_file_names else "no DEM files found"
        
        logger.debug(f"DEM files found: {dem_file_names_str}")

        # Define tools for the agent
        tools = [
            Tool(
                name="NDVI Analysis",
                func=lambda *args: {"type": "NDVI", "result": calculate_ndvi(session_arrays[session_id]["red"], session_arrays[session_id]["nir"])[0] if "red" in session_arrays[session_id] and "nir" in session_arrays[session_id] else "Required bands not available"},
                description="Calculate NDVI for vegetation health analysis using red and nir bands."
            ),
            Tool(
                name="NDMI Analysis",
                func=lambda *args: {"type": "NDMI", "result": calculate_ndmi(session_arrays[session_id]["nir"], session_arrays[session_id]["swir1"])[0] if "nir" in session_arrays[session_id] and "swir1" in session_arrays[session_id] else "Required bands not available"},
                description="Calculate NDMI for moisture analysis using nir and swir1 bands."
            ),
            # Add more tools for other analyses as needed
        ]

        # Create custom prompt for the agent
        prompt = PromptTemplate.from_template(
            "You are Simba, a GIS assistant. You can perform analyses like NDVI and NDMI on satellite images, or chat normally about GIS topics. Always introduce yourself at the start of a conversation if it's the first message.\n\n"
            "Answer the following questions as best you can. You have access to the following tools:\n\n"
            "{tools}\n\n"
            "Use the following format:\n\n"
            "Question: the input question you must answer\n\n"
            "Thought: you should always think about what to do\n\n"
            "Action: the action to take, should be one of [{tool_names}]\n\n"
            "Action Input: the input to the action\n\n"
            "Observation: the result of the action\n\n"
            "... (this Thought/Action/Action Input/Observation can repeat N times)\n\n"
            "Thought: I now know the final answer\n\n"
            "Final Answer: the final answer to the original input question\n\n"
            "Begin!\n\n"
            "Question: {input}\n\n"
            "{agent_scratchpad}"
        )

        # Initialize the agent with error handling for output parsing
        agent = initialize_agent(
            tools,
            llm,
            agent_type=AgentType.CHAT_ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,
            handle_parsing_errors=True
        )

        logger.info("Invoking agent")
        # Invoke the agent
        try:
            response = agent.invoke({"input": user_message})
            logger.info(f"Agent response: {response}")
            # If it's the first message and no tool was called, introduce yourself
            if isinstance(response, str) and len(history) == 1:
                response = "Hello! I am Simba, your GIS assistant. I can help with analyses like NDVI and NDMI on satellite images, or chat about GIS topics. " + response
        except Exception as e:
            logger.error(f"Error invoking agent: {str(e)}")
            return JSONResponse(
                content={"error": f"Failed to generate response from agent: {str(e)}"},
                status_code=500
            )
        

        try:
            memory.chat_memory.add_ai_message(str(response))
            logger.debug("Saved agent response to memory")
        except Exception as e:
            logger.error(f"Error saving response to memory: {str(e)}")
            
            
            

        
        
        
        # Initialize result variables
        ndvi_result = None
        ndmi_result = None
        # Add more as needed

        # Parse the agent response
        analysis_type = None
        if isinstance(response, dict) and "type" in response and "result" in response:
            analysis_type = response["type"]
            if response["type"] == "NDVI" and isinstance(response["result"], np.ndarray):
                ndvi_result = response["result"]
            elif response["type"] == "NDMI" and isinstance(response["result"], np.ndarray):
                ndmi_result = response["result"]
            # Add more elif for other types
        else:
            # Response is a string, no analysis performed
            logger.debug("Agent responded with text, no analysis tool called")

        # Use analysis_type from response if available, else from parameter
        if analysis_type:
            analysis_name = analysis_type.lower()
        else:            analysis_name = 'analysis'

        # Handle image saving and base64 encoding
        ndvi_image_path = None
        ndvi_image_base64 = None
        if ndvi_result is not None:
            ndvi_image_path = os.path.join(UPLOAD_DIR, f"ndvi_result_{session_id}.png")
            save_index_image(ndvi_result, ndvi_image_path, analysis_name=analysis_name, session_id=session_id)
            save_tif_result(ndvi_result, analysis_name=analysis_name, session_id=session_id)
            with open(ndvi_image_path, "rb") as f:
                ndvi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
            logger.debug("NDVI calculated and image saved")

        ndmi_image_path = None
        ndmi_image_base64 = None
        if ndmi_result is not None:
            ndmi_image_path = os.path.join(UPLOAD_DIR, f"ndmi_result_{session_id}.png")
            save_index_image(ndmi_result, ndmi_image_path, analysis_name=analysis_name, session_id=session_id)
            save_tif_result(ndmi_result, analysis_name=analysis_name, session_id=session_id)
            with open(ndmi_image_path, "rb") as f:
                ndmi_image_base64 = base64.b64encode(f.read()).decode('utf-8')
            logger.debug("NDMI calculated and image saved")
        

        response_data = {
                "response": str(response),
                "ndvi_image_base64": ndvi_image_base64,
                "ndmi_image_base64": ndmi_image_base64}


        try:
            if image_infos:
                for image_info in image_infos:
                    if isinstance(image_info, dict) and "file_path" in image_info:
                        file_path = image_info.get("file_path")
                        if file_path and isinstance(file_path, (str, bytes, os.PathLike)):
                            try:
                                if "dem_file" not in file_path and os.path.exists(file_path):
                                    os.remove(file_path)
                                    logger.debug(f"Deleted original image: {file_path}")
                            except Exception as e:
                                logger.error(f"Error deleting file {file_path}: {str(e)}")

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



            ndvi_result = None
            ndvi_image_path = None
            ndmi_result = None
            ndmi_image_path = None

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




@app.get("/get_tif/latest_zip")
async def get_latest_tif_file_zip():
    """Get the most recently modified TIF file, compress it into a ZIP, and return it."""
    try:
        files = [f for f in os.listdir(TIF_DIR) if f.endswith(".tif")]
        if not files:
            raise HTTPException(status_code=404, detail="No TIF files found")

        latest_file = max(files, key=lambda x: os.path.getmtime(os.path.join(TIF_DIR, x)))
        file_path = os.path.join(TIF_DIR, latest_file)

        # اعمل ملف zip مؤقت
        tmp_zip = tempfile.NamedTemporaryFile(delete=False, suffix=".zip")
        with zipfile.ZipFile(tmp_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
            zipf.write(file_path, arcname=latest_file)  # arcname يخلي جوه zip يبقى بس اسم الملف

        tmp_zip.close()

        return FileResponse(
            tmp_zip.name,
            media_type="application/zip",
            filename=f"{os.path.splitext(latest_file)[0]}.zip"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/get_hydrological_outputs")
async def get_hydrological_outputs():
    """
    Get all hydrological analysis outputs from hy_output folder,
    compress them into a ZIP, and return it.
    """
    try:
        hy_output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hy_output")

        if not os.path.exists(hy_output_dir):
            raise HTTPException(status_code=404, detail="Hydrological output directory not found")

        files = [f for f in os.listdir(hy_output_dir) if os.path.isfile(os.path.join(hy_output_dir, f))]
        if not files:
            raise HTTPException(status_code=404, detail="No hydrological output files found")

        # Create temporary ZIP file
        tmp_zip = tempfile.NamedTemporaryFile(delete=False, suffix=".zip")
        with zipfile.ZipFile(tmp_zip, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for file in files:
                file_path = os.path.join(hy_output_dir, file)
                zipf.write(file_path, arcname=file)

        tmp_zip.close()

        return FileResponse(
            tmp_zip.name,
            media_type="application/zip",
            filename="hydrological_outputs.zip",
            headers={
                "Connection": "close",
                "Accept-Ranges": "none"
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

        
if __name__ == "__main__":
    import uvicorn
    logger.info("Starting server on port 8002 without HTTPS for development...")
    try:
        uvicorn.run(app, host="0.0.0.0", port=8002)
    except Exception as e:
        logger.error(f"Failed to start server: {str(e)}")
        raise
