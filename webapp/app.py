"""Web app for road scene segmentation and anomaly highlighting (ERFNet on Cityscapes)."""
import io
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from model import SegmentationModel

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

app = FastAPI(title="Road Scene Segmentation")
_model: SegmentationModel | None = None


def get_model() -> SegmentationModel:
    global _model
    if _model is None:
        _model = SegmentationModel()
    return _model


@app.on_event("startup")
def _load_model_on_startup():
    get_model()


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.post("/api/segment")
async def segment(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    data = await file.read()
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Could not read image file")

    result = get_model().run(image)
    return {
        "segmentation_overlay": result["segmentation_overlay"],
        "anomaly_overlay": result["anomaly_overlay"],
        "class_breakdown": result["class_breakdown"],
        "anomaly_percent": result["anomaly_percent"],
    }


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
