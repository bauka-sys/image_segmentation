# Road Scene Segmentation — Web App

Small web app that runs the pretrained ERFNet model (from `../trained_models`)
on an uploaded road photo and shows:

- a color-coded semantic segmentation overlay (road, cars, people, signs, etc.)
- an anomaly heatmap, based on per-pixel softmax confidence (low confidence
  pixels — likely to be objects outside the Cityscapes classes — are
  highlighted in red)
- a breakdown of detected classes by pixel percentage

## Run locally

```bash
pip install -r requirements.txt
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Then open http://localhost:8000 in a browser, upload a road photo, and click
"Анализировать".

## How it works

- `model.py` loads `ERFNet` (from `../eval/erfnet.py`) with the pretrained
  weights `../trained_models/erfnet_pretrained.pth`, resizes the input image
  to the model's training resolution (512x1024), and runs inference.
- The anomaly score per pixel is `1 - max(softmax(logits))`: pixels the model
  isn't confident about for any of the 20 known Cityscapes classes are
  flagged as potential anomalies.
- `app.py` is a minimal FastAPI server exposing `POST /api/segment` (accepts
  an image file, returns base64-encoded PNG overlays + stats as JSON) and
  serving the static frontend in `static/`.
