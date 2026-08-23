"""ERFNet-based road scene segmentation + anomaly scoring, wrapped for web serving."""
import base64
import io
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor

_EVAL_DIR = os.path.join(os.path.dirname(__file__), "..", "eval")
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)

from erfnet import ERFNet  # noqa: E402
from transform import colormap_cityscapes  # noqa: E402

NUM_CLASSES = 20
INPUT_SIZE = (512, 1024)  # (height, width), matches training resolution

CLASS_NAMES = [
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "sky",
    "person", "rider", "car", "truck", "bus", "train", "motorcycle",
    "bicycle", "unlabeled",
]

_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "..", "trained_models", "erfnet_pretrained.pth")

_preprocess = Compose([
    Resize(INPUT_SIZE, Image.BILINEAR),
    ToTensor(),
])


def _load_state_dict(model, state_dict):
    own_state = model.state_dict()
    for name, param in state_dict.items():
        key = name.split("module.")[-1] if name.startswith("module.") else name
        if key in own_state:
            own_state[key].copy_(param)
    return model


class SegmentationModel:
    def __init__(self, weights_path: str = _WEIGHTS_PATH, device: str = "cpu"):
        self.device = torch.device(device)
        model = ERFNet(NUM_CLASSES)
        state_dict = torch.load(weights_path, map_location="cpu")
        model = _load_state_dict(model, state_dict)
        model.eval()
        self.model = model.to(self.device)
        cmap = colormap_cityscapes(256)[:NUM_CLASSES]
        self.cmap = cmap  # (NUM_CLASSES, 3) uint8

    @torch.no_grad()
    def run(self, image: Image.Image, anomaly_threshold: float = 0.5):
        original_size = image.size  # (width, height)
        rgb = image.convert("RGB")
        tensor = _preprocess(rgb).unsqueeze(0).to(self.device)

        logits = self.model(tensor)[0]  # (C, H, W)
        probs = F.softmax(logits, dim=0)
        confidence, label = probs.max(dim=0)  # (H, W) each
        anomaly_score = 1.0 - confidence

        label_np = label.byte().cpu().numpy()
        anomaly_np = anomaly_score.cpu().numpy()

        seg_color = self.cmap[label_np]  # (H, W, 3)
        resized_input = rgb.resize((INPUT_SIZE[1], INPUT_SIZE[0]), Image.BILINEAR)
        base = np.array(resized_input).astype(np.float32)

        overlay = (0.5 * base + 0.5 * seg_color.astype(np.float32)).astype(np.uint8)

        anomaly_mask = anomaly_np >= anomaly_threshold
        heat = np.zeros_like(base)
        heat[..., 0] = 255  # red highlight
        anomaly_overlay = base.copy()
        alpha = np.clip(anomaly_np, 0, 1)[..., None]
        anomaly_overlay = (base * (1 - 0.7 * alpha * anomaly_mask[..., None]) +
                            heat * (0.7 * alpha * anomaly_mask[..., None])).astype(np.uint8)

        class_ids, counts = np.unique(label_np, return_counts=True)
        total = label_np.size
        class_breakdown = [
            {
                "name": CLASS_NAMES[int(cid)] if int(cid) < len(CLASS_NAMES) else str(cid),
                "percent": round(100.0 * cnt / total, 2),
            }
            for cid, cnt in sorted(zip(class_ids, counts), key=lambda x: -x[1])
        ]

        anomaly_percent = round(100.0 * float(anomaly_mask.sum()) / anomaly_mask.size, 2)

        return {
            "original_size": original_size,
            "segmentation_overlay": _to_base64(overlay),
            "anomaly_overlay": _to_base64(anomaly_overlay),
            "class_breakdown": class_breakdown,
            "anomaly_percent": anomaly_percent,
        }


def _to_base64(arr: np.ndarray) -> str:
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
