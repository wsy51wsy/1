import cv2
import numpy as np
import torch
from PIL import Image
from modelscope import AutoProcessor, AutoModelForZeroShotObjectDetection

import config


def load_model(device: str):
    processor = AutoProcessor.from_pretrained(config.MODEL_DIR)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(config.MODEL_DIR).to(device)
    return processor, model, device


def classify_label(raw_label: str) -> str:
    raw = raw_label.lower().strip()
    for category, keywords in config.LABEL_MAPPING.items():
        for kw in keywords:
            if kw in raw:
                return category
    return "unknown"


def parse_detections(results: list, frame_idx: int, fps: float) -> list:
    hits = []
    for result in results:
        labels = result.get("labels", [])
        scores = result.get("scores", [])
        boxes = result.get("boxes", [])
        for label, score, box in zip(labels, scores, boxes):
            category = classify_label(label)
            if category == "unknown":
                continue
            hits.append({
                "frame_idx": frame_idx,
                "time_sec": round(frame_idx / fps, 2),
                "category": category,
                "raw_label": label,
                "score": round(float(score), 4),
                "box": [round(float(v), 2) for v in box.tolist()],
            })
    return hits


def detect_frame(model_tuple, frame_bgr: np.ndarray) -> list:
    processor, model, device = model_tuple
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame_rgb)

    inputs = processor(
        images=image,
        text=config.TEXT_PROMPT,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=config.BOX_THRESHOLD,
        text_threshold=config.TEXT_THRESHOLD,
        target_sizes=[image.size[::-1]],
    )
    return results


def verify_detections(frame_bgr: np.ndarray, detections: list) -> list:
    """Stage 2 VLM stub — returns detections unchanged."""
    return detections


def process_video(pipe, video_path: str, logger=None) -> dict:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(1, int(fps * config.SAMPLE_INTERVAL_SEC))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    detections = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            results = detect_frame(pipe, frame)
            hits = parse_detections(results, frame_idx, fps)
            hits = verify_detections(frame, hits)

            if logger:
                if hits:
                    for h in hits:
                        logger.debug(f"  frame {frame_idx} ({h['time_sec']}s): {h['category']} '{h['raw_label']}' score={h['score']}")
                else:
                    logger.debug(f"  frame {frame_idx} ({frame_idx/fps:.1f}s): no detection")

            if hits:
                detections.extend(hits)
                if config.EARLY_STOP:
                    break

        frame_idx += 1

    cap.release()
    return {"has_target": len(detections) > 0, "detections": detections}
