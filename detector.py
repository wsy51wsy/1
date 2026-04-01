import base64
import json
import logging

import aiohttp
import cv2
import numpy as np

import config
from prompt import SYSTEM_PROMPT, USER_PROMPT, JSON_SCHEMA


def encode_frame(frame_bgr: np.ndarray) -> str:
    """Encode a BGR frame to a base64 JPEG string (no resizing)."""
    _, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode("utf-8")


async def query_vlm(
    session: aiohttp.ClientSession,
    endpoint: str,
    frame_bgr: np.ndarray,
) -> dict:
    """Send a single frame to a vLLM instance and return the parsed JSON result."""
    image_b64 = encode_frame(frame_bgr)
    payload = {
        "model": config.MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                    {"type": "text", "text": USER_PROMPT},
                ],
            },
        ],
        "max_tokens": config.MAX_TOKENS,
        "temperature": config.TEMPERATURE,
        "extra_body": {"guided_json": JSON_SCHEMA},
    }
    async with session.post(f"{endpoint}/v1/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        data = await resp.json()
    content = data["choices"][0]["message"]["content"]
    return json.loads(content)


def parse_result(vlm_output: dict, frame_idx: int, fps: float) -> dict:
    """Convert VLM output dict to an internal detection record."""
    has_gate = vlm_output.get("道闸") == "是"
    has_truck = vlm_output.get("重型货车") == "是"
    confidence = int(vlm_output.get("置信度", 0))

    if confidence < config.CONFIDENCE_THRESHOLD:
        has_gate = False
        has_truck = False

    categories = []
    if has_gate:
        categories.append("道闸")
    if has_truck:
        categories.append("重型货车")

    return {
        "frame_idx": frame_idx,
        "time_sec": round(frame_idx / fps, 2),
        "categories": categories,
        "confidence": confidence,
        "has_target": bool(categories),
    }


async def process_video(
    video_path: str,
    session: aiohttp.ClientSession,
    endpoint: str,
    logger: logging.Logger | None = None,
) -> dict:
    """Extract frames at the configured interval and run VLM detection on each."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(1, int(fps * config.SAMPLE_INTERVAL_SEC))

    detections = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            try:
                vlm_output = await query_vlm(session, endpoint, frame)
                record = parse_result(vlm_output, frame_idx, fps)

                if logger:
                    if record["has_target"]:
                        logger.debug(
                            f"  frame {frame_idx} ({record['time_sec']}s): "
                            f"{record['categories']} confidence={record['confidence']}"
                        )
                    else:
                        logger.debug(
                            f"  frame {frame_idx} ({frame_idx / fps:.1f}s): no detection"
                        )

                if record["has_target"]:
                    detections.append(record)
                    if config.EARLY_STOP:
                        break
            except Exception as e:
                if logger:
                    logger.warning(f"  frame {frame_idx}: VLM error: {e}")

        frame_idx += 1

    cap.release()
    return {"has_target": len(detections) > 0, "detections": detections}

