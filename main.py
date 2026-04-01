import os
import sys
import json
import logging
import time
import asyncio
from collections import defaultdict
from itertools import cycle

import aiohttp

import config
from detector import process_video


# ─── 大包名列表 ────────────────────────────────────────────────────────────────
PACK_NAMES = [
    # "20240101_120000_CX_WL170",
    # "20240102_130000_CX_WL170",
]
# ──────────────────────────────────────────────────────────────────────────────


def setup_logger() -> logging.Logger:
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    logger = logging.getLogger("dispatcher")
    logger.setLevel(getattr(logging, config.LOG_LEVEL))
    fmt = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(
        os.path.join(config.OUTPUT_DIR, "dispatcher.log"), encoding="utf-8"
    )
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def scan_videos(pack_names: list[str]) -> dict[str, list[str]]:
    result = {}
    for pack_name in pack_names:
        parts = pack_name.split("_")
        device_dir = f"{parts[-2]}_{parts[-1]}"
        pack_path = os.path.join(config.DATA_BASE_DIR, device_dir, pack_name)
        videos = []
        if os.path.isdir(pack_path):
            for sub in sorted(os.listdir(pack_path)):
                if sub.startswith("CX"):
                    front_dir = os.path.join(pack_path, sub, "Front120_enc")
                    if os.path.isdir(front_dir):
                        mp4s = sorted(f for f in os.listdir(front_dir) if f.endswith(".mp4"))
                        videos.extend(os.path.join(front_dir, mp4) for mp4 in mp4s)
        result[pack_name] = videos
    return result


def flatten_tasks(video_map: dict[str, list[str]]) -> list[tuple[str, str]]:
    tasks = []
    for pack_name, paths in video_map.items():
        for p in paths:
            tasks.append((pack_name, p))
    return tasks


def build_output(all_results: list[dict]) -> tuple[dict, dict]:
    simple = defaultdict(list)
    detail = defaultdict(dict)

    for item in all_results:
        pack = item["pack_name"]
        fname = item["filename"]
        if item["has_target"]:
            simple[pack].append(fname)
            detail[pack][fname] = {"detections": item["detections"]}

    for pack in list(simple.keys()):
        simple[pack] = sorted(simple[pack])

    return dict(simple), dict(detail)


async def run_tasks(tasks: list[tuple[str, str]], logger: logging.Logger) -> list[dict]:
    """Dispatch all video tasks across vLLM instances using round-robin."""
    endpoint_iter = cycle(config.VLLM_ENDPOINTS)
    # Allow up to 16 concurrent requests per vLLM instance
    semaphore = asyncio.Semaphore(len(config.VLLM_ENDPOINTS) * config.MAX_CONCURRENT_PER_ENDPOINT)
    total = len(tasks)

    connector = aiohttp.TCPConnector(limit=len(config.VLLM_ENDPOINTS) * config.TCP_CONNECTIONS_PER_ENDPOINT)
    async with aiohttp.ClientSession(connector=connector) as session:

        async def handle_task(i: int, pack_name: str, video_path: str, endpoint: str) -> dict:
            filename = os.path.basename(video_path)
            logger.info(f"[{i}/{total}] {pack_name}/{filename} -> {endpoint}")
            async with semaphore:
                result = await process_video(video_path, session, endpoint, logger=logger)
            if result["has_target"]:
                categories = list({c for d in result["detections"] for c in d["categories"]})
                logger.info(f"  -> HIT: {categories}")
            else:
                logger.debug("  -> no target")
            return {
                "pack_name": pack_name,
                "filename": filename,
                "has_target": result["has_target"],
                "detections": result["detections"],
            }

        coros = [
            handle_task(i, pack_name, video_path, next(endpoint_iter))
            for i, (pack_name, video_path) in enumerate(tasks, 1)
        ]
        results = await asyncio.gather(*coros)

    return list(results)


def main():
    logger = setup_logger()
    logger.info("Starting VLM dispatcher (Mode A: 4 × vLLM instances, BF16, TP=2)")

    video_map = scan_videos(PACK_NAMES)
    all_tasks = flatten_tasks(video_map)
    total_videos = len(all_tasks)
    logger.info(f"Total videos: {total_videos}")

    t0 = time.time()
    all_results = asyncio.run(run_tasks(all_tasks, logger))
    elapsed = time.time() - t0

    hits = sum(r["has_target"] for r in all_results)
    logger.info(f"Done in {elapsed:.1f}s, hits={hits}/{total_videos}")

    simple, detail = build_output(all_results)

    for pack_name in PACK_NAMES:
        if pack_name not in simple:
            simple[pack_name] = []

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    simple_path = os.path.join(config.OUTPUT_DIR, "results.json")
    detail_path = os.path.join(config.OUTPUT_DIR, "results_detail.json")

    with open(simple_path, "w", encoding="utf-8") as f:
        json.dump(simple, f, ensure_ascii=False, indent=2)
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump(detail, f, ensure_ascii=False, indent=2)

    total_hits = sum(len(v) for v in simple.values())
    logger.info(f"=== Done! total_hits={total_hits}, saved to {config.OUTPUT_DIR} ===")


if __name__ == "__main__":
    main()

