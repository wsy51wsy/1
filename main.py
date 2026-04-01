import os
import sys
import json
import logging
import time
from pathlib import Path
from collections import defaultdict

import torch
import torch.distributed as dist

import config
from detector import load_model, process_video


# ─── 大包名列表 ────────────────────────────────────────────────────────────────
PACK_NAMES = [
    # "20240101_120000_CX_WL170",
    # "20240102_130000_CX_WL170",
]
# ──────────────────────────────────────────────────────────────────────────────


def setup_logger(rank: int) -> logging.Logger:
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    logger = logging.getLogger(f"rank{rank}")
    logger.setLevel(getattr(logging, config.LOG_LEVEL))
    fmt = logging.Formatter(
        fmt="[%(asctime)s] [Rank " + str(rank) + "] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(os.path.join(config.OUTPUT_DIR, f"rank_{rank}.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    if rank == 0:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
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


def build_output(all_results: list[list[dict]]) -> tuple[dict, dict]:
    simple = defaultdict(list)
    detail = defaultdict(dict)

    for rank_results in all_results:
        for item in rank_results:
            pack = item["pack_name"]
            fname = item["filename"]
            if item["has_target"]:
                simple[pack].append(fname)
                detail[pack][fname] = {"detections": item["detections"]}

    for pack in list(simple.keys()):
        simple[pack] = sorted(simple[pack])

    return dict(simple), dict(detail)


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    logger = setup_logger(rank)
    logger.info(f"Distributed init done: world_size={world_size}")

    video_map = scan_videos(PACK_NAMES)
    all_tasks = flatten_tasks(video_map)
    my_tasks = all_tasks[rank::world_size]

    total_videos = len(all_tasks)
    my_count = len(my_tasks)
    logger.info(f"Total videos: {total_videos}, this rank: {my_count}")

    model_tuple = load_model(f"cuda:{local_rank}")
    logger.info(f"Model loaded on cuda:{local_rank}")

    local_results = []
    t0 = time.time()

    for i, (pack_name, video_path) in enumerate(my_tasks, 1):
        filename = os.path.basename(video_path)
        logger.info(f"[{i}/{my_count}] {pack_name}/{filename}")

        result = process_video(model_tuple, video_path, logger=logger)

        if result["has_target"]:
            categories = list({d["category"] for d in result["detections"]})
            logger.info(f"  -> HIT: {categories}")
        else:
            logger.debug(f"  -> no target")

        local_results.append({
            "pack_name": pack_name,
            "filename": filename,
            "has_target": result["has_target"],
            "detections": result["detections"],
        })

    elapsed = time.time() - t0
    logger.info(f"Rank {rank} done in {elapsed:.1f}s, hits={sum(r['has_target'] for r in local_results)}")

    dist.barrier()

    all_results = [None] * world_size
    dist.all_gather_object(all_results, local_results)

    if rank == 0:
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

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
