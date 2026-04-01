"""
visualize.py
从 results_detail.json 读取检测结果，抽取对应帧并绘制 bounding box，
保存可视化图片到 OUTPUT_DIR/visualize/<pack>/<video_stem>/frame_<idx>.jpg
"""

import os
import json
import argparse
import cv2

# ─── 路径配置（与 config.py 保持一致）────────────────────────────────────────
PROJECT_ROOT  = "/Data1/qwh/Front120-VideoScreening"
DATA_BASE_DIR = "/desay_h3c/CX_Collection"
OUTPUT_DIR    = os.path.join(PROJECT_ROOT, "outputs")
DETAIL_JSON   = os.path.join(OUTPUT_DIR, "results_detail.json")
VIS_DIR       = os.path.join(OUTPUT_DIR, "visualize")
# ─────────────────────────────────────────────────────────────────────────────

# 每个 category 对应的 BGR 颜色
CATEGORY_COLORS = {
    "truck":     (0,  165, 255),   # 橙色
    "turnstile": (0,  255,   0),   # 绿色
    "unknown":   (128, 128, 128),  # 灰色
}
DEFAULT_COLOR = (0, 0, 255)  # 红色（兜底）


def locate_video(pack_name: str, filename: str) -> str:
    """根据 pack_name + filename 还原视频完整路径，与 main.py 的 scan_videos 逻辑一致。"""
    parts = pack_name.split("_")
    device_dir = f"{parts[-2]}_{parts[-1]}"
    pack_path = os.path.join(DATA_BASE_DIR, device_dir, pack_name)
    for sub in sorted(os.listdir(pack_path)):
        if sub.startswith("CX"):
            candidate = os.path.join(pack_path, sub, "Front120_enc", filename)
            if os.path.isfile(candidate):
                return candidate
    raise FileNotFoundError(f"找不到视频: {pack_name}/{filename}")


def draw_detections(frame, detections: list) -> None:
    """在 frame 上原地绘制所有检测框（inplace）。"""
    h, w = frame.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["box"]]
        # 防止越界
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        category = det.get("category", "unknown")
        score    = det.get("score", 0.0)
        label    = det.get("raw_label", category)
        color    = CATEGORY_COLORS.get(category, DEFAULT_COLOR)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        text = f"{category} {score:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        bg_y1 = max(0, y1 - th - baseline - 4)
        cv2.rectangle(frame, (x1, bg_y1), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            frame, text,
            (x1 + 2, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (255, 255, 255), 1, cv2.LINE_AA,
        )

        # 在框内左上角写完整 raw_label（小字）
        cv2.putText(
            frame, label[:60],
            (x1 + 2, y1 + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38,
            color, 1, cv2.LINE_AA,
        )


def extract_and_visualize(
    pack_name: str,
    filename: str,
    detections: list,
    vis_root: str,
    dry_run: bool = False,
) -> None:
    """对一个视频文件的所有检测结果，按 frame_idx 抽帧并保存可视化图。"""
    # 按 frame_idx 分组
    frame_map: dict[int, list] = {}
    for det in detections:
        fidx = det["frame_idx"]
        frame_map.setdefault(fidx, []).append(det)

    if not frame_map:
        return

    try:
        video_path = locate_video(pack_name, filename)
    except (FileNotFoundError, OSError) as e:
        print(f"  [WARN] {e}")
        return

    video_stem = os.path.splitext(filename)[0]
    save_dir = os.path.join(vis_root, pack_name, video_stem)
    if not dry_run:
        os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [WARN] 无法打开视频: {video_path}")
        return

    target_frames = sorted(frame_map.keys())
    ptr = 0  # 指向下一个目标帧的索引

    current_idx = 0
    while ptr < len(target_frames):
        target = target_frames[ptr]
        # 跳帧：如果目标帧与当前帧差距较大，用 seek 加速
        if target - current_idx > 30:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            current_idx = target

        ret, frame = cap.read()
        if not ret:
            break

        if current_idx == target:
            dets = frame_map[target]
            draw_detections(frame, dets)

            time_sec = dets[0]["time_sec"]
            save_path = os.path.join(save_dir, f"frame_{target:06d}_{time_sec:.1f}s.jpg")
            if not dry_run:
                cv2.imwrite(save_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"  saved: {save_path}  ({len(dets)} boxes)")
            ptr += 1

        current_idx += 1

    cap.release()


def main():
    parser = argparse.ArgumentParser(description="可视化 results_detail.json 中的检测结果")
    parser.add_argument(
        "--json", default=DETAIL_JSON,
        help=f"results_detail.json 路径 (默认: {DETAIL_JSON})",
    )
    parser.add_argument(
        "--out", default=VIS_DIR,
        help=f"可视化输出根目录 (默认: {VIS_DIR})",
    )
    parser.add_argument(
        "--pack", default=None,
        help="只处理指定的 pack_name（可选，默认全部）",
    )
    parser.add_argument(
        "--video", default=None,
        help="只处理指定的视频文件名（需同时指定 --pack）",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="只打印路径，不实际写文件",
    )
    args = parser.parse_args()

    with open(args.json, encoding="utf-8") as f:
        detail: dict = json.load(f)

    total_videos = 0
    for pack_name, videos in detail.items():
        if args.pack and pack_name != args.pack:
            continue
        for filename, info in videos.items():
            if args.video and filename != args.video:
                continue
            detections = info.get("detections", [])
            if not detections:
                continue
            total_videos += 1
            print(f"[{pack_name}] {filename}  ({len(detections)} detections)")
            extract_and_visualize(
                pack_name, filename, detections,
                vis_root=args.out,
                dry_run=args.dry_run,
            )

    print(f"\n完成，共处理 {total_videos} 个视频，结果保存在: {args.out}")


if __name__ == "__main__":
    main()
