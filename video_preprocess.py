import cv2
import os

def split_video(video_path, out_dir, clip_sec=5, clip_idx=0):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames_per_clip = int(round(fps * clip_sec))

    os.makedirs(out_dir, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    buffer = []  # 暫存 frames

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        buffer.append(frame)

        # 只有「剛好滿 frames_per_clip」才輸出
        if len(buffer) == frames_per_clip:
            h, w = frame.shape[:2]
            out_path = os.path.join(out_dir, f"{clip_idx:03d}.mp4")
            writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

            for f in buffer:
                writer.write(f)

            writer.release()
            buffer.clear()
            clip_idx += 1

    # 注意：這裡「不處理 buffer 剩下的 frames」
    # => 不足 5 秒的片段直接丟棄

    cap.release()
    return clip_idx

# 使用
class_names = ["all_stop", "front_back_stop", "front_stop", "rightside_rightturn", "leftside_leftturn", "clear"]
class_order = ["01","02","03","04"]
# clipnames=["all_stop_01","all_stop_02","all_stop_03","all_stop_04"]
for class_name in class_names:
    clip_idx = 0
    class_dir = f"data/video/{class_name}"
    video_files = sorted([f for f in os.listdir(class_dir) if f.endswith(".mp4")])
    for video_file in video_files:
        video_path = os.path.join(class_dir, video_file)
        out_dir = f"data/clip_video/{class_name}"
        clip_idx = split_video(
            video_path,
            out_dir,
            clip_sec=5,
            clip_idx=clip_idx
        )
# for name in clipnames:
#     video_path = f"data/video/all_stop/{name}.mp4"
#     out_dir = f"data/clip_video/all_stop"
#     clip_idx = split_video(
#         video_path,
#         out_dir,
#         clip_sec=5,
#         clip_idx=clip_idx
#     )

