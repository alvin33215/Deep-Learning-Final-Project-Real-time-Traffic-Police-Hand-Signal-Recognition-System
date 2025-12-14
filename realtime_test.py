# realtime_gesture_realsense_lstm.py
# 即時辨識（攝影機輸入）- 防閃爍穩定版
#
# 特性：
# - YOLOv11-pose + ByteTrack
# - 只用肩/肘/腕 (6 joints)
# - 正規化 + 速度
# - LSTM 滑動視窗
# - **防閃爍顯示（只有真的改變才更新）**
#
# 依賴：
#   pip install ultralytics torch numpy opencv-python
#   pip install pyrealsense2  # 若使用 D415

import time
import collections
import numpy as np
import cv2
import torch
import torch.nn as nn
from ultralytics import YOLO


# ============================
# 固定類別順序（需與訓練一致）
# ============================
class_names = [
    "all_stop",
    "front_back_stop",
    "front_stop",
    "rightside_rightturn",
    "leftside_leftturn",
    "clear",
]


# ============================
# COCO17 joints（只留手臂）
# ============================
L_SHO, R_SHO = 5, 6
L_ELB, R_ELB = 7, 8
L_WRI, R_WRI = 9, 10
L_HIP, R_HIP = 11, 12
KEEP_JOINTS = [L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI]


# ============================
# LSTM model（與訓練一致）
# ============================
class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden, num_classes, layers, dropout, bidirectional):
        super().__init__()
        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_dim,
            hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )
        out_dim = hidden * (2 if bidirectional else 1)
        self.fc = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, num_classes),
        )

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)
        if self.bidirectional:
            h = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            h = h_n[-1]
        return self.fc(h)


# ============================
# 特徵處理工具
# ============================
def _safe_midpoint(xy, cf, a, b, thr):
    if cf[a] >= thr and cf[b] >= thr:
        return (xy[a] + xy[b]) * 0.5
    return None


def _choose_center_and_scale(xy, cf, bbox, thr):
    mid_sho = _safe_midpoint(xy, cf, L_SHO, R_SHO, thr)
    mid_hip = _safe_midpoint(xy, cf, L_HIP, R_HIP, thr)

    if mid_sho is not None:
        center = mid_sho
    elif mid_hip is not None:
        center = mid_hip
    else:
        x1, y1, x2, y2 = bbox
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32)

    if cf[L_SHO] >= thr and cf[R_SHO] >= thr:
        scale = np.linalg.norm(xy[L_SHO] - xy[R_SHO])
    elif mid_sho is not None and mid_hip is not None:
        scale = np.linalg.norm(mid_sho - mid_hip)
    else:
        x1, y1, x2, y2 = bbox
        scale = max(x2 - x1, 1.0)

    return center, max(scale, 1e-6)


def extract_arm_feat(xy17, cf17, bbox, prev_arm, conf_thr):
    center, scale = _choose_center_and_scale(xy17, cf17, bbox, conf_thr)
    kpts = (xy17 - center) / scale
    kpts[cf17 < conf_thr] = np.nan

    arm = kpts[KEEP_JOINTS]
    conf = cf17[KEEP_JOINTS]

    if prev_arm is None:
        prev_arm = np.zeros((6, 2), np.float32)

    nan_mask = np.isnan(arm)
    arm[nan_mask] = prev_arm[nan_mask]

    vel = arm - prev_arm

    feat = np.zeros((6, 5), np.float32)
    feat[:, :2] = arm
    feat[:, 2] = conf
    feat[:, 3:] = vel

    return feat, arm


# ============================
# 攝影機
# ============================
def make_capture(use_realsense=True):
    if use_realsense:
        import pyrealsense2 as rs
        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        pipe.start(cfg)

        def read():
            frames = pipe.wait_for_frames()
            c = frames.get_color_frame()
            return None if not c else np.asanyarray(c.get_data())

        def release():
            pipe.stop()

        return read, release
    else:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

        def read():
            ret, f = cap.read()
            return f if ret else None

        def release():
            cap.release()

        return read, release


# ============================
# Main
# ============================
def main():
    USE_REALSENSE = True
    YOLO_WEIGHTS = "yolo11n-pose.pt"
    CKPT = "checkpoints/best_lstm.pt"

    WINDOW = 30
    STRIDE = 5
    CONF_THR = 0.3

    # ===== 防閃爍參數 =====
    HOLD_FRAMES = 10
    CHANGE_NEED = 3
    MIN_PROB = 0.6

    device = "cuda" if torch.cuda.is_available() else "cpu"

    yolo = YOLO(YOLO_WEIGHTS)

    ckpt = torch.load(CKPT, map_location=device)
    cfg = ckpt["cfg"]
    model = LSTMClassifier(
        input_dim=30,
        hidden=cfg["hidden"],
        num_classes=len(class_names),
        layers=cfg["layers"],
        dropout=cfg["dropout"],
        bidirectional=cfg["bidirectional"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    read_cam, release_cam = make_capture(USE_REALSENSE)

    feat_buf = collections.deque(maxlen=WINDOW)
    pred_hist = collections.deque(maxlen=7)
    prev_arm = None
    target_id = None

    shown_label = "..."
    shown_prob = 0.0
    last_change = -9999
    cand_id = None
    cand_cnt = 0

    frame_idx = 0

    try:
        while True:
            frame = read_cam()
            if frame is None:
                continue

            res = yolo.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)[0]

            if res.boxes is not None and len(res.boxes) > 0:
                xy = res.keypoints.xy.cpu().numpy()
                cf = res.keypoints.conf.cpu().numpy()
                bb = res.boxes.xyxy.cpu().numpy()
                ids = res.boxes.id.cpu().numpy() if res.boxes.id is not None else None

                if target_id is None:
                    target_id = ids[0] if ids is not None else 0

                sel = np.where(ids == target_id)[0][0] if ids is not None else 0
                feat, prev_arm = extract_arm_feat(xy[sel], cf[sel], bb[sel], prev_arm, CONF_THR)
                feat_buf.append(feat)
            else:
                feat_buf.append(np.zeros((6, 5), np.float32))

            if len(feat_buf) == WINDOW and frame_idx % STRIDE == 0:
                seq = np.stack(feat_buf).reshape(WINDOW, -1)
                x = torch.from_numpy(seq[None]).to(device)
                l = torch.tensor([WINDOW]).to(device)

                with torch.no_grad():
                    prob = torch.softmax(model(x, l), 1)[0].cpu().numpy()

                pid = prob.argmax()
                p = prob[pid]
                pred_hist.append((pid, p))

                votes = {}
                for i, _ in pred_hist:
                    votes[i] = votes.get(i, 0) + 1
                sid = max(votes.items(), key=lambda x: x[1])[0]
                sp = max(pp for i, pp in pred_hist if i == sid)

                if sp >= MIN_PROB and frame_idx - last_change >= HOLD_FRAMES:
                    if cand_id != sid:
                        cand_id, cand_cnt = sid, 1
                    else:
                        cand_cnt += 1

                    if cand_cnt >= CHANGE_NEED:
                        shown_label = class_names[sid]
                        shown_prob = sp
                        last_change = frame_idx
                        cand_id, cand_cnt = None, 0
                else:
                    cand_id, cand_cnt = None, 0

            cv2.putText(frame, f"{shown_label} ({shown_prob:.2f})",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 255, 0), 3)

            cv2.imshow("Realtime Gesture (Stable)", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

            frame_idx += 1

    finally:
        release_cam()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
