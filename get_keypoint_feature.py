# extract_arm_pose_features.py
# 功能：
# - 走訪 data/clip_video/{class}/*.mp4
# - 用 YOLOv11-pose + ByteTrack 對齊同一個人
# - 逐幀做中心對齊 + 尺度正規化 + 缺失點 forward-fill
# - 只保留手臂關節：左右肩/肘/腕 (COCO: 5,6,7,8,9,10)
# - 輸出到同資料夾同檔名：000.mp4 -> 000.npz

import os
import glob
import numpy as np
from ultralytics import YOLO

# COCO17 joints
L_SHO, R_SHO = 5, 6
L_ELB, R_ELB = 7, 8
L_WRI, R_WRI = 9, 10
L_HIP, R_HIP = 11, 12

KEEP_JOINTS = [L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI]
KEEP_NAMES  = ["l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri"]


def _safe_midpoint(xy, cf, a, b, thr):
    """兩點都>=thr 才回傳中點，否則 None"""
    if cf is None:
        return None
    if cf[a] >= thr and cf[b] >= thr:
        return (xy[a] + xy[b]) * 0.5
    return None


def _choose_center_and_scale(xy_px, cf, bbox_xyxy, thr=0.3):
    """
    center: mid-shoulder > mid-hip > bbox center
    scale : shoulder width > (mid-shoulder to mid-hip) > bbox width
    """
    mid_sho = _safe_midpoint(xy_px, cf, L_SHO, R_SHO, thr)
    mid_hip = _safe_midpoint(xy_px, cf, L_HIP, R_HIP, thr)

    # center
    if mid_sho is not None:
        center = mid_sho
    elif mid_hip is not None:
        center = mid_hip
    else:
        x1, y1, x2, y2 = bbox_xyxy
        center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)

    # scale
    scale = None
    if cf is not None and cf[L_SHO] >= thr and cf[R_SHO] >= thr:
        scale = float(np.linalg.norm(xy_px[L_SHO] - xy_px[R_SHO]))
    if (scale is None or scale < 1e-6) and (mid_sho is not None) and (mid_hip is not None):
        scale = float(np.linalg.norm(mid_sho - mid_hip))
    if scale is None or scale < 1e-6:
        x1, y1, x2, y2 = bbox_xyxy
        scale = float(max(x2 - x1, 1.0))

    return center.astype(np.float32), float(max(scale, 1e-6))


def _forward_fill_nan(x):
    """
    沿時間軸 forward-fill NaN
    x: (T, J, C)
    """
    T = x.shape[0]
    for t in range(1, T):
        nan_mask = np.isnan(x[t])
        x[t][nan_mask] = x[t - 1][nan_mask]
    # 若第一幀就 NaN，最後補 0
    x[np.isnan(x)] = 0.0
    return x


def extract_one_video(
    model,
    video_path,
    out_path,
    conf_thr=0.3,
    tracker_cfg="bytetrack.yaml",
    choose_first="largest_bbox",   # 或 "centered"
):
    """
    輸出 .npz 內容：
    - feat:      (T, 6, 5)  [x,y,conf,dx,dy]
    - kpts_norm: (T, 6, 2)
    - conf:      (T, 6)
    ++
    - mask:      (T, 6)
    - keep_joints / keep_names
    """
    kpts_list = []
    conf_list = []
    bbox_list = []
    mask_list = []

    target_id = None
    prev_valid = None  # (xy, cf, bb)

    # 逐幀追蹤（persist=True 讓 tracker 保留ID）
    for r in model.track(
        source=video_path,
        stream=True,
        persist=True,
        tracker=tracker_cfg,
        verbose=False,
    ):
        if r.boxes is None or r.keypoints is None or r.keypoints.xy is None:
            # 沒偵測到：用上一幀carry-forward，沒有就填空
            if prev_valid is None:
                kpts_list.append(np.full((17, 2), np.nan, dtype=np.float32))
                conf_list.append(np.zeros((17,), dtype=np.float32))
                bbox_list.append(np.array([0, 0, 1, 1], dtype=np.float32))
                mask_list.append(np.zeros((17,), dtype=bool))
            else:
                xy, cf, bb = prev_valid
                kpts_list.append(xy.copy())
                conf_list.append(cf.copy())
                bbox_list.append(bb.copy())
                mask_list.append(cf >= conf_thr)
            continue

        xy_all = r.keypoints.xy.cpu().numpy().astype(np.float32)  # (N,17,2)

        if getattr(r.keypoints, "conf", None) is not None and r.keypoints.conf is not None:
            cf_all = r.keypoints.conf.cpu().numpy().astype(np.float32)  # (N,17)
        else:
            cf_all = np.ones((xy_all.shape[0], 17), dtype=np.float32)

        xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32)  # (N,4)

        ids = None
        if getattr(r.boxes, "id", None) is not None and r.boxes.id is not None:
            ids = r.boxes.id.cpu().numpy().astype(int)  # (N,)

        # 決定第一幀的 target_id
        if target_id is None:
            if choose_first == "centered":
                # 取 bbox 中心最靠近畫面中心的那個人
                # 注意：這裡用 bbox 中心，不需要 frame 尺寸（相對比較就行）
                centers = np.stack([(xyxy[:, 0] + xyxy[:, 2]) * 0.5,
                                    (xyxy[:, 1] + xyxy[:, 3]) * 0.5], axis=1)
                # 用 bbox 大小當作粗略權重也可以；這裡純中心距離
                # 以 bbox centers 的平均作為「畫面中心」近似（不依賴影片解析度）
                approx_center = centers.mean(axis=0)
                d = np.sum((centers - approx_center) ** 2, axis=1)
                best = int(np.argmin(d))
            else:
                # 預設：取 bbox 面積最大者
                areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
                best = int(np.argmax(areas))

            target_id = int(ids[best]) if ids is not None else best

        # 這幀選出 target 對應 row
        sel = None
        if ids is not None:
            idxs = np.where(ids == target_id)[0]
            if len(idxs) > 0:
                sel = int(idxs[0])
        else:
            # 沒有 track id 的情況：退化成每幀都取最大 bbox
            areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
            sel = int(np.argmax(areas))

        if sel is None:
            # target 不見：用上一幀
            if prev_valid is None:
                kpts_list.append(np.full((17, 2), np.nan, dtype=np.float32))
                conf_list.append(np.zeros((17,), dtype=np.float32))
                bbox_list.append(np.array([0, 0, 1, 1], dtype=np.float32))
                mask_list.append(np.zeros((17,), dtype=bool))
            else:
                xy, cf, bb = prev_valid
                kpts_list.append(xy.copy())
                conf_list.append(cf.copy())
                bbox_list.append(bb.copy())
                mask_list.append(cf >= conf_thr)
            continue

        xy = xy_all[sel]   # (17,2)
        cf = cf_all[sel]   # (17,)
        bb = xyxy[sel]     # (4,)

        prev_valid = (xy, cf, bb)

        kpts_list.append(xy)
        conf_list.append(cf)
        bbox_list.append(bb)
        mask_list.append(cf >= conf_thr)

    # 堆疊成序列
    kpts = np.stack(kpts_list, axis=0)  # (T,17,2)
    conf = np.stack(conf_list, axis=0)  # (T,17)
    bbox = np.stack(bbox_list, axis=0)  # (T,4)
    mask = np.stack(mask_list, axis=0)  # (T,17)

    # conf<thr 的點設 NaN，之後 forward-fill
    kpts_nan = kpts.copy()
    for t in range(kpts_nan.shape[0]):
        bad = conf[t] < conf_thr
        kpts_nan[t, bad, :] = np.nan

    # 中心對齊+尺度正規化（逐幀）
    T, J, _ = kpts_nan.shape
    kpts_norm = np.full_like(kpts_nan, np.nan, dtype=np.float32)

    for t in range(T):
        center, scale = _choose_center_and_scale(kpts[t], conf[t], bbox[t], thr=conf_thr)
        kpts_norm[t] = (kpts_nan[t] - center) / scale

    # 缺失點處理：forward-fill
    kpts_norm = _forward_fill_nan(kpts_norm)

    # 速度特徵（dx,dy）
    vel = np.zeros_like(kpts_norm, dtype=np.float32)  # (T,17,2)
    vel[1:] = kpts_norm[1:] - kpts_norm[:-1]

    # 只保留手臂 joints
    kpts_norm_arm = kpts_norm[:, KEEP_JOINTS, :]  # (T,6,2)
    conf_arm      = conf[:, KEEP_JOINTS]          # (T,6)
    mask_arm      = mask[:, KEEP_JOINTS]          # (T,6)
    vel_arm       = vel[:, KEEP_JOINTS, :]        # (T,6,2)

    # 組合特徵：[x,y,conf,dx,dy]
    feat = np.zeros((T, len(KEEP_JOINTS), 5), dtype=np.float32)
    feat[:, :, 0:2] = kpts_norm_arm
    feat[:, :, 2]   = conf_arm
    feat[:, :, 3:5] = vel_arm

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        feat=feat,                       # (T,6,5)
        kpts_norm=kpts_norm_arm,         # (T,6,2)
        conf=conf_arm,                   # (T,6)
        mask=mask_arm,                   # (T,6)
        keep_joints=np.array(KEEP_JOINTS, dtype=np.int32),
        keep_names=np.array(KEEP_NAMES),
        video=os.path.basename(video_path),
        conf_thr=np.float32(conf_thr),
    )


def main():
    # 修改成你實際的 YOLOv11 pose 權重
    model = YOLO("yolo11m-pose.pt")

    root = "data/clip_video"
    video_paths = sorted(glob.glob(os.path.join(root, "*", "*.mp4")))

    for vp in video_paths:
        out_path = os.path.splitext(vp)[0] + ".npz"  # 同資料夾同檔名
        if os.path.exists(out_path):
            continue
        print("Processing:", vp)
        extract_one_video(
            model=model,
            video_path=vp,
            out_path=out_path,
            conf_thr=0.3,
            tracker_cfg="bytetrack.yaml",
            choose_first="largest_bbox",  # 多人情境可改 "centered"
        )

if __name__ == "__main__":
    main()
