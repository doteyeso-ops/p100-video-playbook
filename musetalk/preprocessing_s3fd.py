"""Face bbox extraction for MuseTalk — S3FD only, no mmpose/mmcv.

The upstream module uses mmpose (RTMPose wholebody) to refine a crop box that is
itself produced by S3FD. That refinement requires mmcv, whose build fails on
Python 3.12 because pkg_resources still calls pkgutil.ImpImporter (removed in
3.12). The upstream code already falls back to the raw S3FD box whenever the
landmark box is invalid, so using the S3FD box directly is a supported path —
it simply yields a slightly looser crop, which MuseTalk resizes to 256x256.

Public API matches upstream: read_imgs, get_landmark_and_bbox, get_bbox_range,
resize_landmark, coord_placeholder.
"""
import cv2
import numpy as np
import torch
from face_detection import FaceAlignment, LandmarksType
from tqdm import tqdm

_device = "cuda" if torch.cuda.is_available() else "cpu"
_fa = FaceAlignment(LandmarksType._2D, flip_input=False, device=_device)

coord_placeholder = (0.0, 0.0, 0.0, 0.0)


def resize_landmark(landmark, w, h, new_w, new_h):
    lm = np.array(landmark, dtype=np.float32).reshape(-1, 2).copy()
    lm[:, 0] *= new_w / w
    lm[:, 1] *= new_h / h
    return lm


def read_imgs(img_list):
    frames = []
    print("reading images...")
    for p in tqdm(img_list):
        frame = cv2.imread(p)
        if frame is None:
            raise ValueError(f"could not read image: {p}")
        frames.append(frame)
    return frames


def get_bbox_range(img_list, upperbondrange=0):
    """Diagnostic helper upstream; kept so callers don't break."""
    return "bbox_shift diagnostic disabled (S3FD-only mode)"


def get_landmark_and_bbox(img_list, upperbondrange=0):
    """Return [(x1, y1, x2, y2), ...] and the loaded frames."""
    frames = read_imgs(img_list)
    if upperbondrange:
        print(f"using bbox_shift: {upperbondrange}")
    coords_list = []

    for i in tqdm(range(len(frames)), desc="face bbox"):
        frame = frames[i]
        try:
            dets = _fa.get_detections_for_batch(np.asarray([frame]))
        except Exception:
            dets = None
        d = dets[0] if dets is not None and len(dets) else None

        if d is None:
            coords_list.append(coord_placeholder)
            print(f"  frame {i}: no face detected")
            continue

        x1, y1, x2, y2 = int(d[0]), int(d[1]) + int(upperbondrange), int(d[2]), int(d[3])
        y1 = max(0, y1)

        if x2 - x1 <= 0 or y2 - y1 <= 0 or x1 < 0:
            coords_list.append(coord_placeholder)
            print(f"  frame {i}: invalid bbox {(x1, y1, x2, y2)}")
            continue

        coords_list.append((x1, y1, x2, y2))

    found = sum(1 for c in coords_list if c != coord_placeholder)
    print(f"face boxes: {found}/{len(coords_list)} frames")
    return coords_list, frames
