"""Learn a new simulator board directly from an overhead photo or video (saves to fpv/boards.json).

Usage:
    python -m fpv.board_learn --input overhead.mp4 --name pink_s --lane 9.8
"""
import argparse
import json
import math
import os
import cv2
import numpy as np

BOARDS_PATH = os.path.join(os.path.dirname(__file__), "boards.json")


def _warp_board(img):
    """Find the rectangular board in `img` and warp it to a landscape 1000-px-wide top-down view."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    pink = ((hsv[..., 0] > 140) | (hsv[..., 0] < 18)) & (hsv[..., 1] > 50) & (hsv[..., 2] > 100)
    white = (hsv[..., 1] < 35) & (hsv[..., 2] > 180)
    mask = pink if pink.sum() > white.sum() else white
    mask = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    board = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(board) < 0.08 * img.shape[0] * img.shape[1]:
        return None
    peri = cv2.arcLength(board, True)
    approx = cv2.approxPolyDP(board, 0.03 * peri, True).reshape(-1, 2).astype(np.float32)
    if len(approx) != 4:
        approx = cv2.boxPoints(cv2.minAreaRect(board)).astype(np.float32)
    s, d = approx.sum(1), np.diff(approx, axis=1).ravel()
    src = np.array([approx[np.argmin(s)], approx[np.argmin(d)], approx[np.argmax(s)], approx[np.argmax(d)]], np.float32)
    w_px = 0.5 * (np.linalg.norm(src[1] - src[0]) + np.linalg.norm(src[2] - src[3]))
    h_px = 0.5 * (np.linalg.norm(src[3] - src[0]) + np.linalg.norm(src[2] - src[1]))
    W_out, H_out = 1000, int(round(1000 * min(w_px, h_px) / max(w_px, h_px)))
    if h_px > w_px:
        dst = np.array([[0, H_out], [0, 0], [W_out, 0], [W_out, H_out]], np.float32)
    else:
        dst = np.array([[0, 0], [W_out, 0], [W_out, H_out], [0, H_out]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (W_out, H_out))


def _clean_warped_board(path):
    """Warp an image (or multiple frames of an overhead video, median-blended to erase the moving car)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image {path}")
        return _warp_board(img)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {path}")
    n = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    idxs = np.linspace(min(15, n - 1), max(0, n - 15), min(9, n)).astype(int)
    warped = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            w = _warp_board(fr)
            if w is not None:
                warped.append(w)
    cap.release()
    if not warped:
        raise RuntimeError(f"No valid board frames in {path}")
    # Pick target height from median and resize slightly jittered warps before median-blending
    h_med = int(np.median([w.shape[0] for w in warped]))
    w_med = warped[0].shape[1]
    aligned = [cv2.resize(w, (w_med, h_med)) for w in warped if abs(w.shape[0] - h_med) < 40]
    return np.median(np.stack(aligned, 0), axis=0).astype(np.uint8) if len(aligned) >= 3 else aligned[0]


def trace_board(path, lane_cm=9.8, preview_path=None):
    """Perspective-rectify a rectangular board and trace its dashed centerline into a boards.json entry."""
    warped = _clean_warped_board(path)

    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ker) > 22
    dark[:8, :] = dark[-8:, :] = dark[:, :8] = dark[:, -8:] = False
    n, lab, st, cent = cv2.connectedComponentsWithStats(dark.astype(np.uint8))

    dashes, solid_mask = [], np.zeros_like(dark, dtype=np.uint8)
    for i in range(1, n):
        area = st[i, cv2.CC_STAT_AREA]
        bw, bh = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        diag = math.hypot(bw, bh)
        if diag > 160:
            solid_mask[lab == i] = 255
        elif 16 <= diag <= 125 and 40 <= area <= 950 and (area / max(diag, 1.0) < 14.0):
            # Sample midpoint along component pixels (handles curved corner dashes accurately!)
            ys_c, xs_c = np.nonzero(lab == i)
            dashes.append((float(np.mean(xs_c)), float(np.mean(ys_c)), diag))

    dist_to_solid = cv2.distanceTransform(255 - solid_mask, cv2.DIST_L2, 5)
    lane_pxs = [float(dist_to_solid[int(round(y)), int(round(x))]) for x, y, _ in dashes]
    lane_px = float(np.median(lane_pxs))
    dashes = [(x, y, dg) for (x, y, dg), lp in zip(dashes, lane_pxs) if 0.55 * lane_px <= lp <= 1.55 * lane_px]

    pts = np.array([[x, y] for x, y, _ in dashes], np.float64)
    keep = []
    for p in pts:
        if all(np.linalg.norm(p - q) > 15 for q in keep):
            keep.append(p)
    pts = np.array(keep)
    used = np.zeros(len(pts), bool)
    cur = int(np.argmin(pts[:, 0] + pts[:, 1]))
    order = [cur]
    used[cur] = True
    while not used.all():
        d2 = np.linalg.norm(pts - pts[cur], axis=1)
        d2[used] = 1e9
        nxt = int(np.argmin(d2))
        if d2[nxt] > 180:
            break
        order.append(nxt)
        used[nxt] = True
        cur = nxt
    loop = pts[order]
    x, y = loop[:, 0], loop[:, 1]
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        loop = loop[::-1]

    scale = float(lane_cm) / lane_px
    loop_cm = (loop - loop.min(0) + 15.0 / scale) * scale
    dash_cm = float(np.median([dg for _, _, dg in dashes])) * scale
    period_cm = float(np.median(np.linalg.norm(np.roll(loop, -1, 0) - loop, axis=1) * scale))

    if preview_path:
        vis = warped.copy()
        cv2.polylines(vis, [loop.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 255), 3, cv2.LINE_AA)
        for px, py in loop:
            cv2.circle(vis, (int(px), int(py)), 6, (0, 255, 0), -1)
        cv2.imwrite(preview_path, vis)

    return dict(
        lane=round(float(lane_cm), 1),
        dash=round(min(dash_cm, period_cm * 0.65), 1),
        period=round(period_cm, 1),
        points=[[round(float(px), 1), round(float(py), 1)] for px, py in loop_cm],
    )


def save_board(name, entry, boards_path=BOARDS_PATH):
    with open(boards_path, encoding="utf-8") as f:
        boards = json.load(f)
    boards[name] = entry
    with open(boards_path, "w", encoding="utf-8") as f:
        json.dump(boards, f)
    return boards_path


def main():
    ap = argparse.ArgumentParser(description="Learn a board layout from an overhead photo/video into fpv/boards.json.")
    ap.add_argument("--input", required=True, help="overhead photo or video path")
    ap.add_argument("--name", required=True, help="board name to save in fpv/boards.json")
    ap.add_argument("--lane", type=float, default=9.8, help="lane width in cm")
    ap.add_argument("--preview", default=None, help="optional preview PNG path")
    a = ap.parse_args()
    entry = trace_board(a.input, lane_cm=a.lane, preview_path=a.preview)
    save_board(a.name, entry)
    print(f"Saved board '{a.name}' ({len(entry['points'])} points, lane={entry['lane']}cm, period={entry['period']}cm) to {BOARDS_PATH}")


if __name__ == "__main__":
    main()
