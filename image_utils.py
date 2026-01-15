import cv2
import numpy as np

def imread_unicode(path):
    # 支援中文路徑的讀取
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

def imwrite_unicode(path, img):
    # 支援中文路徑的儲存
    is_success, buffer = cv2.imencode(".jpg", img)
    if is_success:
        with open(path, "wb") as f:
            buffer.tofile(f)

def get_sudoku_grid(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None

    max_cnt = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(max_cnt, True)
    approx = cv2.approxPolyDP(max_cnt, 0.02 * peri, True)

    if len(approx) == 4:
        # 透視變換
        pts = approx.reshape(4, 2)
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1); rect[0] = pts[np.argmin(s)]; rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1); rect[1] = pts[np.argmin(diff)]; rect[3] = pts[np.argmax(diff)]

        dst = np.array([[0,0], [449,0], [449,449], [0,449]], dtype="float32")
        M = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(gray, M, (450, 450))
    return None

def split_cells(warped_img):
    cells = []
    step = 450 // 9
    for i in range(9):
        for j in range(9):
            cell = warped_img[i*step:(i+1)*step, j*step:(j+1)*step]
            # 裁切掉邊緣黑線
            cell = cell[5:45, 5:45]
            cells.append(cell)
    return cells