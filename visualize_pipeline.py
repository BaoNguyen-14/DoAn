"""
Trực quan hóa Pipeline ANPR (Automatic Number Plate Recognition).

Hiển thị từng bước xử lý biển số xe dưới dạng subplot matplotlib:
  1. Ảnh gốc                - Xe trước camera
  2. CLAHE                  - Ảnh tăng tương phản (LAB → CLAHE kênh L)
  3. Grayscale (HSV Value)  - Ảnh xám (kênh V từ HSV)
  4. Maximize Contrast      - TopHat + BlackHat tăng tương phản
  5. Gaussian Blur          - Làm mịn Gauss 5×5
  6. Adaptive Threshold     - Ảnh nhị phân
  7. Canny + Dilate         - Phát hiện biên
  8. Contours               - Vẽ contour biển số (4 đỉnh)
  9. Perspective Transform  - Biển số đã crop + xoay + phóng to 3×
  10. Character Segmentation - Từng ký tự tách ra
  11. HOG Visualization      - Gradient hướng (mô phỏng)
  12. KNN Result             - Kết quả nhận diện

Sử dụng:
    python visualize_pipeline.py <đường_dẫn_ảnh>
    python visualize_pipeline.py          # Dùng webcam chụp 1 frame

Output:
    - Hiển thị figure matplotlib
    - Lưu file anpr_pipeline.png
"""

import cv2
import numpy as np
import math
import sys
import os

# Thêm thư mục hiện tại vào path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from plate_recognition import Preprocess
from plate_recognition.char_segmenter import CharSegmenter
from plate_recognition.knn_recognizer import KNNRecognizer
from camera_manager import color_correct

# ── Thông số (giống plate_processor.py) ──────────────────────────
IMG_W, IMG_H = 1280, 720
PLATE_RATIO_MIN = 1.0
PLATE_RATIO_MAX = 7.0
PLATE_AREA_MIN = 0.002
PLATE_AREA_MAX = 0.30
MIN_CHARS = 3
DETECT_SCALES = [1.0, 1.5]  # Khớp plate_processor.py (bỏ 0.65: ảnh nhỏ hơn gốc giảm độ chính xác)

# ── Kích thước ảnh ký tự (khớp model pkl) ────────────────────────
RESIZED_CHAR_W = 64
RESIZED_CHAR_H = 64


def compute_hog_visualization(char_img, cell_size=8, nbins=9):
    """
    Tạo ảnh trực quan HOG (Histogram of Oriented Gradients) cho 1 ký tự.
    Vẽ các vector gradient theo hướng chủ đạo trong mỗi cell.
    """
    h, w = char_img.shape[:2]
    if len(char_img.shape) == 3:
        gray = cv2.cvtColor(char_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = char_img.copy()

    gray = np.float32(gray) / 255.0

    # Tính gradient
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    mag, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)

    # Tạo ảnh visualization
    vis = np.zeros((h, w, 3), dtype=np.uint8)

    n_cells_y = h // cell_size
    n_cells_x = w // cell_size

    for cy in range(n_cells_y):
        for cx in range(n_cells_x):
            y1 = cy * cell_size
            y2 = y1 + cell_size
            x1 = cx * cell_size
            x2 = x1 + cell_size

            cell_mag = mag[y1:y2, x1:x2]
            cell_angle = angle[y1:y2, x1:x2]

            # Histogram cho cell này
            hist = np.zeros(nbins)
            for b in range(nbins):
                a_low = b * (180.0 / nbins)
                a_high = (b + 1) * (180.0 / nbins)
                mask = ((cell_angle % 180) >= a_low) & ((cell_angle % 180) < a_high)
                hist[b] = cell_mag[mask].sum()

            # Vẽ hướng gradient chủ đạo
            center_x = x1 + cell_size // 2
            center_y = y1 + cell_size // 2
            max_mag = hist.max()
            if max_mag > 0:
                hist /= max_mag

            for b in range(nbins):
                if hist[b] < 0.2:
                    continue
                a_rad = (b * (180.0 / nbins) + 90) * math.pi / 180.0
                dx = int(cell_size * 0.4 * math.cos(a_rad) * hist[b])
                dy = int(cell_size * 0.4 * math.sin(a_rad) * hist[b])
                intensity = int(255 * hist[b])
                color = (0, intensity, intensity)  # Vàng-xanh gradient
                cv2.line(vis,
                         (center_x - dx, center_y - dy),
                         (center_x + dx, center_y + dy),
                         color, 1, cv2.LINE_AA)

    return vis


def run_pipeline(image_path=None):
    """
    Chạy toàn bộ pipeline ANPR và thu thập ảnh trung gian ở mỗi bước.

    Returns:
        list of (step_name, image, description) tuples
    """
    steps = []  # Danh sách (tên_bước, ảnh, mô_tả)

    # ── Bước 0: Đọc ảnh ─────────────────────────────────────────
    if image_path:
        img_original = cv2.imread(image_path)
        if img_original is None:
            print(f"❌ Không đọc được ảnh: {image_path}")
            sys.exit(1)
    else:
        # Dùng CameraManager (PiCamera2) chụp 1 frame
        from camera_manager import init_camera
        cam = init_camera()
        if cam.available:
            img_original = cam.capture_frame()
            cam.cleanup()
        else:
            print("❌ Không mở được PiCamera2")
            sys.exit(1)

    steps.append(("Ảnh gốc", img_original.copy(), "Xe trước camera"))

    # ── Bước 1: CLAHE Color Correction ──────────────────────────
    img_clahe = color_correct(img_original.copy())
    steps.append(("CLAHE", img_clahe.copy(), "Ảnh tăng tương phản\n(LAB → CLAHE kênh L)"))

    # Resize chuẩn
    img = cv2.resize(img_clahe, (IMG_W, IMG_H))

    # ── Bước 2: Grayscale (HSV Value channel) ───────────────────
    imgGrayscale = Preprocess.extractValue(img)
    steps.append(("Grayscale (HSV Value)", imgGrayscale.copy(), "Ảnh xám\n(kênh V từ HSV)"))

    # ── Bước 3: Maximize Contrast (TopHat - BlackHat) ───────────
    imgMaxContrast = Preprocess.maximizeContrast(imgGrayscale)
    steps.append(("Maximize Contrast", imgMaxContrast.copy(),
                  "TopHat + BlackHat\ntăng tương phản"))

    # ── Bước 4: Gaussian Blur ───────────────────────────────────
    imgBlurred = cv2.GaussianBlur(imgMaxContrast,
                                   Preprocess.GAUSSIAN_SMOOTH_FILTER_SIZE, 0)
    steps.append(("Gaussian Blur", imgBlurred.copy(), "Làm mịn Gauss 5×5"))

    # ── Bước 5: Adaptive Threshold ──────────────────────────────
    imgThresh = cv2.adaptiveThreshold(
        imgBlurred, 255.0,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
        Preprocess.ADAPTIVE_THRESH_BLOCK_SIZE,
        Preprocess.ADAPTIVE_THRESH_WEIGHT
    )
    steps.append(("Adaptive Threshold", imgThresh.copy(), "Ảnh nhị phân"))

    # ── Bước 6: Canny Edge + Dilate ─────────────────────────────
    canny = cv2.Canny(imgThresh, 250, 255)
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(canny, kernel, iterations=1)
    steps.append(("Canny + Dilate", dilated.copy(), "Phát hiện biên"))

    # ── Bước 7: Contours — tìm biển số ──────────────────────────
    contours_all, _ = cv2.findContours(dilated, cv2.RETR_TREE,
                                        cv2.CHAIN_APPROX_SIMPLE)
    contours_sorted = sorted(contours_all, key=cv2.contourArea, reverse=True)[:30]

    img_contours = img.copy()
    plate_approx = None
    area_s = IMG_W * IMG_H

    for c in contours_sorted:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.06 * peri, True)
        if not (4 <= len(approx) <= 6):  # Khớp plate_detector.py: 4-6 góc
            continue
        bx, by, bw, bh = cv2.boundingRect(approx)
        if bh == 0:
            continue
        ratio = bw / bh
        plate_area = (bw * bh) / area_s
        if PLATE_RATIO_MIN <= ratio <= PLATE_RATIO_MAX and \
           PLATE_AREA_MIN <= plate_area <= PLATE_AREA_MAX:
            plate_approx = approx
            # Vẽ contour biển số lên ảnh
            cv2.drawContours(img_contours, [approx], -1, (0, 255, 0), 3)
            cv2.putText(img_contours, "Plate",
                        (bx, by - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)
            break

    # Vẽ thêm các contour khác (xám nhạt) để so sánh
    for c in contours_sorted[:10]:
        peri = cv2.arcLength(c, True)
        approx_c = cv2.approxPolyDP(c, 0.06 * peri, True)
        if plate_approx is not None and np.array_equal(approx_c, plate_approx):
            continue
        cv2.drawContours(img_contours, [approx_c], -1, (100, 100, 100), 1)

    steps.append(("Contours", img_contours.copy(),
                  "Vẽ contour biển số\n(xanh = biển số)"))

    # ── Bước 8–12: Chỉ tiếp tục nếu tìm thấy biển số ──────────
    if plate_approx is None:
        # Không tìm thấy biển số → thêm placeholder
        h_placeholder = 200
        w_placeholder = 400
        blank = np.zeros((h_placeholder, w_placeholder, 3), dtype=np.uint8)
        cv2.putText(blank, "Khong tim thay", (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(blank, "bien so!", (90, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        steps.append(("Perspective Transform", blank, "Không tìm thấy biển số"))
        steps.append(("Character Segmentation", blank.copy(), "—"))
        steps.append(("HOG Visualization", blank.copy(), "—"))
        steps.append(("KNN Result", blank.copy(), "—"))
        return steps

    # ── Bước 8: Perspective Transform (crop + xoay + zoom 3×) ───
    pts = sorted(plate_approx[:, 0].tolist(), key=lambda p: p[1], reverse=True)
    (px1, py1), (px2, py2) = pts[0], pts[1]
    ke = abs(px1 - px2)
    doi = abs(py1 - py2)
    angle = math.atan(doi / ke) * (180.0 / math.pi) if ke != 0 else 0

    mask = np.zeros(imgGrayscale.shape, np.uint8)
    cv2.drawContours(mask, [plate_approx], 0, 255, -1)
    rx, ry = np.where(mask == 255)
    topx, topy = int(np.min(rx)), int(np.min(ry))
    botx, boty = int(np.max(rx)), int(np.max(ry))

    roi = img[topx:botx, topy:boty].copy()
    imgThreshROI = imgThresh[topx:botx, topy:boty].copy()

    if roi.size > 0:
        ptCenter = ((botx - topx) / 2, (boty - topy) / 2)
        sign = -1 if px1 < px2 else 1
        rotMat = cv2.getRotationMatrix2D(ptCenter, sign * angle, 1.0)
        warp_size = (boty - topy, botx - topx)
        roi = cv2.warpAffine(roi, rotMat, warp_size)
        imgThreshROI = cv2.warpAffine(imgThreshROI, rotMat, warp_size)

        # Phóng to 3×
        roi = cv2.resize(roi, (0, 0), fx=3, fy=3)
        imgThreshROI = cv2.resize(imgThreshROI, (0, 0), fx=3, fy=3)

    steps.append(("Perspective Transform", roi.copy(),
                  "Biển số đã crop\nxoay + phóng to 3×"))

    # ── Bước 9: Character Segmentation ──────────────────────────
    segmenter = CharSegmenter(debug=False)
    char_results = segmenter.segment(imgThreshROI, roi)

    img_seg = roi.copy()
    for i, (char_img, (cx, cy, cw, ch)) in enumerate(char_results):
        cv2.rectangle(img_seg, (cx, cy), (cx + cw, cy + ch), (0, 255, 0), 2)
        cv2.putText(img_seg, str(i + 1), (cx, cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    steps.append(("Character Segmentation", img_seg.copy(),
                  f"Từng ký tự ({len(char_results)} ký tự)"))

    # ── Bước 10: HOG Visualization ──────────────────────────────
    if char_results:
        # Tạo HOG cho từng ký tự và ghép ngang
        hog_images = []
        for char_img, _ in char_results:
            # Resize ký tự lên cho dễ nhìn
            char_big = cv2.resize(char_img, (64, 64))
            hog_vis = compute_hog_visualization(char_big, cell_size=8, nbins=9)
            # Vẽ viền
            cv2.rectangle(hog_vis, (0, 0), (63, 63), (60, 60, 60), 1)
            hog_images.append(hog_vis)

        # Ghép các ảnh HOG ngang
        if hog_images:
            # Thêm khoảng trống giữa các ký tự
            padding = np.zeros((64, 4, 3), dtype=np.uint8)
            combined = []
            for i, h_img in enumerate(hog_images):
                combined.append(h_img)
                if i < len(hog_images) - 1:
                    combined.append(padding)
            img_hog = np.hstack(combined)
        else:
            img_hog = np.zeros((64, 200, 3), dtype=np.uint8)
    else:
        img_hog = np.zeros((64, 200, 3), dtype=np.uint8)
        cv2.putText(img_hog, "N/A", (70, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    steps.append(("HOG Visualization", img_hog, "Visualization gradient\ntừng ký tự"))

    # ── Bước 11: KNN Result ─────────────────────────────────────
    # Load model
    recognizer = KNNRecognizer(k=3)
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'knn_plate_model.pkl')
    model_loaded = False
    if os.path.exists(model_path):
        model_loaded = recognizer.load_pkl_model(model_path)

    if model_loaded and char_results:
        h_roi = roi.shape[0]
        first_line = ""
        second_line = ""
        confidences = []
        char_predictions = []

        for char_img, (cx, cy, cw, ch) in char_results:
            char, conf = recognizer.predict(char_img)
            confidences.append(conf)
            char_predictions.append(char)
            if cy < h_roi / 2:
                first_line += char
            else:
                second_line += char

        plate_str = (first_line + "-" + second_line).strip("-")
        avg_conf = sum(confidences) / len(confidences) if confidences else 0

        # Tạo ảnh kết quả
        result_h = 180
        result_w = max(500, len(plate_str) * 45 + 60)
        img_result = np.zeros((result_h, result_w, 3), dtype=np.uint8)
        img_result[:] = (30, 30, 30)  # Nền xám đậm

        # Vẽ biển số
        cv2.putText(img_result, f'"{plate_str}"', (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

        # Vẽ confidence
        cv2.putText(img_result, f"Confidence: {avg_conf:.1f}%", (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)

        # Vẽ từng ký tự
        char_str = "  ".join(char_predictions)
        cv2.putText(img_result, char_str, (20, 155),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 255), 1)

        steps.append(("KNN Result", img_result,
                      f'Kết quả: "{plate_str}"\nConf: {avg_conf:.1f}%'))
    else:
        img_result = np.zeros((120, 400, 3), dtype=np.uint8)
        img_result[:] = (30, 30, 30)
        if not model_loaded:
            cv2.putText(img_result, "Model not found!", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(img_result, "knn_plate_model.pkl", (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)
        else:
            cv2.putText(img_result, "No chars found", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        steps.append(("KNN Result", img_result, "Không nhận diện được"))

    return steps


def visualize(steps, save_path="anpr_pipeline.png"):
    """
    Trực quan hóa tất cả các bước bằng matplotlib.

    Args:
        steps: list of (step_name, image, description)
        save_path: đường dẫn lưu ảnh output
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # Dùng backend chạy ngầm (Headless), không cần màn hình GUI
    except Exception:
        pass

    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    n = len(steps)
    cols = 4
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(22, rows * 4.5))
    fig.patch.set_facecolor('#1a1a2e')

    # Tiêu đề chính
    fig.suptitle("ANPR Pipeline Visualization",
                 fontsize=22, fontweight='bold',
                 color='#e94560', y=0.98)

    if rows == 1:
        axes = [axes]

    for idx, (step_name, img, desc) in enumerate(steps):
        r = idx // cols
        c = idx % cols
        ax = axes[r][c] if rows > 1 else axes[c]

        # Xử lý ảnh để hiển thị
        if img is not None and img.size > 0:
            if len(img.shape) == 2:
                # Grayscale
                ax.imshow(img, cmap='gray', aspect='auto')
            elif img.shape[2] == 3:
                # BGR → RGB cho matplotlib
                ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), aspect='auto')
            else:
                ax.imshow(img, aspect='auto')
        else:
            ax.text(0.5, 0.5, "N/A", fontsize=18, ha='center', va='center',
                    color='red', transform=ax.transAxes)

        # Title với số bước
        ax.set_title(f"[{idx + 1}] {step_name}",
                     fontsize=11, fontweight='bold',
                     color='#16c79a', pad=8)

        # Description bên dưới
        ax.set_xlabel(desc, fontsize=8, color='#cccccc', labelpad=5)

        ax.set_xticks([])
        ax.set_yticks([])
        ax.patch.set_facecolor('#16213e')

        # Viền
        for spine in ax.spines.values():
            spine.set_color('#0f3460')
            spine.set_linewidth(1.5)

    # Ẩn subplot thừa
    for idx in range(n, rows * cols):
        r = idx // cols
        c = idx % cols
        ax = axes[r][c] if rows > 1 else axes[c]
        ax.set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Lưu file
    plt.savefig(save_path, dpi=150, facecolor=fig.get_facecolor(),
                bbox_inches='tight', pad_inches=0.3)
    print(f"✅ Đã lưu pipeline visualization: {save_path}")

    plt.show()
    print("✅ Hoàn tất!")


# ── Main ─────────────────────────────────────────────────────────
if __name__ == '__main__':
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        print(f"📷 Đọc ảnh: {img_path}")
    else:
        img_path = None
        print("📷 Chụp từ webcam...")

    print("🔄 Đang chạy pipeline ANPR...")
    steps = run_pipeline(img_path)
    print(f"📊 Thu thập được {len(steps)} bước xử lý")

    visualize(steps)
