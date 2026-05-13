"""
Phân tách ký tự từ ảnh biển số xe.

Pipeline (khớp với platenewmodel.py):
  1. Preprocess (HSV → TopHat/BlackHat → Gaussian → Adaptive Threshold)
  2. Morphology dilate để nối nét ký tự
  3. Tìm contour → lọc theo tỷ lệ ký tự
  4. Sắp xếp contour trái→phải, chia 2 dòng nếu cần
  5. Crop từng ký tự → resize 64×64 cho KNN sklearn model
"""

import cv2
import numpy as np
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)

# Kích thước output khớp với model pkl đã train
RESIZED_IMAGE_WIDTH = 64
RESIZED_IMAGE_HEIGHT = 64

# Giới hạn kích thước ký tự (tỷ lệ diện tích ký tự / diện tích ROI)
# Nới rộng để bắt được ký tự hẹp ('1') và ký tự rộng ('K', 'M')
Min_char = 0.005  # giảm: bắt thêm ký tự nhỏ / hẹp (vd: '1')
Max_char = 0.15   # tăng: bắt thêm ký tự rộng (vd: 'K', 'M', 'W')

# Tỷ lệ w/h hợp lệ cho ký tự — nới rộng để bắt '1' (rất hẹp) và 'K' (khá rộng)
MIN_CHAR_RATIO = 0.1   # '1' sau dilate có thể đạt ~0.12–0.20
MAX_CHAR_RATIO = 1.2   # bắt cả ký tự gần vuông sau padding
MIN_CHAR_HEIGHT_PX = 15  # chiều cao tối thiểu (px) — lọc dấu '.' rất nhỏ


class CharSegmenter:
    """Phân tách từng ký tự từ ảnh biển số (ROI đã crop + threshold)."""

    def __init__(self, debug: bool = False):
        self.debug = debug

    def segment(self, plate_image_thresh: np.ndarray, plate_image_bgr: np.ndarray = None) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Phân tách ký tự từ ảnh biển số.

        Args:
            plate_image_thresh: Ảnh threshold đã xử lý (binary, 1 channel)
            plate_image_bgr: Ảnh BGR gốc (optional, để debug)

        Returns:
            List of (char_image_64x64, (x, y, w, h)) sắp xếp theo thứ tự đọc
        """
        if plate_image_thresh is None or plate_image_thresh.size == 0:
            return []

        h_roi, w_roi = plate_image_thresh.shape[:2]
        roi_area = h_roi * w_roi

        # Morphology dilate nhe hon (1 lan thay vi mac dinh) de tranh noi ky tu
        kernel3 = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        thre_mor = cv2.morphologyEx(plate_image_thresh, cv2.MORPH_DILATE, kernel3)

        # Tìm contour ký tự
        contours, _ = cv2.findContours(thre_mor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Lọc contour theo kích thước ký tự
        char_x_ind = {}
        char_x = []

        for ind, cnt in enumerate(contours):
            x, y, w, h = cv2.boundingRect(cnt)
            if h == 0:
                continue
            ratio_char = w / h
            char_area = w * h

            # Lọc dấu '.' và nhiễu nhỏ: chiều cao phải đủ lớn
            if h < MIN_CHAR_HEIGHT_PX:
                continue

            if (Min_char * roi_area < char_area < Max_char * roi_area) \
                    and (MIN_CHAR_RATIO < ratio_char < MAX_CHAR_RATIO):
                cx = x
                while cx in char_x:   # tránh trùng key
                    cx += 1
                char_x.append(cx)
                char_x_ind[cx] = ind

        # Sắp xếp theo x (trái → phải)
        char_x = sorted(char_x)

        if not char_x:
            logger.warning("Không tìm thấy ký tự nào trong biển số")
            return []

        # Crop và resize từng ký tự (có padding để giữ tỷ lệ)
        result = []
        for xi in char_x:
            cnt = contours[char_x_ind[xi]]
            x, y, w, h = cv2.boundingRect(cnt)

            # Crop từ ảnh morphology
            char_crop = thre_mor[y:y + h, x:x + w]

            # Thêm padding để ký tự không bị méo khi resize về 64×64
            max_side = max(w, h)
            pad_top    = (max_side - h) // 2
            pad_bottom = max_side - h - pad_top
            pad_left   = (max_side - w) // 2
            pad_right  = max_side - w - pad_left
            char_padded = cv2.copyMakeBorder(
                char_crop,
                pad_top, pad_bottom, pad_left, pad_right,
                cv2.BORDER_CONSTANT, value=0
            )

            # Resize về 64×64 (khớp model pkl)
            char_resized = cv2.resize(char_padded, (RESIZED_IMAGE_WIDTH, RESIZED_IMAGE_HEIGHT))

            result.append((char_resized, (x, y, w, h)))

        if self.debug and plate_image_bgr is not None:
            self._draw_debug(plate_image_bgr, result)

        logger.info(f"Tìm thấy {len(result)} ký tự")
        return result

    def segment_two_lines(
        self,
        char_results: List[Tuple[np.ndarray, Tuple[int, int, int, int]]],
        roi_height: int
    ) -> Tuple[List[Tuple[np.ndarray, Tuple[int, int, int, int]]], List[Tuple[np.ndarray, Tuple[int, int, int, int]]]]:
        """
        Chia ký tự thành 2 dòng (biển số 2 dòng).

        Returns:
            (first_line, second_line) — mỗi dòng sắp xếp trái→phải
        """
        half_h = roi_height / 2
        first_line = []
        second_line = []

        for char_img, (x, y, w, h) in char_results:
            if y < half_h:
                first_line.append((char_img, (x, y, w, h)))
            else:
                second_line.append((char_img, (x, y, w, h)))

        return first_line, second_line

    def _draw_debug(self, plate_bgr, char_results):
        """Vẽ bounding box ký tự trên ảnh biển số."""
        debug = plate_bgr.copy()
        for i, (_, (x, y, w, h)) in enumerate(char_results):
            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(debug, str(i), (x, y - 2),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.imwrite('debug_char_segment.jpg', debug)
