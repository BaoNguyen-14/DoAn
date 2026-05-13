"""
collect_chars.py
────────────────────────────────────────────────────────────────────────────
Chạy song song với hệ thống chính để thu thập ảnh ký tự THẬT từ pipeline.
Mỗi ký tự ROI (đã qua threshold + morphology — giống hệt input KNN) sẽ được
lưu vào thư mục  collected_chars/unlabeled/  để dán nhãn sau.

Cách dùng:
  1. Chạy file này thay cho platenewmodel.py trong lúc thu thập:
       python3 collect_chars.py
  2. Truy cập http://<IP>:5001 — camera hiển thị live.
  3. Đưa biển số vào camera, nhấn SPACE để chụp và lưu ký tự.
  4. Khi đủ ảnh (khuyến nghị 200+ mỗi ký tự), dừng và chạy label_tool.py.

Lưu ý: File này KHÔNG cần RFID/LCD/GPIO — chỉ cần Camera.
"""

import os
import time
import threading
import cv2
import numpy as np
from datetime import datetime
from flask import Flask, Response, render_template_string, jsonify

import Preprocess

# ── Thư mục lưu ─────────────────────────────────────────────────────────────
SAVE_DIR = "collected_chars/unlabeled"
os.makedirs(SAVE_DIR, exist_ok=True)

# ── Hằng số (copy từ platenewmodel.py) ──────────────────────────────────────
IMG_W, IMG_H        = 1280, 720
PLATE_RATIO_MIN     = 1.2   # biển số VN luôn rộng hơn cao
PLATE_RATIO_MAX     = 6.0   # biển 1 dòng dài ~4-5, nới thêm margin
PLATE_AREA_MIN      = 0.003 # loại vùng quá nhỏ
PLATE_AREA_MAX      = 0.25  # loại vùng chiếm quá nhiều khung hình
PLATE_SOLIDITY_MIN  = 0.50  # nới rộng: biển sau Canny+dilate ít khi đạt >0.7
PLATE_MIN_W         = 50    # chiều rộng tuyệt đối tối thiểu (px)
PLATE_MIN_H         = 12    # chiều cao tuyệt đối tối thiểu (px)
MIN_CHARS           = 4     # yêu cầu ít nhất 4 ký tự mới nhận là biển hợp lệ
Min_char            = 0.005  # Khớp char_segmenter.py: bắt thêm ký tự hẹp ('1')
Max_char            = 0.15   # Khớp char_segmenter.py: bắt thêm ký tự rộng ('M', 'K')
SAVE_SIZE           = (64, 64)   # kích thước lưu — giống lúc train lại
DETECT_SCALES       = [1.0, 1.5]   # Khớp với plate_processor.py (bỏ 0.65)

# ── Bộ đếm ───────────────────────────────────────────────────────────────────
lock            = threading.Lock()
total_saved     = 0
output_frame    = None
latest_frame    = None   # frame gốc mới nhất để chụp khi nhấn Space
capture_trigger = False  # True khi người dùng nhấn Space
last_saved_n    = 0      # số ký tự lưu được lần chụp cuối

# ── Camera ───────────────────────────────────────────────────────────────────
from picamera2 import Picamera2
picam2 = Picamera2()
picam2.configure(picam2.create_video_configuration(
    main={"size": (IMG_W, IMG_H), "format": "BGR888"}
))
picam2.start()
time.sleep(1.5)
print("✅ Camera đã sẵn sàng.")


def _iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    return inter / (areaA + areaB - inter)


def collect_from_frame(img_bgr):
    """
    Chạy đúng pipeline như platenewmodel.py trên frame được chụp.
    Với mỗi ký tự tìm được → lưu imgROI (ảnh nhị phân sau morphology) ra disk.
    Trả về (img_annotated, n_chars_saved).
    """
    img = cv2.resize(img_bgr, (IMG_W, IMG_H))
    saved_this_frame = 0
    all_boxes = []

    for scale in DETECT_SCALES:
        if scale != 1.0:
            img_s = cv2.resize(img, (int(IMG_W*scale), int(IMG_H*scale)))
        else:
            img_s = img.copy()

        new_w, new_h = img_s.shape[1], img_s.shape[0]
        area_s = new_w * new_h

        imgGrayscale, imgThresh = Preprocess.preprocess(img_s)
        canny   = cv2.Canny(imgThresh, 250, 255)
        kernel  = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(canny, kernel, iterations=1)

        contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

        for c in contours:
            peri   = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.06 * peri, True)
            # Chấp nhận 4-6 góc: biển số thực sau Canny+dilate thường không đúng 4 góc
            if not (4 <= len(approx) <= 6):
                continue
            bx, by, bw, bh = cv2.boundingRect(approx)
            if bh == 0:
                continue

            # ── Bộ lọc 1: kích thước tuyệt đối (loại vùng quá nhỏ/lớn) ──────
            bw_orig = int(bw / scale)
            bh_orig = int(bh / scale)
            if bw_orig < PLATE_MIN_W or bh_orig < PLATE_MIN_H:
                continue

            # ── Bộ lọc 2: tỉ lệ cạnh chặt hơn ──────────────────────────────
            ratio      = bw / bh
            plate_area = (bw * bh) / area_s
            if not (PLATE_RATIO_MIN <= ratio <= PLATE_RATIO_MAX):
                continue
            if not (PLATE_AREA_MIN <= plate_area <= PLATE_AREA_MAX):
                continue

            # ── Bộ lọc 3: solidity — hình dạng phải gần chữ nhật ────────────
            contour_area = cv2.contourArea(c)
            bbox_area    = bw * bh
            solidity = contour_area / bbox_area if bbox_area > 0 else 0
            if solidity < PLATE_SOLIDITY_MIN:
                continue

            # Map box về ảnh gốc để kiểm tra trùng
            new_box = (int(bx/scale), int(by/scale),
                       int((bx+bw)/scale), int((by+bh)/scale))
            if any(_iou(new_box, ub) > 0.35 for ub in all_boxes):
                continue
            all_boxes.append(new_box)

            # ── Cắt biển + dựng ROI (copy y hệt platenewmodel.py) ─────────
            pts = approx[:, 0].tolist()
            pts_s = sorted(pts, key=lambda p: p[1], reverse=True)
            (px1, py1), (px2, py2) = pts_s[0], pts_s[1]
            ke  = abs(px1 - px2)
            doi = abs(py1 - py2)
            import math
            angle = math.atan(doi / ke) * (180/math.pi) if ke != 0 else 0

            mask = np.zeros(imgGrayscale.shape, np.uint8)
            cv2.drawContours(mask, [approx], 0, 255, -1)
            rx, ry = np.where(mask == 255)
            if rx.size == 0:
                continue
            topx, topy = int(np.min(rx)), int(np.min(ry))
            botx, boty = int(np.max(rx)), int(np.max(ry))

            imgThreshROI = imgThresh[topx:botx, topy:boty].copy()
            ptCenter = ((botx-topx)/2, (boty-topy)/2)
            sign     = -1 if px1 < px2 else 1
            rotMat   = cv2.getRotationMatrix2D(ptCenter, sign*angle, 1.0)
            warp_sz  = (boty-topy, botx-topx)
            imgThreshROI = cv2.warpAffine(imgThreshROI, rotMat, warp_sz)
            imgThreshROI = cv2.resize(imgThreshROI, (0, 0), fx=3, fy=3)

            kernel3  = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            thre_mor = cv2.morphologyEx(imgThreshROI, cv2.MORPH_DILATE, kernel3)

            cont2, _ = cv2.findContours(thre_mor, cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_SIMPLE)
            char_x_ind = {}
            char_x     = []
            h_roi, w_roi = thre_mor.shape[:2]
            roi_area = h_roi * w_roi

            for ind, cnt in enumerate(cont2):
                cx, cy, cw, ch = cv2.boundingRect(cnt)
                if ch == 0:
                    continue
                ratio_char = cw / ch
                char_area  = cw * ch
                if (Min_char * roi_area < char_area < Max_char * roi_area) \
                        and (0.1 < ratio_char < 1.2):  # Khớp char_segmenter.py
                    if cx in char_x:
                        cx += 1
                    char_x.append(cx)
                    char_x_ind[cx] = ind

            char_x = sorted(char_x)
            if len(char_x) < MIN_CHARS:
                continue

            # ── Lưu từng ký tự ROI (có padding để khớp với inference) ──────
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            for i, xi in enumerate(char_x):
                cx, cy, cw, ch = cv2.boundingRect(cont2[char_x_ind[xi]])
                imgROI = thre_mor[cy:cy+ch, cx:cx+cw]
                if imgROI.size == 0:
                    continue
                # Padding về hình vuông trước khi resize (khớp char_segmenter.py)
                max_side = max(cw, ch)
                pt = (max_side - ch) // 2
                pb = max_side - ch - pt
                pl = (max_side - cw) // 2
                pr = max_side - cw - pl
                imgROI = cv2.copyMakeBorder(imgROI, pt, pb, pl, pr,
                                            cv2.BORDER_CONSTANT, value=0)
                imgSave = cv2.resize(imgROI, SAVE_SIZE)
                fname   = f"{ts}_c{i:02d}.png"
                cv2.imwrite(os.path.join(SAVE_DIR, fname), imgSave)
                saved_this_frame += 1

            # Vẽ khung biển lên ảnh hiển thị
            cv2.drawContours(img, [(approx / scale).astype(np.int32)], -1, (0, 255, 0), 2)

        if saved_this_frame > 0:
            break   # đã tìm thấy ở scale này

    # Overlay kết quả chụp
    msg = f"DA LUU {saved_this_frame} KY TU!" if saved_this_frame > 0 else "KHONG TIM THAY BIEN SO"
    color = (0, 255, 0) if saved_this_frame > 0 else (0, 0, 255)
    cv2.putText(img, msg, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    return img, saved_this_frame


def camera_loop():
    global output_frame, latest_frame, capture_trigger, total_saved, last_saved_n
    frame_num = 0
    while True:
        raw = picam2.capture_array()
        frame_num += 1

        # Luôn lưu frame mới nhất để dùng khi chụp
        with lock:
            latest_frame = raw.copy()

        # Kiểm tra có trigger chụp không
        do_capture = False
        with lock:
            if capture_trigger:
                capture_trigger = False
                do_capture = True

        if do_capture:
            annotated, n = collect_from_frame(raw)
            with lock:
                total_saved += n
                last_saved_n = n
            print(f"[Chụp #{frame_num}] Lưu {n} ký tự  |  Tổng: {total_saved}")
        else:
            # Chỉ vẽ overlay nhẹ lên frame live (không xử lý pipeline)
            annotated = cv2.resize(raw, (IMG_W, IMG_H))
            with lock:
                _saved = total_saved
            cv2.putText(annotated, f"SAVED: {_saved} chars  |  Nhan SPACE de chup",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        ret, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with lock:
            output_frame = jpg.tobytes()
        time.sleep(0.04)


# ── Flask mini web ────────────────────────────────────────────────────────────
app = Flask(__name__)

HTML = """<!DOCTYPE html>
<html><head><meta charset="UTF-8">
<title>Thu thập ký tự</title>
<style>
  body{background:#0f172a;color:#e2e8f0;font-family:Arial,sans-serif;
       display:flex;flex-direction:column;align-items:center;padding:20px;gap:12px;}
  h2{color:#38bdf8;}
  img{border:2px solid #334155;border-radius:8px;max-width:90vw;}
  .stat{font-size:1.3rem;color:#22c55e;font-weight:bold;}
  .hint{color:#64748b;font-size:.85rem;text-align:center;}
  #flash{
    padding:10px 28px;border-radius:8px;font-size:1.1rem;font-weight:700;
    opacity:0;transition:opacity .3s;
  }
  #flash.ok   {background:#14532d;color:#4ade80;}
  #flash.fail {background:#3b0f0f;color:#f87171;}
</style>
<script>
  async function capture() {
    const res  = await fetch('/api/capture', {method:'POST'});
    const data = await res.json();
    const el   = document.getElementById('flash');
    if (data.saved > 0) {
      el.innerText = '✅ Đã lưu ' + data.saved + ' ký tự!';
      el.className = 'ok';
    } else {
      el.innerText = '❌ Không tìm thấy biển số';
      el.className = 'fail';
    }
    el.style.opacity = 1;
    document.getElementById('cnt').innerText = data.total;
    setTimeout(() => { el.style.opacity = 0; }, 1800);
  }

  document.addEventListener('keydown', e => {
    if (e.code === 'Space') { e.preventDefault(); capture(); }
  });

  setInterval(() => {
    fetch('/api/stats').then(r=>r.json()).then(d=>{
      document.getElementById('cnt').innerText = d.total;
    });
  }, 3000);
</script>
</head><body>
<h2>📷 Thu thập ký tự biển số</h2>
<img src="/video_feed">
<div id="flash"></div>
<div class="stat">Đã lưu: <span id="cnt">0</span> ký tự</div>
<div class="hint">Đưa biển số vào camera rồi nhấn <b>SPACE</b> để chụp.<br>
Ảnh lưu tại: <b>collected_chars/unlabeled/</b></div>
</body></html>"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/video_feed")
def video_feed():
    def gen():
        while True:
            with lock:
                frame = output_frame
            if frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.04)
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/capture", methods=["POST"])
def api_capture():
    global capture_trigger, total_saved, last_saved_n, output_frame

    with lock:
        if latest_frame is None:
            return jsonify({"saved": 0, "total": total_saved})
        frame = latest_frame.copy()

    annotated, n = collect_from_frame(frame)

    with lock:
        total_saved += n
        last_saved_n = n
        _total = total_saved

    print(f"[Space] Lưu {n} ký tự  |  Tổng: {_total}")

    ret, jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
    with lock:
        output_frame = jpg.tobytes()

    return jsonify({"saved": n, "total": _total})


@app.route("/api/stats")
def api_stats():
    files = os.listdir(SAVE_DIR)
    return jsonify({"total": len(files)})


if __name__ == "__main__":
    t = threading.Thread(target=camera_loop, daemon=True)
    t.start()
    print(f"✅ Đang thu thập — truy cập http://<IP>:5001")
    print(f"   Ảnh lưu tại: {os.path.abspath(SAVE_DIR)}")
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
