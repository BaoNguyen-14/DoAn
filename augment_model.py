import pickle
import numpy as np
import cv2
from collections import Counter
from sklearn.neighbors import KNeighborsClassifier
import os

MODEL_PATH = 'knn_plate_model.pkl'
NEW_MODEL_PATH = 'knn_plate_model_v2.pkl'

# Các ký tự hợp lệ trên biển số xe Việt Nam
VALID_LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
VALID_DIGITS = '0123456789'
VALID_CHARS = VALID_DIGITS + VALID_LETTERS

TARGET_SAMPLES = 400  # Mục tiêu mỗi class có khoảng 400 mẫu

def generate_char_image(char: str, variation: int) -> np.ndarray:
    sz = 64
    img = np.zeros((sz, sz), dtype=np.uint8)
    
    # Thay đổi kích thước font
    font_scale = 1.2 + (variation % 15) * 0.1
    # Thay đổi độ dày chữ
    thickness = 1 + (variation % 4)
    
    # Chọn font ngẫu nhiên
    font = cv2.FONT_HERSHEY_SIMPLEX if variation % 2 == 0 else cv2.FONT_HERSHEY_COMPLEX
    
    text_size = cv2.getTextSize(char, font, font_scale, thickness)[0]
    
    # Dịch chuyển vị trí ngẫu nhiên
    x = max(0, (sz - text_size[0]) // 2 + (variation % 9) - 4)
    y = max(text_size[1], (sz + text_size[1]) // 2 + ((variation // 9) % 9) - 4)
    
    cv2.putText(img, char, (x, y), font, font_scale, 255, thickness)
    
    # Thêm nhiễu ngẫu nhiên
    if variation % 3 == 0:
        noise = np.random.randint(0, 40, img.shape, dtype=np.uint8)
        img = cv2.add(img, noise)
        
    # Làm mờ (Gaussian Blur)
    if variation % 4 == 0:
        img = cv2.GaussianBlur(img, (3, 3), 0)
        
    # Phép giãn nở (Dilate) hoặc co (Erode) để mô phỏng nét chữ mập/ốm
    if variation % 5 == 0:
        kernel = np.ones((2, 2), np.uint8)
        img = cv2.dilate(img, kernel, iterations=1)
    elif variation % 6 == 0:
        kernel = np.ones((2, 2), np.uint8)
        img = cv2.erode(img, kernel, iterations=1)
        
    return img

def main():
    print("1. Đang tải model cũ...")
    with open(MODEL_PATH, 'rb') as f:
        old_model = pickle.load(f)

    X = old_model._fit_X
    y = old_model._y
    classes = old_model.classes_

    # Ánh xạ từ chỉ số nguyên (0, 1, 2...) sang nhãn thực (A, B, 1, 2...)
    y_chars = np.array([classes[i] for i in y])

    counts = Counter(y_chars)

    new_X = list(X)
    new_y = list(y_chars)

    print("2. Bắt đầu sinh thêm dữ liệu...")
    total_generated = 0
    for char in VALID_CHARS:
        current_count = counts.get(char, 0)
        if current_count < TARGET_SAMPLES:
            needed = TARGET_SAMPLES - current_count
            print(f"  + Ký tự '{char}': hiện có {current_count}, sinh thêm {needed} mẫu.")
            for i in range(needed):
                # Sinh ảnh
                img = generate_char_image(char, i + current_count * 10)
                # Chuyển thành mảng 1D (flatten) và chuẩn hóa / 255.0
                sample = np.float32(img.flatten() / 255.0)
                
                new_X.append(sample)
                new_y.append(char)
                total_generated += 1

    print(f"--> Đã sinh thêm tổng cộng {total_generated} mẫu mới.")

    print("3. Đang huấn luyện lại model KNN với dữ liệu tổng hợp...")
    new_X_np = np.array(new_X)
    new_y_np = np.array(new_y)

    # Sử dụng k = 3 như cũ
    knn = KNeighborsClassifier(n_neighbors=3, metric='euclidean', algorithm='brute')
    knn.fit(new_X_np, new_y_np)

    print("4. Đang lưu model mới...")
    with open(NEW_MODEL_PATH, 'wb') as f:
        pickle.dump(knn, f)

    print(f"XONG! Model mới đã được lưu tại: {NEW_MODEL_PATH}")
    print("Bạn có thể đổi tên thành knn_plate_model.pkl để sử dụng.")

if __name__ == '__main__':
    main()
