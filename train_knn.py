import pickle
import numpy as np
import cv2
import os
from sklearn.neighbors import KNeighborsClassifier

MODEL_PATH = 'knn_plate_model.pkl'

# 20 chữ cái thực tế trên biển số VN (bỏ I, J, O, Q, R, W)
VALID_LETTERS = 'ABCDEFGHKLMNPSTUVXYZ' 
VALID_DIGITS = '0123456789'
VALID_CHARS = VALID_DIGITS + VALID_LETTERS

SAMPLES_PER_CLASS = 2400  # Khớp với báo cáo ~2.400 mẫu/lớp

def extract_hog(img: np.ndarray) -> np.ndarray:
    """Rút trích đặc trưng HOG 324 chiều từ ảnh 64x64"""
    winSize = (64, 64)
    blockSize = (32, 32)
    blockStride = (16, 16)
    cellSize = (16, 16)
    nbins = 9
    hog = cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins)
    return hog.compute(img).flatten()

def generate_char_image(char: str, variation: int) -> np.ndarray:
    sz = 64
    img = np.zeros((sz, sz), dtype=np.uint8)
    
    font_scale = 1.2 + (variation % 15) * 0.1
    thickness = 1 + (variation % 4)
    
    font = cv2.FONT_HERSHEY_SIMPLEX if variation % 2 == 0 else cv2.FONT_HERSHEY_COMPLEX
    
    text_size = cv2.getTextSize(char, font, font_scale, thickness)[0]
    
    x = max(0, (sz - text_size[0]) // 2 + (variation % 9) - 4)
    y = max(text_size[1], (sz + text_size[1]) // 2 + ((variation // 9) % 9) - 4)
    
    cv2.putText(img, char, (x, y), font, font_scale, 255, thickness)
    
    if variation % 3 == 0:
        noise = np.random.randint(0, 40, img.shape, dtype=np.uint8)
        img = cv2.add(img, noise)
        
    if variation % 4 == 0:
        img = cv2.GaussianBlur(img, (3, 3), 0)
        
    if variation % 5 == 0:
        kernel = np.ones((2, 2), np.uint8)
        img = cv2.dilate(img, kernel, iterations=1)
    elif variation % 6 == 0:
        kernel = np.ones((2, 2), np.uint8)
        img = cv2.erode(img, kernel, iterations=1)
        
    return img

def main():
    print(f"Bắt đầu sinh dữ liệu huấn luyện (Tổng cộng {len(VALID_CHARS)} lớp)...")
    X = []
    y = []

    for char in VALID_CHARS:
        print(f"  + Đang sinh {SAMPLES_PER_CLASS} mẫu cho ký tự '{char}'...")
        for i in range(SAMPLES_PER_CLASS):
            img = generate_char_image(char, i)
            features = extract_hog(img)
            X.append(np.float32(features))
            y.append(char)

    X_np = np.array(X)
    y_np = np.array(y)

    print(f"\nKích thước tập dữ liệu huấn luyện: {X_np.shape} (Khớp với báo cáo HOG {X_np.shape[1]} chiều)")

    print("Đang huấn luyện mô hình KNN (K=3, metric='euclidean')...")
    knn = KNeighborsClassifier(n_neighbors=3, metric='euclidean', algorithm='brute')
    knn.fit(X_np, y_np)

    print("Đang lưu model...")
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(knn, f)

    print(f"XONG! Model mới đã được lưu tại: {MODEL_PATH}")

if __name__ == '__main__':
    main()
