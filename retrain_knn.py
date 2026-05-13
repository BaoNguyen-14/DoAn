"""
retrain_knn.py
────────────────────────────────────────────────────────────────────────────
Train lại KNN từ ảnh ký tự thật đã dán nhãn và lưu ra knn_plate_model.pkl.

Cách dùng:
  python3 retrain_knn.py

Kết quả:
  knn_plate_model.pkl  — model mới, dùng thay file cũ cho platenewmodel.py
"""

import os
import pickle
import numpy as np
import cv2
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

LABELED_DIR = "collected_chars/labeled"
IMG_SIZE    = (64, 64)
MODEL_OUT   = "knn_plate_model.pkl"
MIN_SAMPLES = 5   # bỏ qua ký tự nào có ít hơn 5 mẫu

# Chỉ những ký tự thực sự xuất hiện trên biển số xe Việt Nam
VALID_CHARS = set("0123456789ABCDEFGHKLMNPSTUVXYZ")


def extract_hog(img_gray: np.ndarray) -> np.ndarray:
    """Trích xuất HOG 324 chiều từ ảnh 64×64 — khớp hoàn toàn với knn_recognizer.py."""
    win   = (64, 64)
    block = (32, 32)
    bstride = (16, 16)
    cell  = (16, 16)
    nbins = 9
    hog_desc = cv2.HOGDescriptor(win, block, bstride, cell, nbins)
    return hog_desc.compute(img_gray).flatten()


def load_dataset():
    X, y = [], []
    class_counts = {}

    if not os.path.exists(LABELED_DIR):
        print(f"❌ Không tìm thấy thư mục: {LABELED_DIR}")
        return np.array([]), np.array([])

    for char in sorted(os.listdir(LABELED_DIR)):
        char_dir = os.path.join(LABELED_DIR, char)
        if not os.path.isdir(char_dir):
            continue

        # Bỏ qua ký tự không có trên biển số VN (I, J, O, Q, R, W, ...)
        if char.upper() not in VALID_CHARS:
            print(f"  ⚠️  '{char}': Ký tự không hợp lệ trên biển số VN — bỏ qua")
            continue

        files = [f for f in os.listdir(char_dir) if f.endswith(".png")]
        if len(files) < MIN_SAMPLES:
            print(f"  ⚠️  '{char}': chỉ có {len(files)} mẫu — bỏ qua (cần ≥ {MIN_SAMPLES})")
            continue
        for fname in files:
            try:
                img = Image.open(os.path.join(char_dir, fname)).convert("L")
                img = img.resize(IMG_SIZE, Image.LANCZOS)
                arr_np = np.array(img, dtype=np.uint8)
                # Trích xuất HOG — khớp với cách inference trong knn_recognizer.py
                features = extract_hog(arr_np)
                X.append(features)
                y.append(char.upper())
            except Exception as e:
                print(f"  [WARN] Bỏ qua {fname}: {e}")
        class_counts[char] = len(files)

    print("\n📊 Phân bố dataset:")
    for char, cnt in sorted(class_counts.items()):
        bar = "█" * min(cnt // 2, 40)
        print(f"  {char:>2} : {cnt:4d}  {bar}")

    return np.array(X), np.array(y)


def main():
    print("=" * 55)
    print("  TRAIN LẠI KNN TỪ ẢNH THẬT")
    print("=" * 55)

    print("\n📂 Đang load dataset…")
    X, y = load_dataset()

    if len(X) == 0:
        print("\n❌ Không có dữ liệu để train.")
        print("   Hãy chạy collect_chars.py → label_tool.py trước.")
        return

    classes = sorted(set(y))
    print(f"\n✅ Tổng: {len(X)} mẫu | {len(classes)} ký tự: {' '.join(classes)}")

    # Train / test split
    if len(X) < 20:
        X_train, X_test, y_train, y_test = X, X, y, y
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=y
        )

    print(f"\n🚀 Đang train KNN (k=3, metric=euclidean)...")
    knn = KNeighborsClassifier(n_neighbors=3, metric="euclidean", n_jobs=-1)
    knn.fit(X_train, y_train)

    # Kiểm tra đặc trưng đầu vào
    print(f"   ✔ Số đặc trưng: {X_train.shape[1]} (HOG)")
    assert X_train.shape[1] == 324, f"⚠️ Cần 324 đặc trưng HOG, nhưng có {X_train.shape[1]}!"

    # Đánh giá
    y_pred = knn.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n📈 Accuracy trên tập test: {acc*100:.2f}%")

    if acc < 0.70:
        print("  ⚠️  Accuracy thấp — nên thu thập thêm ảnh và dán nhãn lại.")
    elif acc < 0.85:
        print("  ⚠️  Accuracy trung bình — có thể dùng nhưng nên bổ sung thêm mẫu.")
    else:
        print("  ✅ Accuracy tốt!")

    print("\n📋 Chi tiết từng ký tự:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Lưu model
    with open(MODEL_OUT, "wb") as f:
        pickle.dump(knn, f)
    print(f"💾 Đã lưu model → {MODEL_OUT}")
    print(f"   Hoàn thành.")
    print("=" * 55)


if __name__ == "__main__":
    main()
