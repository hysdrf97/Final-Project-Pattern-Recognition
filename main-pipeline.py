import os
import cv2
import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pathlib import Path
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

# ============================================================
# KONFIGURASI
# ============================================================

DATASET_DIR  = r"E:\Pattern Recognition\project-akhir-main\raw_dataset\dataset"
TRAIN_DIR    = os.path.join(DATASET_DIR, "train")
TEST_DIR     = os.path.join(DATASET_DIR, "test")
MODEL_DIR    = r"E:\Pattern Recognition\project-akhir-main\model"
OUTPUT_DIR   = r"E:\Pattern Recognition\project-akhir-main\output"

CLASSES      = ["normal", "retak", "lubang"]
IMG_SIZE     = (128, 128)
MAX_PER_CLASS = 500          # ← NAIK dari 300
VALID_EXT    = {".jpg", ".jpeg", ".png", ".bmp"}

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# TAHAP 1 — PREPROCESSING + EKSTRAKSI FITUR HOG
# ============================================================

def preprocess_image(img_path):
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    img = cv2.resize(img, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img / 255.0
    return img


def extract_hog(img):
    features, _ = hog(
        img,
        orientations=12,        # ← NAIK dari 9
        pixels_per_cell=(4, 4), # ← LEBIH DETAIL dari (8,8)
        cells_per_block=(2, 2),
        visualize=True,
        feature_vector=True
    )
    return features


def load_dataset(base_dir):
    X, y = [], []
    for cls_idx, cls_name in enumerate(CLASSES):
        cls_dir = os.path.join(base_dir, cls_name)
        if not os.path.exists(cls_dir):
            print(f"  [!] Folder tidak ditemukan: {cls_dir}")
            continue
        files = [
            p for p in Path(cls_dir).iterdir()
            if p.suffix.lower() in VALID_EXT
        ]
        files = files[:MAX_PER_CLASS]
        print(f"  [{cls_name}] {len(files)} gambar")
        for img_path in files:
            img = preprocess_image(img_path)
            if img is None:
                continue
            features = extract_hog(img)
            X.append(features)
            y.append(cls_idx)
    return np.array(X), np.array(y)

# ============================================================
# TAHAP 2 — TRAINING SVM
# ============================================================

def train_svm(X_train, y_train):
    print("\n  Mencari hyperparameter terbaik (Grid Search)...")
    param_grid = {
        "C"     : [1, 10, 100, 1000],   # ← DIPERLUAS
        "gamma" : [0.0001, 0.001, 0.01, 0.1], # ← DIPERLUAS
        "kernel": ["rbf"]
    }
    svc  = SVC(probability=True)
    grid = GridSearchCV(svc, param_grid, cv=5, n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    print(f"\n  Parameter terbaik : {grid.best_params_}")
    print(f"  Akurasi CV terbaik: {grid.best_score_*100:.2f}%")
    return grid.best_estimator_

# ============================================================
# TAHAP 3 — EVALUASI
# ============================================================

def evaluate(model, scaler, X_test, y_test):
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n  Akurasi Testing : {acc*100:.2f}%")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASSES))

    # Confusion Matrix
    cm   = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title("Confusion Matrix — Klasifikasi Kerusakan Jalan", fontsize=13)
    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"\n  Confusion matrix tersimpan : {cm_path}")

    # Simpan report
    report     = classification_report(y_test, y_pred, target_names=CLASSES)
    report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Akurasi: {acc*100:.2f}%\n\n")
        f.write(report)
    print(f"  Classification report tersimpan: {report_path}")

    return acc, y_pred

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\n" + "="*50)
    print("  PIPELINE KLASIFIKASI KERUSAKAN JALAN (SVM)")
    print("  REVISED — HOG lebih detail + Grid Search luas")
    print("="*50)

    print("\n[1] Loading & Preprocessing Data Training...")
    X_train, y_train = load_dataset(TRAIN_DIR)
    print(f"    Total training : {len(X_train)} sampel, {X_train.shape[1]} fitur")

    print("\n[2] Loading & Preprocessing Data Testing...")
    X_test, y_test = load_dataset(TEST_DIR)
    print(f"    Total testing  : {len(X_test)} sampel")

    print("\n[3] Normalisasi Fitur (StandardScaler)...")
    scaler         = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    print("    Selesai.")

    print("\n[4] Training Model SVM...")
    model = train_svm(X_train_scaled, y_train)

    model_path  = os.path.join(MODEL_DIR, "svm_model.pkl")
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    with open(model_path,  "wb") as f: pickle.dump(model,  f)
    with open(scaler_path, "wb") as f: pickle.dump(scaler, f)
    print(f"\n  Model tersimpan  : {model_path}")
    print(f"  Scaler tersimpan : {scaler_path}")

    print("\n[5] Evaluasi Model...")
    acc, _ = evaluate(model, scaler, X_test, y_test)

    print("\n" + "="*50)
    print(f"  SELESAI — Akurasi Akhir: {acc*100:.2f}%")
    print("="*50 + "\n")