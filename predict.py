"""
predict.py
==========
Input foto jalan → Output label klasifikasi
Cara pakai:
  python predict.py --image path/ke/foto.jpg
"""

import os
import cv2
import pickle
import argparse
import numpy as np
from skimage.feature import hog

# ============================================================
# KONFIGURASI
# ============================================================

MODEL_PATH  = r"E:\Pattern Recognition\project-akhir-main\model\svm_model.pkl"
SCALER_PATH = r"E:\Pattern Recognition\project-akhir-main\model\scaler.pkl"
CLASSES     = ["normal", "retak", "lubang"]
IMG_SIZE    = (128, 128)

LABEL_INFO = {
    "normal" : ("✅ NORMAL",  "Permukaan jalan dalam kondisi baik."),
    "retak"  : ("⚠️  RETAK",  "Terdeteksi retakan pada permukaan jalan."),
    "lubang" : ("🔴 LUBANG",  "Terdeteksi lubang pada permukaan jalan."),
}

# ============================================================
# FUNGSI
# ============================================================

def load_model():
    with open(MODEL_PATH,  "rb") as f: model  = pickle.load(f)
    with open(SCALER_PATH, "rb") as f: scaler = pickle.load(f)
    return model, scaler


def preprocess(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Gambar tidak ditemukan: {img_path}")
    img = cv2.resize(img, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img / 255.0
    return img


def extract_hog(img):
    features, _ = hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=True,
        feature_vector=True
    )
    return features


def predict(img_path):
    model, scaler = load_model()
    img      = preprocess(img_path)
    features = extract_hog(img).reshape(1, -1)
    features = scaler.transform(features)

    pred_idx  = model.predict(features)[0]
    pred_prob = model.predict_proba(features)[0]
    label     = CLASSES[pred_idx]
    confidence = pred_prob[pred_idx] * 100

    title, desc = LABEL_INFO[label]
    print("\n" + "="*45)
    print(f"  HASIL KLASIFIKASI")
    print("="*45)
    print(f"  File    : {os.path.basename(img_path)}")
    print(f"  Label   : {title}")
    print(f"  Confidence : {confidence:.2f}%")
    print(f"  Keterangan : {desc}")
    print("-"*45)
    print("  Probabilitas per kelas:")
    for i, cls in enumerate(CLASSES):
        bar = "█" * int(pred_prob[i] * 20)
        print(f"  {cls:<8} {pred_prob[i]*100:5.1f}%  {bar}")
    print("="*45 + "\n")

    return label, confidence


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Klasifikasi Kerusakan Jalan")
    parser.add_argument("--image", required=True, help="Path ke gambar jalan")
    args = parser.parse_args()
    predict(args.image)