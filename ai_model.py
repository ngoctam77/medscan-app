"""
ai_model.py
Toàn bộ phần xử lý ảnh và AI:
    - kiểm tra file tải lên, kiểm tra chất lượng ảnh
    - tiền xử lý, dự đoán bằng DenseNet121
    - Grad-CAM: bản đồ nhiệt, khoanh vùng chú ý, chia vùng phổi
"""

import numpy as np
import cv2
import tensorflow as tf
import streamlit as st
from PIL import Image

from config import (
    MODEL_PATH, IMAGE_SIZE, GRAD_CAM_LAYER, PREDICTION_THRESHOLD, MAX_FILE_SIZE_MB,
)

DISPLAY_SIZE = (448, 448)       # kích thước ảnh hiển thị (to và mịn hơn 224)
ATTENTION_THRESHOLD = 0.6       # từ mức này trở lên được khoanh là "chú ý nhiều"
ZONE_ROWS = ["Trên", "Giữa", "Dưới"]
# Theo quy ước X-quang: phổi PHẢI của bệnh nhân nằm ở BÊN TRÁI của ảnh
ZONE_COLS = ["Phổi phải (bên trái ảnh)", "Phổi trái (bên phải ảnh)"]
ZONE_SIDES = ["phổi phải", "phổi trái"]


# ---------------------------------------------------------------- mô hình
@st.cache_resource(show_spinner="Đang khởi động mô hình AI (chỉ mất thời gian ở lần đầu)...")
def load_analyzer():
    """Nạp mô hình MỘT LẦN. Trả về (hàm phân tích, thông tin cấu trúc mạng).
    Bộ máy phân tích được dựng sẵn để dùng lại cho mọi ảnh.
    Bộ máy chạy mạng đúng 1 lần cho mỗi ảnh và trả về cả (điểm viêm phổi, bản đồ nhiệt Grad-CAM).
    Nhờ vậy nhanh hơn nhiều so với việc dự đoán rồi dựng lại mô hình phụ cho Grad-CAM ở mỗi ảnh."""
    model = tf.keras.models.load_model(MODEL_PATH)

    # Thông tin cấu trúc mạng CNN để hiển thị (số layer, số tham số)
    info = {
        "total_layers": len(model.layers),
        "conv_layers": sum(isinstance(l, tf.keras.layers.Conv2D) for l in model.layers),
        "dense_layers": sum(isinstance(l, tf.keras.layers.Dense) for l in model.layers),
        "params": int(model.count_params()),
        "trainable_params": int(sum(int(np.prod(w.shape)) for w in model.trainable_weights)),
    }

    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(GRAD_CAM_LAYER).output, model.output],
    )

    def run(img):
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img, training=False)
            score = preds[:, 0]
        grads = tape.gradient(score, conv_out)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        heat = tf.squeeze(conv_out[0] @ pooled[..., tf.newaxis])
        heat = tf.maximum(heat, 0) / (tf.reduce_max(heat) + 1e-8)
        return preds[0][0], heat

    warm = tf.zeros((1, IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=tf.float32)
    try:
        compiled = tf.function(run, reduce_retracing=True)
        compiled(warm)          # chạy thử 1 lần để lần phân tích đầu tiên không phải chờ biên dịch
        return compiled, info
    except Exception:           # nếu máy không biên dịch được thì dùng chế độ thường (chậm hơn chút)
        run(warm)
        return run, info


def preprocess_image(image: Image.Image):
    """Resize 224x224 + chuẩn hóa pixel về [0,1]."""
    img = np.array(image.convert("RGB"))
    img = cv2.resize(img, IMAGE_SIZE)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)


# ---------------------------------------------------------------- kiểm tra ảnh
def validate_upload(uploaded_file):
    """Kiểm tra file tải lên. Trả về (ảnh PIL hoặc None, thông báo lỗi hoặc None)."""
    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return None, f"File quá lớn ({size_mb:.1f} MB). Giới hạn tối đa {MAX_FILE_SIZE_MB} MB."
    try:
        Image.open(uploaded_file).verify()
        uploaded_file.seek(0)
        return Image.open(uploaded_file), None
    except Exception:
        return None, "File không phải ảnh hợp lệ hoặc bị hỏng. Vui lòng chọn ảnh JPG/PNG khác."


def assess_quality(image: Image.Image):
    """Kiểm tra sơ bộ chất lượng ảnh bằng các phép đo xử lý ảnh đơn giản.
    Đây là phép kiểm tra gần đúng (ngưỡng đặt theo kinh nghiệm), không thay thế đánh giá của bác sĩ."""
    rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    color_diff = float(np.mean(np.abs(r - g) + np.abs(g - b)))

    issues = []
    if min(h, w) < 224:
        issues.append(f"Độ phân giải thấp ({w}×{h} điểm ảnh), chi tiết nhỏ có thể bị mất.")
    ratio = w / h
    if ratio > 1.8 or ratio < 0.55:
        issues.append("Tỉ lệ khung ảnh bất thường, có thể ảnh đã bị cắt hoặc kéo giãn.")
    if brightness < 55:
        issues.append("Ảnh khá tối.")
    elif brightness > 195:
        issues.append("Ảnh khá sáng, có thể bị cháy sáng.")
    if contrast < 35:
        issues.append("Độ tương phản thấp, phổi và xương khó phân biệt.")
    if sharpness < 12:
        issues.append("Ảnh hơi mờ, kém sắc nét.")

    suspect_not_xray = color_diff > 20
    if suspect_not_xray:
        issues.insert(0, "Ảnh có màu sắc rõ rệt; phim X-quang thường là ảnh đen trắng.")

    return {
        "width": w, "height": h, "brightness": brightness, "contrast": contrast,
        "sharpness": sharpness, "color_diff": color_diff, "issues": issues,
        "suspect_not_xray": suspect_not_xray,
        "level": "Tốt" if not issues else "Cần lưu ý",
    }


# ---------------------------------------------------------------- Grad-CAM -> hình và vùng
def smooth_heatmap(heatmap, size=DISPLAY_SIZE):
    """Phóng bản đồ nhiệt thô (7x7) lên kích thước hiển thị và làm mịn, giá trị 0..1."""
    hm = cv2.resize(np.asarray(heatmap, dtype="float32"), size, interpolation=cv2.INTER_CUBIC)
    hm = cv2.GaussianBlur(hm, (0, 0), sigmaX=size[0] / 40)
    hm = np.clip(hm, 0, None)
    peak = float(hm.max())
    return hm / peak if peak > 0 else hm


def make_overlay(rgb, hm):
    """Hình 2: bản đồ nhiệt tông ấm (đen→tím→cam→vàng). Vùng máy bỏ qua giữ nguyên phim gốc,
    vùng máy chú ý càng nhiều thì càng sáng cam/vàng."""
    colored = cv2.applyColorMap(np.uint8(255 * hm), cv2.COLORMAP_INFERNO)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB).astype(np.float32)
    alpha = (np.clip(hm, 0, 1) ** 1.2 * 0.85)[..., None]
    out = rgb.astype(np.float32) * (1 - alpha) + colored * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def make_outline(rgb, hm, threshold=ATTENTION_THRESHOLD):
    """Hình 3: khoanh viền vàng vùng chú ý nhiều nhất, làm tối phần còn lại.
    Trả về (ảnh, phần trăm diện tích ảnh được khoanh)."""
    mask = (hm >= threshold).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dimmed = (rgb * 0.6).astype(np.uint8)
    out = np.where(mask[..., None] == 1, rgb, dimmed).astype(np.uint8)
    cv2.drawContours(out, contours, -1, (255, 190, 40), 3)
    return out, float(mask.mean() * 100)


def zone_shares(hm, min_level=0.3):
    """Chia ảnh thành lưới 3 hàng x 2 cột (trên/giữa/dưới x phổi phải/trái) và tính mỗi ô
    chiếm bao nhiêu phần (0..1) trong tổng mức chú ý. Chỉ tính điểm có mức chú ý >= min_level."""
    weights = np.where(hm >= min_level, hm, 0.0)
    if weights.sum() <= 0:
        weights = hm
    total = float(weights.sum())
    grid = np.zeros((3, 2))
    if total <= 0:
        return grid
    h, w = weights.shape
    for r, rows in enumerate(np.array_split(np.arange(h), 3)):
        for c, cols in enumerate(np.array_split(np.arange(w), 2)):
            grid[r, c] = weights[np.ix_(rows, cols)].sum() / total
    return grid


def attention_profile(grid):
    """Tóm tắt mức tập trung của vùng chú ý.
    level: 'tap_trung' (một ô >= 40%), 'vai_vung' (25-40%), 'phan_tan' (< 25%)."""
    cells = sorted(
        [{"side": ZONE_SIDES[c], "row": ZONE_ROWS[r].lower(), "pct": float(grid[r, c]) * 100}
         for r in range(3) for c in range(2)],
        key=lambda d: -d["pct"],
    )
    top = cells[0]["pct"]
    level = "tap_trung" if top >= 40 else ("vai_vung" if top >= 25 else "phan_tan")
    return {"top": cells[0], "second": cells[1], "level": level}


# ---------------------------------------------------------------- chạy toàn bộ
def run_diagnosis(image: Image.Image):
    """Chạy toàn bộ quy trình AI. Trả về dict kết quả + các hình để hiển thị."""
    analyzer, _ = load_analyzer()
    score, heat = analyzer(tf.convert_to_tensor(preprocess_image(image)))
    p_pneumonia = float(np.asarray(score))         # điểm "giống viêm phổi" từ 0 đến 1
    heat = np.asarray(heat)

    is_pneumonia = p_pneumonia > PREDICTION_THRESHOLD
    label = "VIÊM PHỔI (Pneumonia)" if is_pneumonia else "BÌNH THƯỜNG (Normal)"
    confidence = p_pneumonia if is_pneumonia else 1 - p_pneumonia

    rgb = cv2.resize(np.array(image.convert("RGB")), DISPLAY_SIZE)
    hm = smooth_heatmap(heat)
    outline, coverage = make_outline(rgb, hm)
    grid = zone_shares(hm)
    return {
        "label": label, "is_pneumonia": is_pneumonia, "confidence": confidence,
        "p_pneumonia": p_pneumonia,
        "original": rgb, "overlay": make_overlay(rgb, hm), "outline": outline,
        "zone_grid": grid, "coverage_pct": coverage, "profile": attention_profile(grid),
    }