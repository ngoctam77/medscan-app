"""
config.py
Các hằng số dùng chung. Muốn đổi cấu hình, sửa ở đây.
"""

MODEL_PATH = "model/pneumonia_model.h5"
IMAGE_SIZE = (224, 224)
GRAD_CAM_LAYER = "conv5_block16_2_conv"
PREDICTION_THRESHOLD = 0.5

MAX_FILE_SIZE_MB = 10
ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png"]