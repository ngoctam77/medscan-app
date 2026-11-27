"""
app.py
Chạy bằng: streamlit run app.py

Một trang duy nhất: tải phim X-quang ngực -> mạng CNN (DenseNet121) cho biết có bệnh hay không
(kết quả nằm cạnh ảnh).
"""

import streamlit as st

from ai_model import run_diagnosis, validate_upload, assess_quality, load_analyzer
from report import hero_html, build_verdict, result_html
from style import CSS

# Khai báo ngay tại đây để không phụ thuộc vào file config.py
APP_NAME = "Nhận diện viêm phổi từ hình ảnh X-quang ngực"
APP_ICON = "🫁"
ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png"]
MAX_FILE_SIZE_MB = 10

st.set_page_config(page_title=APP_NAME, page_icon=APP_ICON, layout="wide")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
st.markdown(hero_html(), unsafe_allow_html=True)

# Nạp sẵn mô hình khi mở trang để lúc bấm "Phân tích" không phải chờ (chỉ chậm ở lần đầu)
load_analyzer()

uploaded = st.file_uploader(
    f"Chọn phim X-quang ngực ({', '.join(ALLOWED_EXTENSIONS)}, tối đa {MAX_FILE_SIZE_MB} MB)",
    type=ALLOWED_EXTENSIONS,
)

if uploaded is not None:
    image, error = validate_upload(uploaded)
    if error:
        st.error(error)
    else:
        sig = (uploaded.name, uploaded.size)
        report = None
        left, right = st.columns([1, 1], gap="large", vertical_alignment="center")
        left.image(image, caption="Phim đã tải lên", width="stretch")
        with right:
            if st.button("Phân tích ngay", type="primary", width="stretch"):
                with st.spinner("Đang phân tích phim..."):
                    quality = assess_quality(image)
                    res = run_diagnosis(image)
                st.session_state.report = {"sig": sig, "res": res, "quality": quality}
            saved = st.session_state.get("report")
            if saved and saved["sig"] == sig:
                report = saved
                st.markdown(result_html(build_verdict(report["res"], report["quality"])), unsafe_allow_html=True)
                if report["quality"]["issues"]:
                    st.caption("Lưu ý chất lượng ảnh: " + " ".join(report["quality"]["issues"]))
                st.caption("Công cụ hỗ trợ tham khảo, không thay thế chẩn đoán của bác sĩ.")
            else:
                st.markdown('<div class="hint">Bấm <b>Phân tích ngay</b> để xem kết quả ở đây.</div>',
                            unsafe_allow_html=True)

        if report:
            with st.expander("Xem vùng máy chú ý (Grad-CAM)"):
                g1, g2 = st.columns(2)
                g1.image(report["res"]["overlay"], caption="Bản đồ nhiệt", width="stretch")
                g2.image(report["res"]["outline"], caption="Vùng chú ý nhiều nhất (viền vàng)", width="stretch")
                st.caption("Vùng cam/vàng là nơi máy chú ý nhiều nhất. Đây chỉ cho biết máy nhìn vào đâu, "
                           "không phải vị trí tổn thương chính xác.")