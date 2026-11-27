"""
report.py
Tạo HTML cho tiêu đề và khung kết quả. File này không gọi Streamlit nên dễ chỉnh nội dung.
"""

from html import escape

from config import PREDICTION_THRESHOLD

THR = PREDICTION_THRESHOLD * 100


def _join(*parts):
    """Ghép HTML không có dòng trống (Markdown sẽ hiểu sai nếu có)."""
    return "".join(p.strip() for p in parts)


def hero_html():
    return ('<div class="hero"><div class="hero-title">'
            'Nhận diện <span>viêm phổi</span> từ hình ảnh X-quang ngực</div></div>')


def build_verdict(res, quality):
    pneu, conf, p = res["is_pneumonia"], res["confidence"], res["p_pneumonia"]
    if quality["suspect_not_xray"]:
        v = {"kind": "warn", "title": "Có thể không phải ảnh X-quang ngực",
             "note": "Ảnh có màu sắc rõ rệt nên kết quả không đáng tin. Hãy tải đúng phim X-quang ngực."}
    elif conf < 0.65:
        lean = "viêm phổi" if pneu else "bình thường"
        v = {"kind": "warn", "title": f"Chưa chắc chắn (hơi nghiêng về {lean})",
             "note": "Điểm gần mốc kết luận, cần bác sĩ xem lại phim."}
    elif pneu:
        v = {"kind": "danger", "title": "Có dấu hiệu viêm phổi",
             "note": "Cần bác sĩ đối chiếu với triệu chứng để kết luận."}
    else:
        v = {"kind": "safe", "title": "Không thấy dấu hiệu viêm phổi",
             "note": "Phim bình thường chưa loại trừ hoàn toàn bệnh."}
    v["p"] = p * 100
    return v


def result_html(v):
    pct = min(max(v["p"], 0), 100)
    return _join(
        f'<div class="result result-{v["kind"]}">',
        '<div class="result-body">',
        '<div class="result-cap">Kết quả phân tích</div>',
        f'<div class="result-title">{escape(v["title"])}</div>',
        f'<div class="result-note">{escape(v["note"])}</div>',
        f'<div class="meter"><div class="meter-fill" style="width:{pct:.0f}%"></div>',
        f'<div class="meter-tick" style="left:{THR:.0f}%"></div></div>',
        f'<div class="meter-label">Điểm viêm phổi: <b>{pct:.0f}%</b> · mốc kết luận {THR:.0f}%</div>',
        '</div></div>',
    )