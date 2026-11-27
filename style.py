"""
style.py
Giao diện (CSS) tông be và nâu. Muốn đổi màu, sửa các biến ở khối :root.
"""

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

:root {
  --cream: #F7F0E6;  --cream2: #EFE3D1;  --card: #FFFBF5;  --line: #E3D5C1;
  --brown: #7B4B2A;  --brown-dark: #4A2E1B;  --tan: #C9A27A;  --gold: #F2C98F;
  --ink: #3B2A20;    --muted: #7A6555;
  --brick: #A8432F;  --brick-bg: #F7E4DC;
  --olive: #66763A;  --olive-bg: #E9EDDA;
  --amber: #B7791F;  --amber-bg: #FBEFD0;
}

html, body, [class*="css"], .stApp, button, input, textarea {
  font-family: 'Be Vietnam Pro', 'Segoe UI', sans-serif !important;
}
.stApp, [data-testid="stAppViewContainer"] {
  background: linear-gradient(180deg, #FBF7F0 0%, #F3E8D8 100%) !important;
  color: var(--ink);
}
header[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer,
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none !important; }
.block-container { max-width: 1100px; padding: 1.4rem 2rem 4rem !important; }

/* ---------- tiêu đề (hero) ---------- */
.hero {
  position: relative; overflow: hidden; color: #FBF7F0; border-radius: 28px; padding: 40px 50px;
  background: linear-gradient(135deg, #4A2E1B 0%, #7B4B2A 62%, #A9764B 100%);
  box-shadow: 0 22px 48px rgba(74, 46, 27, .28); margin-bottom: 30px;
}
.hero::after { content: "🫁"; position: absolute; right: 44px; top: 50%; transform: translateY(-50%); font-size: 130px; opacity: .15; }
.hero-title { font-size: clamp(1.8rem, 3.4vw, 2.8rem); font-weight: 800; line-height: 1.2; max-width: 800px; letter-spacing: -.3px; }
.hero-title span { color: var(--gold); }

/* ---------- tiêu đề từng phần ---------- */
.rep-title { font-size: 26px; font-weight: 800; color: var(--brown-dark); margin: 44px 0 4px; }
.rep-sub { color: var(--muted); font-size: 15.5px; margin-bottom: 18px; }

/* ---------- nút, ô tải file ---------- */
.stButton > button {
  border-radius: 999px !important; font-weight: 600 !important; padding: 0.6rem 1.3rem !important;
  border: 1.5px solid var(--tan) !important; background: var(--card) !important; color: var(--brown-dark) !important;
}
button[data-testid="stBaseButton-primary"] {
  background: var(--brown) !important; color: #fff !important; border-color: var(--brown) !important;
  box-shadow: 0 6px 16px rgba(123, 75, 42, .28);
}
button[data-testid="stBaseButton-primary"]:hover { background: var(--brown-dark) !important; color: #fff !important; }
[data-testid="stFileUploaderDropzone"] {
  border: 2px dashed var(--tan) !important; background: var(--card) !important; border-radius: 20px !important;
}
[data-testid="stExpander"] { border: 1px solid var(--line) !important; border-radius: 16px !important; background: var(--card); }

/* ---------- kết quả (cạnh ảnh) ---------- */
.hint { background: var(--cream2); color: var(--muted); border-radius: 16px; padding: 18px 20px; margin-top: 14px; font-size: 15px; }
.result { display: flex; gap: 18px; border-radius: 24px; padding: 26px 28px; border: 1.5px solid; margin-top: 14px; }
.result-body { flex: 1; }
.result-cap { font-size: 12.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .8px; color: var(--muted); margin-bottom: 4px; }
.result-title { font-size: 25px; font-weight: 800; color: var(--ink); line-height: 1.25; margin-bottom: 6px; }
.result-note { font-size: 15px; color: var(--ink); line-height: 1.6; }
.result-danger { background: var(--brick-bg); border-color: var(--brick); }
.result-safe   { background: var(--olive-bg); border-color: var(--olive); }
.result-warn   { background: var(--amber-bg); border-color: var(--amber); }
.meter { position: relative; height: 12px; background: rgba(74, 46, 27, .13); border-radius: 999px; margin: 16px 0 6px; overflow: hidden; }
.meter-fill { height: 100%; border-radius: 999px; background: var(--brown); }
.result-danger .meter-fill { background: var(--brick); }
.result-safe .meter-fill { background: var(--olive); }
.result-warn .meter-fill { background: var(--amber); }
.meter-tick { position: absolute; top: 0; bottom: 0; width: 2px; background: var(--brown-dark); }
.meter-label { font-size: 14px; color: var(--muted); }
.meter-label b { color: var(--brown-dark); }

@media (max-width: 900px) {
  .hero { padding: 30px 24px; }
  .hero::after { display: none; }
}
"""