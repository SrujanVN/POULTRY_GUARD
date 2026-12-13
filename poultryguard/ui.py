"""Bespoke UI theming for PoultryGuard — light/dark themes, RTL (Arabic) support,
and a translated header. Hides the default Streamlit chrome so the app does not
read as a stock Streamlit template.
"""
from __future__ import annotations
import streamlit as st

# ------------------------------------------------------------------ base CSS
_BASE = """
:root{
  --brand:#285b43; --brand-2:#1d4935; --brand-ink:#163a2a;
  --ink:#202b24; --muted:#68756c; --line:#dce3dc;
  --bg:#f5f6f2; --card:#fffefa; --sage:#e9eee8;
  --accent:#b87920; --danger:#b33c3c; --ok:#286c4b;
}

#MainMenu, footer, header[data-testid="stHeader"]{display:none !important;}
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"]{display:none !important;}
.stDeployButton, [data-testid="stAppDeployButton"]{display:none !important;}

html, body, [class*="css"], .stApp{font-family:Inter,"Segoe UI",Arial,sans-serif; color:var(--ink);}
.stApp{background:var(--bg);}
h1,h2,h3,h4{font-family:"Segoe UI",Arial,sans-serif; letter-spacing:-.02em; color:var(--ink);}
.block-container{padding-top:1.15rem; padding-bottom:2.5rem; max-width:1480px;}

/* Compact identity and operating context bar. */
.pg-header{display:flex; align-items:center; gap:.8rem;
  background:var(--card); color:var(--ink); padding:12px 16px;
  border:1px solid var(--line); border-left:4px solid var(--brand);
  border-radius:8px; margin-bottom:14px; box-shadow:none;}
.pg-badge{font-size:23px; line-height:1; background:var(--sage); color:var(--brand-2);
  width:42px; height:42px; display:flex; align-items:center; justify-content:center; border-radius:7px;}
.pg-title{font-family:"Segoe UI",Arial,sans-serif; font-weight:700; font-size:1.18rem; margin:0; color:var(--ink);}
.pg-sub{font-size:.8rem; margin:2px 0 0; color:var(--muted);}
.pg-spacer{flex:1}
.pg-pill{background:#f2f5f0; color:#425449; border:1px solid var(--line);
  padding:5px 10px; border-radius:6px; font-size:.75rem; font-weight:600; white-space:nowrap;}

/* Calm sage control rail; clear contrast for labels and actions. */
[data-testid="stSidebar"]{background:#edf1eb; border-right:1px solid var(--line);}
[data-testid="stSidebar"] *{color:var(--ink);}
[data-testid="stSidebar"] label{color:#58675d; font-weight:600;}
[data-testid="stSidebar"] [data-testid="stExpander"]{border:1px solid #d6ded5;
  border-radius:7px; background:rgba(255,254,250,.78);}
[data-testid="stSidebar"] hr{border-color:#d3ddd3;}

/* Role-aware workspace navigation; render one working area at a time. */
.stRadio [role="radiogroup"]{gap:4px; padding:2px 0 9px; border-bottom:1px solid var(--line);}
.stRadio [role="radiogroup"]>label{padding:6px 11px; border:1px solid transparent;
  border-radius:6px; color:var(--muted); font-weight:600;}
.stRadio [role="radiogroup"]>label:has(input:checked){
  background:#e6eee8; border-color:#d3dfd6; color:var(--brand-2);}

/* Flat, legible data surfaces; keep accent color for the number itself. */
[data-testid="stMetric"]{background:var(--card); border:1px solid var(--line);
  border-radius:7px; padding:12px 14px; box-shadow:none;}
[data-testid="stMetricValue"]{font-family:"Segoe UI",Arial,sans-serif; color:var(--brand-2); font-weight:700;}
[data-testid="stMetricLabel"]{color:var(--muted); font-weight:600;}
[data-testid="stDataFrame"]{border:1px solid var(--line); border-radius:7px; overflow:hidden;}
[data-testid="stImage"] img{border:1px solid var(--line); border-radius:6px;}

.stButton>button{border-radius:6px; font-weight:600; border:1px solid #cfd9d0;
  transition:background-color .15s ease, border-color .15s ease;
  background:var(--card); color:var(--ink);}
.stButton>button:hover{border-color:#8da896; background:#f2f6f1;}
[data-testid="stSidebar"] .stButton>button{background:var(--brand); color:#fff !important; border-color:var(--brand);}
[data-testid="stSidebar"] .stButton>button:hover{background:var(--brand-2); border-color:var(--brand-2);}

.pg-card{background:var(--card); border:1px solid var(--line); border-radius:8px;
  padding:20px 22px; box-shadow:none;}
.pg-chip{display:inline-flex; align-items:center; gap:6px; padding:4px 9px;
  border-radius:5px; font-size:.75rem; font-weight:700;}
.pg-chip.ok{background:#e7f0e9; color:#285b43;}
.pg-chip.warn{background:#f8efdd; color:#8c5d16;}
.pg-chip.bad{background:#f7e7e4; color:#a53835;}
.pg-caption{color:var(--muted); font-size:.86rem; line-height:1.5;}
.stAlert{border-radius:7px;}
:focus-visible{outline:3px solid #bf8739 !important; outline-offset:2px !important;}

/* Focused sign-in panel with the same system as the operations workspace. */
.pg-login{max-width:440px; margin:5vh auto 0;}
.pg-login .pg-card{padding:26px 28px;}
.pg-login-brand{display:flex; align-items:center; gap:12px; margin-bottom:8px;}
.pg-login-brand .pg-badge{background:var(--brand); color:#fff;}
.pg-demo{font-size:.78rem; color:var(--muted); background:#f0f4ef;
  border:1px solid #d9e4da; border-radius:6px; padding:9px 12px; margin-top:8px; line-height:1.7;}

@media (max-width: 760px){
  .block-container{padding: .75rem .75rem 2rem;}
  .pg-header{flex-wrap:wrap; padding:10px 12px;}
  .pg-spacer{display:none;}
  .pg-pill{font-size:.7rem;}
  .stRadio [role="radiogroup"]{flex-wrap:wrap;}
  .stRadio [role="radiogroup"]>label{padding:6px 8px; font-size:.82rem;}
}
@media (prefers-reduced-motion: reduce){*,*::before,*::after{scroll-behavior:auto !important; transition:none !important;}}
"""

# ------------------------------------------------------------------ dark theme
_DARK = """
:root{
  --brand:#80b799; --brand-2:#9ac6aa; --brand-ink:#d3e8da;
  --ink:#e8eee8; --muted:#a6b3a8; --line:#34443a;
  --bg:#172019; --card:#202c23; --sage:#2b3a2f;
  --accent:#e0b36b; --danger:#e18379; --ok:#80b799;
}
.stApp, .stApp p, .stApp li, .stApp span, .stApp label, .stApp h1,.stApp h2,.stApp h3,.stApp h4{color:var(--ink);}
[data-testid="stSidebar"]{background:#1d2a21; border-color:var(--line);}
[data-testid="stSidebar"] *{color:var(--ink) !important;}
[data-testid="stSidebar"] label{color:var(--muted) !important;}
[data-testid="stSidebar"] [data-testid="stExpander"]{background:#202c23; border-color:var(--line);}
[data-testid="stSidebar"] hr{border-color:var(--line);}
.pg-header{background:var(--card); border-color:var(--line); border-left-color:var(--brand);}
.pg-badge{background:var(--sage); color:var(--brand-2);}
.pg-title{color:var(--ink);}.pg-sub{color:var(--muted);}
.pg-pill{background:#2a382e; color:#dce8dd; border-color:#3b4c40;}
.stRadio [role="radiogroup"]>label:has(input:checked){background:#2a3a30; border-color:#3d5143; color:var(--brand-2);}
.stTextInput input, .stNumberInput input, .stTextArea textarea,
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"]>div{
  background:#202c23 !important; color:var(--ink) !important; border-color:var(--line) !important;}
.stButton>button{background:var(--card); color:var(--ink); border-color:var(--line);}
.stButton>button:hover{background:#2a382e; border-color:#536858;}
[data-testid="stMetricValue"]{color:var(--brand-2);}
.pg-chip.ok{background:#263d2c; color:#a8d1b4;}
.pg-chip.warn{background:#453922; color:#e8c47f;}
.pg-chip.bad{background:#492c29; color:#efaaa1;}
.pg-demo{background:#26352a; color:#bdcbbc; border-color:#3a4a3b;}
"""

# ------------------------------------------------------------------ RTL (Arabic)
_RTL = """
.stApp, [data-testid="stSidebar"]{direction:rtl;}
html, body, [class*="css"], .stApp, [data-testid="stSidebar"] *{font-family:'Cairo','Inter',sans-serif;}
.pg-header{direction:rtl;} .block-container{text-align:right;}
[data-testid="stSidebar"] label, .stApp p, .stApp label{text-align:right;}
.stRadio [role="radiogroup"]{direction:rtl;}
"""


def inject(theme: str = "light", lang: str = "en"):
    css = _BASE
    if theme == "dark":
        css += _DARK
    if lang == "ar":
        css += _RTL
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def header(detector_label: str, farm: str, house: str, age: int, t):
    age_badge = (f'<div class="pg-pill">📅 {age} '
                 f'{("يوم" if t("language") == "اللغة" else "d")}</div>') if age is not None else ""
    st.markdown(f"""
<div class="pg-header">
  <div class="pg-badge">🐔</div>
  <div>
    <p class="pg-title">{t('app_title')}</p>
    <p class="pg-sub">{t('app_sub')}</p>
  </div>
  <div class="pg-spacer"></div>
  <div class="pg-pill">🎥 {detector_label}</div>
  <div class="pg-pill">🏠 {farm} / {house}</div>
  {age_badge}
</div>
""", unsafe_allow_html=True)


def chip(text: str, kind: str = "ok") -> str:
    return f'<span class="pg-chip {kind}">{text}</span>'
