"""
Run: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import os, sys, pickle
import plotly.graph_objects as go
from datetime import date
from collections import defaultdict

# ── Auto-train on first deploy (Streamlit Cloud has no artifacts) ─────────────
if not os.path.exists("artifacts/model.pkl"):
    st.info("First run — training model on 49k matches (~60 seconds). Please wait...")
    _root = os.path.dirname(os.path.abspath(__file__))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    import subprocess
    subprocess.run([sys.executable, "model/train.py"], check=True)
    st.rerun()

from model.elo import load_elo, save_elo, update_elo, get_elo
from model.predict import predict_match, load_model, load_form_history, get_rank_info

st.set_page_config(
    page_title="WC 2026 Predictor",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── hide default streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1rem !important; }

/* ── hero banner ── */
.hero {
    background: linear-gradient(135deg, #0a3d1f 0%, #155d32 40%, #1a7a42 70%, #0d2e17 100%);
    border-radius: 20px;
    padding: 2.4rem 2rem 2rem;
    margin-bottom: 1.6rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    box-shadow: 0 8px 32px rgba(0,0,0,0.35);
}
.hero::before {
    content: '';
    position: absolute; inset: 0;
    background: repeating-linear-gradient(
        90deg,
        transparent, transparent 60px,
        rgba(255,255,255,0.03) 60px, rgba(255,255,255,0.03) 61px
    ),
    repeating-linear-gradient(
        0deg,
        transparent, transparent 60px,
        rgba(255,255,255,0.03) 60px, rgba(255,255,255,0.03) 61px
    );
    pointer-events: none;
}
.hero-title {
    font-size: 2.8rem; font-weight: 900; letter-spacing: -1px;
    color: #fff; margin: 0; text-shadow: 0 2px 12px rgba(0,0,0,0.4);
}
.hero-title span { color: #f0c040; }
.hero-sub {
    color: rgba(255,255,255,0.65); font-size: 0.9rem;
    margin-top: 0.5rem; letter-spacing: 0.5px;
}
.hero-badges {
    display: flex; gap: 0.5rem; justify-content: center; margin-top: 1rem; flex-wrap: wrap;
}
.badge {
    background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.2);
    color: rgba(255,255,255,0.85); font-size: 0.72rem; font-weight: 600;
    padding: 0.2rem 0.7rem; border-radius: 999px; letter-spacing: 0.5px;
}

/* ── tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0; background: #0d1f12; border-radius: 12px;
    padding: 4px; margin-bottom: 1.2rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px; padding: 0.55rem 1.4rem;
    color: rgba(255,255,255,0.55); font-weight: 600; font-size: 0.85rem;
    border: none; background: transparent; transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #1a7a42, #25a55b) !important;
    color: #fff !important; box-shadow: 0 2px 8px rgba(26,122,66,0.5);
}
.stTabs [data-baseweb="tab-panel"] { padding: 0; }

/* ── team selector card ── */
.team-selector-wrap { position: relative; }
.team-display {
    background: linear-gradient(135deg, #0f2318, #162d1e);
    border: 2px solid #1e4a2a;
    border-radius: 16px; padding: 1.2rem 1rem 1rem;
    text-align: center; transition: border-color 0.2s;
}
.team-display:hover { border-color: #2ecc71; }
.team-flag  { font-size: 3.5rem; line-height: 1; margin-bottom: 0.3rem; }
.team-label { font-size: 1.1rem; font-weight: 700; color: #fff; }
.team-meta  { font-size: 0.72rem; color: #4CAF50; margin-top: 0.25rem; font-weight: 600; }

/* ── vs divider ── */
.vs-wrap {
    display: flex; align-items: center; justify-content: center;
    height: 100%; padding-top: 0.5rem;
}
.vs-circle {
    width: 52px; height: 52px; border-radius: 50%;
    background: linear-gradient(135deg, #f0c040, #e0a820);
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem; font-weight: 900; color: #0a3d1f;
    box-shadow: 0 4px 16px rgba(240,192,64,0.4);
}

/* ── predict button ── */
div[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #f0c040 0%, #e8a820 100%) !important;
    color: #0a3d1f !important; font-weight: 800 !important;
    font-size: 1rem !important; letter-spacing: 0.5px !important;
    border: none !important; border-radius: 12px !important;
    padding: 0.75rem 2rem !important;
    box-shadow: 0 4px 20px rgba(240,192,64,0.4) !important;
    transition: all 0.2s !important;
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 24px rgba(240,192,64,0.6) !important;
}

/* ── result banner ── */
.result-banner {
    border-radius: 16px; padding: 1.4rem 2rem;
    text-align: center; margin: 1rem 0;
}
.result-banner.win {
    background: linear-gradient(135deg, #0a3d1f, #1a7a42);
    border: 2px solid #2ecc71;
    box-shadow: 0 4px 24px rgba(46,204,113,0.25);
}
.result-banner.draw {
    background: linear-gradient(135deg, #2a2000, #4a3800);
    border: 2px solid #f0c040;
    box-shadow: 0 4px 24px rgba(240,192,64,0.25);
}
.result-label { font-size: 0.8rem; font-weight: 600; letter-spacing: 1.5px; opacity: 0.7; color: #fff; text-transform: uppercase; }
.result-team  { font-size: 2rem; font-weight: 900; color: #fff; margin: 0.3rem 0 0; }
.result-team span { color: #f0c040; }

/* ── prob bar ── */
.prob-row {
    display: flex; align-items: center; gap: 0.8rem; margin: 0.5rem 0;
}
.prob-label { width: 130px; font-size: 0.82rem; font-weight: 600; color: #ccc; text-align: right; flex-shrink: 0; }
.prob-track {
    flex: 1; height: 28px; background: rgba(255,255,255,0.07);
    border-radius: 8px; overflow: hidden; position: relative;
}
.prob-fill {
    height: 100%; border-radius: 8px; display: flex;
    align-items: center; padding-left: 10px;
    font-size: 0.82rem; font-weight: 700; color: #fff;
    transition: width 0.6s ease;
}
.prob-fill.home  { background: linear-gradient(90deg, #1a7a42, #2ecc71); }
.prob-fill.draw  { background: linear-gradient(90deg, #7a6a00, #f0c040); }
.prob-fill.away  { background: linear-gradient(90deg, #1a3a7a, #4088f0); }

/* ── stat card ── */
.stat-card {
    background: linear-gradient(135deg, #0f2318, #162d1e);
    border: 1px solid #1e4a2a; border-radius: 14px;
    padding: 1rem 1.2rem; text-align: center;
}
.stat-card .stat-val { font-size: 1.9rem; font-weight: 900; color: #f0c040; }
.stat-card .stat-lbl { font-size: 0.75rem; font-weight: 600; color: rgba(255,255,255,0.5); text-transform: uppercase; letter-spacing: 0.8px; margin-top: 0.15rem; }

/* ── team info strip ── */
.team-strip {
    background: linear-gradient(135deg, #0f2318, #162d1e);
    border: 1px solid #1e4a2a; border-radius: 12px;
    padding: 0.9rem 1.2rem; display: flex;
    align-items: center; gap: 0.8rem;
}
.strip-flag { font-size: 1.8rem; }
.strip-name { font-weight: 700; color: #fff; font-size: 0.95rem; }
.strip-meta { font-size: 0.72rem; color: #4CAF50; margin-top: 1px; }

/* scoreboard css removed — layout now uses st.columns */

/* ── group table ── */
.grp-header {
    background: linear-gradient(90deg, #0a3d1f, #1a7a42);
    color: #fff; font-weight: 800; font-size: 0.95rem;
    padding: 0.5rem 1rem; border-radius: 8px 8px 0 0;
    letter-spacing: 0.5px;
}
.grp-table { border-radius: 0 0 10px 10px; overflow: hidden; margin-bottom: 1.2rem; }

/* ── log section ── */
.log-card {
    background: linear-gradient(135deg, #0f2318, #162d1e);
    border: 1px solid #1e4a2a; border-radius: 16px; padding: 1.5rem;
}
.score-display {
    font-size: 3rem; font-weight: 900; color: #f0c040;
    text-align: center; line-height: 1;
}
.score-sep {
    font-size: 2rem; color: rgba(255,255,255,0.3);
    text-align: center; padding-top: 0.6rem;
}

/* ── number input styling ── */
div[data-testid="stNumberInput"] input {
    font-size: 1.8rem !important; font-weight: 900 !important;
    text-align: center !important; color: #f0c040 !important;
    background: rgba(255,255,255,0.05) !important;
    border: 2px solid #1e4a2a !important; border-radius: 10px !important;
}

/* ── selectbox styling ── */
div[data-baseweb="select"] > div {
    background: #0f2318 !important;
    border: 1.5px solid #1e4a2a !important;
    border-radius: 10px !important; color: #fff !important;
}

/* ── checkbox ── */
div[data-testid="stCheckbox"] label { color: rgba(255,255,255,0.75) !important; }

/* ── success / info alerts ── */
div[data-testid="stAlert"] {
    border-radius: 12px !important; border: none !important;
}

/* ── dataframe ── */
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
.dvn-scroller { scrollbar-width: thin; }

/* ── dark overall page background ── */
.stApp { background: #06150c; }
section[data-testid="stSidebar"] { background: #0a1a10; }

/* ── section header ── */
.section-header {
    font-size: 1.1rem; font-weight: 800; color: #fff;
    letter-spacing: 0.3px; margin-bottom: 0.8rem;
    display: flex; align-items: center; gap: 0.5rem;
}
.section-header::after {
    content: ''; flex: 1; height: 1px; background: #1e4a2a;
}

/* ── accuracy ring container ── */
.accuracy-wrap {
    display: flex; align-items: center; justify-content: center;
    gap: 2rem; flex-wrap: wrap; margin: 1rem 0;
}

/* ── elo bar ── */
.elo-bar-row {
    display: flex; align-items: center; gap: 0.7rem; margin: 0.35rem 0;
}
.elo-bar-name { width: 160px; font-size: 0.78rem; color: #ccc; text-align: right; flex-shrink: 0; }
.elo-bar-track {
    flex: 1; height: 20px; background: rgba(255,255,255,0.05);
    border-radius: 6px; overflow: hidden;
}
.elo-bar-fill {
    height: 100%; background: linear-gradient(90deg, #1a7a42, #f0c040);
    border-radius: 6px;
}
.elo-bar-val { width: 45px; font-size: 0.78rem; font-weight: 700; color: #f0c040; }

/* ── neutral venue toggle ── */
.stCheckbox { color: #aaa; }
</style>
""", unsafe_allow_html=True)

# ── Data & constants ──────────────────────────────────────────────────────────
GROUPS = {
    "A": ["Mexico", "South Africa", "Korea Republic", "Czechia"],
    "B": ["Canada", "Bosnia and Herzegovina", "Switzerland", "Qatar"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["USA", "Türkiye", "Australia", "Paraguay"],
    "E": ["Germany", "Curaçao", "Côte d'Ivoire", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "IR Iran", "New Zealand"],
    "H": ["Spain", "Cabo Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "Congo DR", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}
ALL_TEAMS     = sorted([t for ts in GROUPS.values() for t in ts])
TEAM_TO_GROUP = {t: g for g, ts in GROUPS.items() for t in ts}

FLAGS = {
    "Argentina":"🇦🇷","France":"🇫🇷","Brazil":"🇧🇷","England":"🏴󠁧󠁢󠁥󠁮󠁧󠁿",
    "Spain":"🇪🇸","Portugal":"🇵🇹","Germany":"🇩🇪","Netherlands":"🇳🇱",
    "Belgium":"🇧🇪","Croatia":"🇭🇷","USA":"🇺🇸","Mexico":"🇲🇽",
    "Morocco":"🇲🇦","Senegal":"🇸🇳","Japan":"🇯🇵","Korea Republic":"🇰🇷",
    "Switzerland":"🇨🇭","Uruguay":"🇺🇾","Colombia":"🇨🇴","Ecuador":"🇪🇨",
    "Australia":"🇦🇺","Canada":"🇨🇦","Qatar":"🇶🇦","Saudi Arabia":"🇸🇦",
    "IR Iran":"🇮🇷","Egypt":"🇪🇬","Ghana":"🇬🇭","Tunisia":"🇹🇳",
    "Côte d'Ivoire":"🇨🇮","South Africa":"🇿🇦","Czechia":"🇨🇿",
    "Austria":"🇦🇹","Sweden":"🇸🇪","Norway":"🇳🇴","Scotland":"🏴󠁧󠁢󠁳󠁣󠁴󠁿",
    "Türkiye":"🇹🇷","Algeria":"🇩🇿","Iraq":"🇮🇶","Jordan":"🇯🇴",
    "Paraguay":"🇵🇾","Panama":"🇵🇦","Haiti":"🇭🇹","Bosnia and Herzegovina":"🇧🇦",
    "New Zealand":"🇳🇿","Cabo Verde":"🇨🇻","Congo DR":"🇨🇩",
    "Uzbekistan":"🇺🇿","Curaçao":"🇨🇼",
}
def flag(t): return FLAGS.get(t, "🏳")

@st.cache_data
def load_rank_lookup():
    df = pd.read_csv("data/rankings.csv")
    df["rank_date"] = pd.to_datetime(df["rank_date"])
    NF = {"Czech Republic":"Czechia","Ivory Coast":"Côte d'Ivoire","South Korea":"Korea Republic",
          "United States":"USA","Iran":"IR Iran","Turkey":"Türkiye","Curacao":"Curaçao"}
    df["country_full"] = df["country_full"].replace(NF)
    latest = df.sort_values("rank_date").groupby("country_full").tail(1)
    return {r["country_full"]: (r["rank"], r["total_points"]) for _, r in latest.iterrows()}

RANK_LOOKUP  = load_rank_lookup()
MODEL_BUNDLE = load_model("artifacts/model.pkl")

if "elo"          not in st.session_state: st.session_state.elo          = load_elo("artifacts/elo.pkl")
if "form_history" not in st.session_state: st.session_state.form_history = load_form_history("artifacts/form_history.pkl")
if "predictions"  not in st.session_state:
    st.session_state.predictions = (
        pd.read_csv("data/wc2026_results.csv").to_dict("records")
        if os.path.exists("data/wc2026_results.csv") else []
    )

def _apply_to_standings(s, rec):
    h, a = rec["home_team"], rec["away_team"]
    hs, as_ = int(rec["home_score"]), int(rec["away_score"])
    gh, ga = TEAM_TO_GROUP.get(h), TEAM_TO_GROUP.get(a)
    if not gh or not ga: return
    sr = s[gh][h]; sr["P"]+=1; sr["GF"]+=hs; sr["GA"]+=as_
    tr = s[ga][a]; tr["P"]+=1; tr["GF"]+=as_; tr["GA"]+=hs
    if hs>as_:    sr["W"]+=1; sr["Pts"]+=3; tr["L"]+=1
    elif hs==as_: sr["D"]+=1; sr["Pts"]+=1; tr["D"]+=1; tr["Pts"]+=1
    else:         sr["L"]+=1; tr["W"]+=1; tr["Pts"]+=3

if "standings" not in st.session_state:
    st.session_state.standings = {
        g: {t: {"P":0,"W":0,"D":0,"L":0,"GF":0,"GA":0,"Pts":0} for t in ts}
        for g, ts in GROUPS.items()
    }
    for rec in st.session_state.predictions:
        if rec.get("home_score") is not None:
            _apply_to_standings(st.session_state.standings, rec)

def save_result(rec):
    df_new = pd.DataFrame([rec])
    path = "data/wc2026_results.csv"
    if os.path.exists(path):
        pd.concat([pd.read_csv(path), df_new]).to_csv(path, index=False)
    else:
        df_new.to_csv(path, index=False)

# ── Hero banner ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">⚽ FIFA World Cup <span>2026</span> Predictor</div>
  <div class="hero-sub">USA · Canada · Mexico &nbsp;|&nbsp; 48 teams · 12 groups · June–July 2026</div>
  <div class="hero-badges">
    <span class="badge">SVM MODEL</span>
    <span class="badge">ELO RATINGS</span>
    <span class="badge">49K MATCHES</span>
    <span class="badge">TIMESERIES CV</span>
    <span class="badge">LIVE ELO UPDATES</span>
  </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["⚡ Predict Match", "📋 Log Result", "🏆 Group Standings", "📈 Stats & Elo"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — PREDICT
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    col_home, col_vs, col_away = st.columns([5, 1, 5])

    with col_home:
        home = st.selectbox("", ALL_TEAMS, key="pred_home",
                            format_func=lambda t: f"{flag(t)}  {t}",
                            label_visibility="collapsed")
        h_rank, h_pts = get_rank_info(home, RANK_LOOKUP)
        h_elo = round(get_elo(st.session_state.elo, home))
        st.markdown(f"""
        <div class="team-display">
            <div class="team-flag">{flag(home)}</div>
            <div class="team-label">{home}</div>
            <div class="team-meta">Elo {h_elo} &nbsp;·&nbsp; FIFA #{int(h_rank)} &nbsp;·&nbsp; Group {TEAM_TO_GROUP.get(home,'?')}</div>
        </div>""", unsafe_allow_html=True)

    with col_vs:
        st.markdown("""
        <div style="display:flex;align-items:center;justify-content:center;height:100%;padding-top:2.5rem">
            <div class="vs-circle">VS</div>
        </div>""", unsafe_allow_html=True)

    with col_away:
        away_opts = [t for t in ALL_TEAMS if t != home]
        away = st.selectbox("", away_opts, key="pred_away",
                            format_func=lambda t: f"{flag(t)}  {t}",
                            label_visibility="collapsed")
        a_rank, a_pts = get_rank_info(away, RANK_LOOKUP)
        a_elo = round(get_elo(st.session_state.elo, away))
        st.markdown(f"""
        <div class="team-display">
            <div class="team-flag">{flag(away)}</div>
            <div class="team-label">{away}</div>
            <div class="team-meta">Elo {a_elo} &nbsp;·&nbsp; FIFA #{int(a_rank)} &nbsp;·&nbsp; Group {TEAM_TO_GROUP.get(away,'?')}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    nc1, nc2 = st.columns([1, 4])
    with nc1:
        neutral = st.checkbox("Neutral venue", value=True)
    with nc2:
        predict_btn = st.button("⚡  PREDICT MATCH", type="primary", use_container_width=True)

    if predict_btn:
        with st.spinner("Calculating..."):
            result = predict_match(
                home, away, st.session_state.elo,
                st.session_state.form_history,
                RANK_LOOKUP, MODEL_BUNDLE, neutral
            )

        hw, dw, aw = result["home_win"], result["draw"], result["away_win"]

        # Result banner
        if hw >= dw and hw >= aw:
            st.markdown(f"""
            <div class="result-banner win">
                <div class="result-label">PREDICTED WINNER</div>
                <div class="result-team">{flag(home)} <span>{home}</span></div>
            </div>""", unsafe_allow_html=True)
        elif aw >= dw and aw >= hw:
            st.markdown(f"""
            <div class="result-banner win">
                <div class="result-label">PREDICTED WINNER</div>
                <div class="result-team">{flag(away)} <span>{away}</span></div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-banner draw">
                <div class="result-label">MOST LIKELY RESULT</div>
                <div class="result-team">🤝 <span>Draw</span></div>
            </div>""", unsafe_allow_html=True)

        # Plotly donut charts
        st.markdown("<div class='section-header' style='margin-top:1.2rem'>Probability Breakdown</div>", unsafe_allow_html=True)

        pc1, pc2, pc3 = st.columns(3)
        for col, label, val, color, emoji in [
            (pc1, f"{home} Win", hw, "#2ecc71", flag(home)),
            (pc2, "Draw",        dw, "#f0c040", "🤝"),
            (pc3, f"{away} Win", aw, "#4088f0", flag(away)),
        ]:
            fig = go.Figure(go.Pie(
                values=[val, 100 - val],
                hole=0.72,
                marker_colors=[color, "rgba(255,255,255,0.06)"],
                textinfo="none",
                hoverinfo="skip",
            ))
            fig.update_layout(
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                annotations=[dict(
                    text=f"<b>{val}%</b>",
                    x=0.5, y=0.5, font_size=22,
                    font_color=color, showarrow=False
                )],
                height=180,
            )
            with col:
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                st.markdown(
                    f"<div style='text-align:center;font-size:0.82rem;font-weight:600;"
                    f"color:rgba(255,255,255,0.7);margin-top:-1rem'>{emoji} {label}</div>",
                    unsafe_allow_html=True
                )

        # Probability bars
        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="prob-row">
            <div class="prob-label">{flag(home)} {home}</div>
            <div class="prob-track">
                <div class="prob-fill home" style="width:{hw}%">{hw}%</div>
            </div>
        </div>
        <div class="prob-row">
            <div class="prob-label">🤝 Draw</div>
            <div class="prob-track">
                <div class="prob-fill draw" style="width:{dw}%">{dw}%</div>
            </div>
        </div>
        <div class="prob-row">
            <div class="prob-label">{flag(away)} {away}</div>
            <div class="prob-track">
                <div class="prob-fill away" style="width:{aw}%">{aw}%</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Elo comparison bar
        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        st.markdown("<div class='section-header'>Elo Comparison</div>", unsafe_allow_html=True)
        max_elo = max(result["home_elo"], result["away_elo"], 2000)
        elo_h_pct = round(result["home_elo"] / max_elo * 100, 1)
        elo_a_pct = round(result["away_elo"] / max_elo * 100, 1)
        st.markdown(f"""
        <div class="prob-row">
            <div class="prob-label">{flag(home)} {home}</div>
            <div class="prob-track">
                <div class="prob-fill home" style="width:{elo_h_pct}%">{result['home_elo']}</div>
            </div>
        </div>
        <div class="prob-row">
            <div class="prob-label">{flag(away)} {away}</div>
            <div class="prob-track">
                <div class="prob-fill away" style="width:{elo_a_pct}%">{result['away_elo']}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Store prediction
        st.session_state.predictions.append({
            "date": str(date.today()),
            "home_team": home, "away_team": away,
            "predicted": result["predicted"],
            "home_win_pct": hw, "draw_pct": dw, "away_win_pct": aw,
            "home_score": None, "away_score": None, "correct": None,
        })

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — LOG RESULT (PIN protected)
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    # ── PIN gate ─────────────────────────────────────────────────────────────
    CORRECT_PIN = st.secrets.get("LOG_PIN", "377982")
    if "pin_unlocked" not in st.session_state:
        st.session_state.pin_unlocked = False

    if not st.session_state.pin_unlocked:
        st.markdown("""
        <div style='max-width:380px;margin:2rem auto;background:#0f2318;border:2px solid #1e4a2a;
        border-radius:20px;padding:2.5rem 2rem;text-align:center'>
            <div style='font-size:2.5rem;margin-bottom:0.5rem'>🔒</div>
            <div style='font-size:1.2rem;font-weight:800;color:#fff;margin-bottom:0.3rem'>Admin Access Required</div>
            <div style='font-size:0.82rem;color:rgba(255,255,255,0.45);margin-bottom:1.5rem'>
                Enter PIN to log match results
            </div>
        </div>
        """, unsafe_allow_html=True)

        _, pin_col, _ = st.columns([2, 3, 2])
        with pin_col:
            pin_input = st.text_input("PIN", type="password", placeholder="Enter PIN",
                                      label_visibility="collapsed", key="pin_field")
            if st.button("Unlock", type="primary", use_container_width=True):
                if pin_input == CORRECT_PIN:
                    st.session_state.pin_unlocked = True
                    st.rerun()
                else:
                    st.error("Incorrect PIN.")

        st.markdown("""
        <div style='text-align:center;margin-top:1.5rem;color:rgba(255,255,255,0.3);font-size:0.78rem'>
            Visitors can still use the Predict tab freely.
        </div>
        """, unsafe_allow_html=True)

    else:
        # ── Unlocked: show full form ──────────────────────────────────────────
        st.markdown("""
        <div style='display:flex;align-items:center;gap:0.5rem;margin-bottom:1rem'>
            <span style='color:#2ecc71;font-size:0.85rem;font-weight:700'>🔓 Admin unlocked</span>
            <span style='color:rgba(255,255,255,0.3);font-size:0.78rem'> — session only</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div class='section-header'>Enter Final Score</div>", unsafe_allow_html=True)

        lc1, lc2 = st.columns(2)
        with lc1:
            log_home = st.selectbox("Home team", ALL_TEAMS, key="log_home",
                                    format_func=lambda t: f"{flag(t)}  {t}")
        with lc2:
            log_away = st.selectbox("Away team", [t for t in ALL_TEAMS if t != log_home],
                                    key="log_away", format_func=lambda t: f"{flag(t)}  {t}")

        sc1, sc2, sc3 = st.columns([4, 1, 4])
        with sc1:
            st.markdown(f"<div style='text-align:center;color:rgba(255,255,255,0.6);font-size:0.8rem;font-weight:600;margin-bottom:4px'>{flag(log_home)} {log_home}</div>", unsafe_allow_html=True)
            score_home = st.number_input("Home goals", min_value=0, max_value=20, value=0,
                                         step=1, label_visibility="collapsed", key="sh")
        with sc2:
            st.markdown("<div style='text-align:center;font-size:2rem;color:rgba(255,255,255,0.3);padding-top:0.3rem'>–</div>", unsafe_allow_html=True)
        with sc3:
            st.markdown(f"<div style='text-align:center;color:rgba(255,255,255,0.6);font-size:0.8rem;font-weight:600;margin-bottom:4px'>{flag(log_away)} {log_away}</div>", unsafe_allow_html=True)
            score_away = st.number_input("Away goals", min_value=0, max_value=20, value=0,
                                         step=1, label_visibility="collapsed", key="sa")

        match_date = st.date_input("Match date", value=date.today())
        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)

        if st.button("✅  SUBMIT RESULT", type="primary", use_container_width=True):
            update_elo(st.session_state.elo, log_home, log_away,
                       score_home, score_away, "FIFA World Cup")
            save_elo(st.session_state.elo, "artifacts/elo.pkl")

            hp, ap = (3,0) if score_home>score_away else ((1,1) if score_home==score_away else (0,3))
            fh = st.session_state.form_history
            fh.setdefault(log_home, []).append(hp)
            fh.setdefault(log_away, []).append(ap)
            with open("artifacts/form_history.pkl","wb") as f: pickle.dump(fh, f)

            actual = (f"{log_home} win" if score_home>score_away
                      else (f"{log_away} win" if score_home<score_away else "Draw"))
            correct = None
            for rec in reversed(st.session_state.predictions):
                if (rec["home_team"]==log_home and rec["away_team"]==log_away
                        and rec["correct"] is None and rec["home_score"] is None):
                    correct = rec["predicted"] == actual
                    rec.update({"correct": correct, "home_score": score_home, "away_score": score_away})
                    break

            _predicted = None
            for rec in reversed(st.session_state.predictions):
                if rec["home_team"] == log_home and rec["away_team"] == log_away:
                    _predicted = rec.get("predicted")
                    break
            save_result({"date": str(match_date), "home_team": log_home, "away_team": log_away,
                         "home_score": score_home, "away_score": score_away,
                         "result": actual, "predicted": _predicted, "correct": correct})
            _apply_to_standings(st.session_state.standings,
                                {"home_team": log_home, "away_team": log_away,
                                 "home_score": score_home, "away_score": score_away})

            icon = "✅" if correct else ("❌" if correct is False else "—")
            st.success(f"**{flag(log_home)} {log_home} {score_home} – {score_away} {flag(log_away)} {log_away}** logged. Elo updated. Prediction: {icon}")

        # Recent results as scoreboards (inside else/unlocked block)
        logged = [r for r in st.session_state.predictions if r.get("home_score") is not None]
        if logged:
            st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
            st.markdown("<div class='section-header'>Recent Results</div>", unsafe_allow_html=True)
            for r in logged[-5:][::-1]:
                if r.get("correct") is True:
                    verdict_color, verdict_text = "#2ecc71", "✓ CORRECT"
                elif r.get("correct") is False:
                    verdict_color, verdict_text = "#e74c3c", "✗ WRONG"
                else:
                    verdict_color, verdict_text = "#888", "—"

                ca, cb, cc = st.columns([4, 3, 4])
                with ca:
                    st.markdown(
                        f"<div style='background:#0f2318;border:1px solid #1e4a2a;border-radius:14px;"
                        f"padding:1rem 1.2rem;text-align:center'>"
                        f"<div style='font-size:1.5rem;font-weight:900;color:#fff'>{r['home_team']}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                with cb:
                    st.markdown(
                        f"<div style='background:#0a1a10;border:1px solid #1e4a2a;border-radius:14px;"
                        f"padding:0.9rem 0.5rem;text-align:center'>"
                        f"<div style='font-size:2.4rem;font-weight:900;color:#f0c040;line-height:1'>"
                        f"{int(r['home_score'])} – {int(r['away_score'])}</div>"
                        f"<div style='font-size:0.68rem;color:rgba(255,255,255,0.35);margin-top:4px'>{r['date']}</div>"
                        f"<div style='font-size:0.7rem;font-weight:700;color:{verdict_color};"
                        f"margin-top:4px;letter-spacing:0.5px'>{verdict_text}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                with cc:
                    st.markdown(
                        f"<div style='background:#0f2318;border:1px solid #1e4a2a;border-radius:14px;"
                        f"padding:1rem 1.2rem;text-align:center'>"
                        f"<div style='font-size:1.5rem;font-weight:900;color:#fff'>{r['away_team']}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — GROUP STANDINGS
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("<div class='section-header'>All Groups · Top 2 advance to Round of 32</div>", unsafe_allow_html=True)
    cols3 = st.columns(3)
    for idx, (gname, teams) in enumerate(GROUPS.items()):
        rows = []
        for team in teams:
            s = st.session_state.standings[gname][team]
            rows.append({
                "": f"{flag(team)} {team}",
                "P": s["P"], "W": s["W"], "D": s["D"], "L": s["L"],
                "GF": s["GF"], "GA": s["GA"],
                "GD": s["GF"]-s["GA"], "Pts": s["Pts"],
            })
        df_g = (pd.DataFrame(rows)
                .sort_values(["Pts","GD","GF"], ascending=False)
                .reset_index(drop=True))
        df_g.index = ["🥇","🥈","",""][:len(df_g)]

        with cols3[idx % 3]:
            st.markdown(f"<div class='grp-header'>Group {gname}</div>", unsafe_allow_html=True)
            st.dataframe(
                df_g,
                use_container_width=True,
                height=175,
                column_config={
                    "Pts": st.column_config.NumberColumn("Pts", format="%d"),
                    "GD":  st.column_config.NumberColumn("GD",  format="%+d"),
                }
            )

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — STATS & ELO
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    evaluated     = [r for r in st.session_state.predictions if r.get("correct") is not None]
    total_preds   = len(st.session_state.predictions)
    correct_preds = sum(1 for r in evaluated if r["correct"])
    accuracy      = correct_preds / len(evaluated) * 100 if evaluated else 0

    # Accuracy ring + stat cards
    ac1, ac2 = st.columns([1, 2])
    with ac1:
        if evaluated:
            fig_acc = go.Figure(go.Pie(
                values=[accuracy, 100-accuracy],
                hole=0.72,
                marker_colors=["#2ecc71", "rgba(255,255,255,0.06)"],
                textinfo="none", hoverinfo="skip",
            ))
            fig_acc.update_layout(
                margin=dict(l=10,r=10,t=10,b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                annotations=[dict(
                    text=f"<b>{accuracy:.0f}%</b>",
                    x=0.5, y=0.5, font_size=28, font_color="#2ecc71", showarrow=False
                )],
                height=200,
            )
            st.plotly_chart(fig_acc, use_container_width=True, config={"displayModeBar": False})
            st.markdown("<div style='text-align:center;color:rgba(255,255,255,0.5);font-size:0.78rem;margin-top:-1rem'>ACCURACY</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='text-align:center;padding:3rem;color:rgba(255,255,255,0.3)'>No evaluated predictions yet</div>", unsafe_allow_html=True)

    with ac2:
        sc1, sc2, sc3 = st.columns(3)
        sc1.markdown(f"<div class='stat-card'><div class='stat-val'>{total_preds}</div><div class='stat-lbl'>Predicted</div></div>", unsafe_allow_html=True)
        sc2.markdown(f"<div class='stat-card'><div class='stat-val'>{correct_preds}</div><div class='stat-lbl'>Correct</div></div>", unsafe_allow_html=True)
        sc3.markdown(f"<div class='stat-card'><div class='stat-val'>{len(evaluated)}</div><div class='stat-lbl'>Evaluated</div></div>", unsafe_allow_html=True)

        if evaluated:
            st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
            df_eval = pd.DataFrame(evaluated[-8:][::-1])
            df_eval["correct"] = df_eval["correct"].map({True:"✅","True":"✅",False:"❌","False":"❌"})
            df_eval["Home"]  = df_eval["home_team"].apply(lambda t: f"{flag(t)} {t}")
            df_eval["Away"]  = df_eval["away_team"].apply(lambda t: f"{flag(t)} {t}")
            df_eval["Score"] = df_eval["home_score"].astype(int).astype(str)+" – "+df_eval["away_score"].astype(int).astype(str)
            if "predicted" not in df_eval.columns:
                df_eval["predicted"] = "—"
            st.dataframe(
                df_eval[["date","Home","Score","Away","predicted","correct"]]
                .rename(columns={"date":"Date","predicted":"Predicted","correct":"✓"}),
                use_container_width=True, hide_index=True, height=220,
            )

    # Elo leaderboard
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-header'>Elo Leaderboard — WC 2026 Teams</div>", unsafe_allow_html=True)

    elo_rows = sorted(
        [{"team": t, "elo": round(get_elo(st.session_state.elo, t)),
          "rank": int(get_rank_info(t, RANK_LOOKUP)[0]),
          "grp": TEAM_TO_GROUP[t]} for t in ALL_TEAMS],
        key=lambda r: r["elo"], reverse=True
    )
    max_elo = elo_rows[0]["elo"]

    for i, r in enumerate(elo_rows):
        pct = round(r["elo"] / max_elo * 100, 1)
        medal = ["🥇","🥈","🥉"][i] if i < 3 else f"#{i+1}"
        st.markdown(f"""
        <div class="elo-bar-row">
            <div class="elo-bar-name">{medal} {flag(r['team'])} {r['team']} <span style="color:#1e4a2a;font-size:0.68rem">Grp {r['grp']}</span></div>
            <div class="elo-bar-track">
                <div class="elo-bar-fill" style="width:{pct}%"></div>
            </div>
            <div class="elo-bar-val">{r['elo']}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div style='margin-top:1.5rem;padding:0.8rem 1rem;background:rgba(255,255,255,0.03);
    border-radius:10px;border:1px solid #1e4a2a;font-size:0.75rem;color:rgba(255,255,255,0.4)'>
    <b style='color:rgba(255,255,255,0.6)'>Model info:</b>
    SVM (RBF kernel, class_weight=balanced) &nbsp;·&nbsp;
    Features: elo_diff, home_adv, rank_adv, points_diff, k_factor, form_diff &nbsp;·&nbsp;
    Training: 28k matches (1990–2025) &nbsp;·&nbsp; Validation: TimeSeriesSplit 5-fold
    &nbsp;·&nbsp; Accuracy: 56.7 – 60.6%
    </div>
    """, unsafe_allow_html=True)
