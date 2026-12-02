"""TurboSentinel v2 - centre de controle de maintenance predictive (NASA C-MAPSS)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="TurboSentinel · Centre de contrôle", page_icon="🛰️", layout="wide")

# ============================================================================ DESIGN
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&display=swap');
html, body, [class*="css"] {font-family:'Inter',sans-serif;}
.block-container{padding-top:1rem;max-width:1400px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b1220 0%,#111a2e 100%);border-right:1px solid #1e293b}
#MainMenu, footer {visibility:hidden}

.hero{position:relative;overflow:hidden;border-radius:22px;padding:26px 32px;margin-bottom:16px;color:#fff;
      background:linear-gradient(120deg,#0ea5e9,#6366f1,#8b5cf6,#0ea5e9);background-size:300% 300%;
      animation:flow 14s ease infinite;box-shadow:0 10px 40px rgba(99,102,241,.35)}
.hero:after{content:"";position:absolute;right:-60px;top:-60px;width:260px;height:260px;border-radius:50%;
            background:radial-gradient(circle,rgba(255,255,255,.28),transparent 70%)}
.hero h1{margin:0;font-size:2.3rem;font-weight:800;letter-spacing:-.5px;color:#fff}
.hero p{margin:6px 0 10px 0;opacity:.95;color:#fff;font-size:1rem}
.chip{display:inline-block;background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.3);
      border-radius:999px;padding:3px 12px;margin:2px 6px 2px 0;font-size:.78rem;font-weight:600;color:#fff}
@keyframes flow{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}

.kpi{background:linear-gradient(145deg,rgba(30,41,59,.85),rgba(15,23,42,.9));border:1px solid #334155;
     border-radius:16px;padding:14px 18px;box-shadow:0 4px 18px rgba(0,0,0,.35)}
.kpi .l{margin:0;color:#94a3b8;font-size:.78rem;text-transform:uppercase;letter-spacing:.08em;font-weight:600}
.kpi .v{margin:2px 0 0 0;font-size:2rem;font-weight:800;color:#e2e8f0;line-height:1.15}
.kpi .s{margin:0;color:#64748b;font-size:.78rem}

.card{background:#111a2e;border:1px solid #243049;border-radius:16px;padding:14px 18px;margin-bottom:12px}
.card h4{margin:0 0 6px 0;color:#38bdf8;font-size:1rem;font-weight:700}
.card p{margin:0;color:#cbd5e1;font-size:.92rem;line-height:1.5}

.pill{display:inline-block;padding:2px 11px;border-radius:999px;font-size:.75rem;font-weight:700}
.pq{background:#111a2e;border:1px solid #243049;border-radius:14px;padding:12px 14px;border-left-width:5px}
.pq .t{font-weight:800;color:#e2e8f0;font-size:1.05rem}
.pq .r{font-size:1.7rem;font-weight:800;line-height:1.1}
.pq .m{color:#94a3b8;font-size:.78rem}

.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(52px,1fr));gap:6px}
.tile{border-radius:10px;padding:6px 0;text-align:center;color:#e2e8f0;line-height:1.1}
.tile b{display:block;font-size:.8rem}.tile span{font-size:.7rem;opacity:.85}

.chipx{display:inline-block;background:#1e293b;border:1px solid #334155;border-radius:10px;
       padding:5px 10px;margin:3px 4px 3px 0;font-size:.82rem;color:#cbd5e1}
button[data-baseweb="tab"]{font-weight:600}
</style>
""", unsafe_allow_html=True)

COLORS = {"Urgent": "#ef4444", "À planifier": "#f59e0b", "Normal": "#22c55e"}
ACTIONS = {"Urgent": "Retirer du service / maintenance immédiate",
           "À planifier": "Planifier la maintenance à la prochaine escale",
           "Normal": "Surveillance standard"}
TEMPLATE = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter, sans-serif", color="#cbd5e1"),
                colorway=["#38bdf8", "#818cf8", "#22c55e", "#f59e0b", "#ef4444", "#a78bfa"])


def style(fig, height=380, title=None):
    fig.update_layout(**TEMPLATE, height=height, margin=dict(t=50 if title else 20, b=20, l=10, r=10),
                      title=dict(text=title, font=dict(size=15)) if title else None,
                      hoverlabel=dict(bgcolor="#0f172a", font_size=12))
    fig.update_xaxes(gridcolor="rgba(148,163,184,.12)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", zeroline=False)
    return fig


def kpi(label, value, sub="", color="#e2e8f0"):
    return (f'<div class="kpi"><p class="l">{label}</p><p class="v" style="color:{color}">{value}</p>'
            f'<p class="s">{sub}</p></div>')


def pill(text, color):
    return f'<span class="pill" style="background:{color}22;color:{color};border:1px solid {color}">{text}</span>'


# ============================================================================ DONNEES
@st.cache_data
def load():
    fleet = pd.read_csv(BASE / "fleet.csv")
    sens = pd.read_csv(BASE / "sensors.csv")
    results = pd.read_csv(BASE / "results.csv")
    bench = pd.read_csv(BASE / "benchmark.csv")
    imp = pd.read_csv(BASE / "importance.csv")
    cfg = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
    return fleet, sens, results, bench, imp, cfg


fleet, sens, results, bench, imp, cfg = load()
biz, CAP = cfg["business"], cfg["cap"]


def total_cost(tau, p, y_raw, horizon, c_fail, c_maint, waste):
    """Maintenance si RUL prédite <= tau (coût + vie gaspillée) ; sinon attente : panne si RUL réelle <= horizon."""
    return float(np.where(p <= tau, c_maint + waste * y_raw, np.where(y_raw <= horizon, c_fail, 0.0)).sum())


# ============================================================================ BARRE LATERALE
with st.sidebar:
    st.markdown("## 🛰️ TurboSentinel")
    st.caption("Centre de contrôle · maintenance prédictive")
    st.divider()
    st.markdown("**⚙️ Seuils d'alerte**")
    urgent = st.slider("Urgent si RUL ≤ (cycles)", 5, 60, int(biz["urgent_below"]))
    plan = st.slider("À planifier si RUL ≤ (cycles)", urgent + 1, 120, max(int(biz["plan_below"]), urgent + 1))
    st.divider()
    st.markdown(f"**Modèle :** {cfg['model']['name']}  \n**Données :** {cfg['dataset']['name']}")
    st.caption("Les seuils pilotent tous les statuts, graphiques et plannings.")

fleet["statut"] = np.select([fleet["rul"] <= urgent, fleet["rul"] <= plan], ["Urgent", "À planifier"], "Normal")
fleet["action"] = fleet["statut"].map(ACTIONS)
fleet["rul_cap"] = np.minimum(fleet["rul_reelle"], CAP)
n = len(fleet)
counts = fleet["statut"].value_counts()
health = float(fleet["rul"].mean() / CAP * 100)

# ============================================================================ EN-TETE
st.markdown(
    f'<div class="hero"><h1>🛰️ TurboSentinel</h1>'
    f'<p>Estimer la durée de vie restante des moteurs, quantifier l\'incertitude, expliquer chaque alerte '
    f'et décider quand intervenir.</p>'
    f'<span class="chip">NASA C-MAPSS</span><span class="chip">CRISP-DM</span>'
    f'<span class="chip">{cfg["model"]["name"]}</span><span class="chip">Intervalles 80 %</span>'
    f'<span class="chip">SHAP</span><span class="chip">Aide à la décision</span></div>', unsafe_allow_html=True)

cols = st.columns(5)
cards = [("Moteurs suivis", n, "flotte analysée", "#e2e8f0"),
         ("Indice de santé", f"{health:.0f} %", f"RUL moyenne {fleet['rul'].mean():.0f} cycles", "#38bdf8"),
         ("🔴 Urgents", int(counts.get("Urgent", 0)), f"RUL ≤ {urgent} cycles", COLORS["Urgent"]),
         ("🟠 À planifier", int(counts.get("À planifier", 0)), f"RUL ≤ {plan} cycles", COLORS["À planifier"]),
         ("🟢 Normaux", int(counts.get("Normal", 0)), "surveillance standard", COLORS["Normal"])]
for c, (l, v, s, col) in zip(cols, cards):
    c.markdown(kpi(l, v, s, col), unsafe_allow_html=True)
st.write("")

tabs = st.tabs(["🎛️ Centre de contrôle", "🔍 Moteur", "💰 Décision", "🗓️ Planification",
                "📈 Fiabilité du modèle", "🧭 Méthodologie"])

# ============================================================================ 1. CENTRE DE CONTROLE
with tabs[0]:
    left, right = st.columns([3, 2])
    with left:
        st.markdown("##### Carte de la flotte")
        tiles = "".join(
            f'<div class="tile" style="background:{COLORS[r.statut]}22;border:1px solid {COLORS[r.statut]}" '
            f'title="Moteur {r.unit} · RUL {r.rul:.0f}"><b>{r.unit}</b><span>{r.rul:.0f}</span></div>'
            for r in fleet.sort_values("unit").itertuples())
        st.markdown(f'<div class="grid">{tiles}</div>', unsafe_allow_html=True)
        st.caption("Chaque tuile = un moteur (numéro, RUL estimée). Rouge : urgent · Orange : à planifier · Vert : normal.")
    with right:
        fig = px.histogram(fleet, x="rul", nbins=24, color="statut", color_discrete_map=COLORS,
                           labels={"rul": "RUL estimée (cycles)"})
        for v, c in ((urgent, COLORS["Urgent"]), (plan, COLORS["À planifier"])):
            fig.add_vline(x=v, line_dash="dash", line_color=c)
        fig.update_layout(showlegend=False, bargap=0.05)
        st.plotly_chart(style(fig, 330, "Distribution de la RUL estimée"), width="stretch")

    st.markdown("##### 🚨 File de priorité — les 8 moteurs les plus proches de la panne")
    top = fleet.sort_values("rul").head(8)
    grid_cols = st.columns(4) + st.columns(4)
    for col, r in zip(grid_cols, top.itertuples()):
        color = COLORS[r.statut]
        col.markdown(f'<div class="pq" style="border-left-color:{color}"><div class="t">Moteur {r.unit}</div>'
                     f'<div class="r" style="color:{color}">{r.rul:.0f} <span class="m">cycles</span></div>'
                     f'<div class="m">intervalle {r.low:.0f}–{r.high:.0f}</div>'
                     f'<div style="margin-top:6px">{pill(r.statut, color)}</div></div>', unsafe_allow_html=True)
    st.write("")

    f = fleet.sort_values("rul").assign(moteur=lambda d: d["unit"].astype(str))
    fig = px.bar(f, x="moteur", y="rul", color="statut", color_discrete_map=COLORS,
                 error_y=(f["high"] - f["rul"]).clip(lower=0), error_y_minus=(f["rul"] - f["low"]).clip(lower=0),
                 labels={"rul": "RUL estimée (cycles)", "moteur": "Moteur"})
    fig.update_xaxes(type="category", categoryorder="array", categoryarray=f["moteur"].tolist(), showticklabels=False)
    fig.update_layout(legend=dict(orientation="h", y=1.1, x=0))
    st.plotly_chart(style(fig, 360, "RUL estimée par moteur — barres d'erreur = intervalle à 80 %"), width="stretch")

    sel = st.multiselect("Filtrer par statut", list(COLORS), default=list(COLORS))
    view = fleet[fleet["statut"].isin(sel)].sort_values("rul")[["unit", "statut", "rul", "low", "high", "action"]]
    st.dataframe(view, width="stretch", hide_index=True, column_config={
        "unit": st.column_config.NumberColumn("Moteur"), "statut": "Statut",
        "rul": st.column_config.ProgressColumn("RUL estimée", min_value=0, max_value=CAP + 5, format="%d"),
        "low": st.column_config.NumberColumn("Borne basse", format="%d"),
        "high": st.column_config.NumberColumn("Borne haute", format="%d"), "action": "Action recommandée"})
    st.download_button("⬇️ Exporter la liste (CSV)", view.to_csv(index=False).encode("utf-8"),
                       "flotte_turbosentinel.csv", "text/csv")

# ============================================================================ 2. MOTEUR
with tabs[1]:
    order = fleet.sort_values("rul")
    unit = st.selectbox("Moteur à analyser (triés du plus critique au moins critique)", order["unit"].tolist(),
                        format_func=lambda u: f"Moteur {u} — RUL {fleet.loc[fleet.unit == u, 'rul'].iloc[0]:.0f}")
    r = fleet[fleet["unit"] == unit].iloc[0]
    color = COLORS[r["statut"]]
    rank = int((fleet["rul"] < r["rul"]).sum()) + 1

    c1, c2 = st.columns([2, 3])
    with c1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=float(r["rul"]), number={"suffix": " cycles", "font": {"size": 34}},
            gauge={"axis": {"range": [0, CAP + 5]}, "bar": {"color": "#38bdf8", "thickness": .28},
                   "steps": [{"range": [0, urgent], "color": "#7f1d1d"}, {"range": [urgent, plan], "color": "#78350f"},
                             {"range": [plan, CAP + 5], "color": "#14532d"}]}))
        st.plotly_chart(style(gauge, 270), width="stretch")
        st.markdown(f'<div class="card"><h4>{pill(r["statut"], color)} &nbsp; Moteur {int(unit)}</h4>'
                    f'<p><b>Action :</b> {r["action"]}<br><b>Rang de criticité :</b> {rank}/{n}<br>'
                    f'<b>Valeur réelle (jeu de test NASA) :</b> {r["rul_reelle"]:.0f} cycles</p></div>',
                    unsafe_allow_html=True)
        chips = "".join(f'<span class="chipx">{c.strip()}</span>' for c in str(r["explication"]).split(";"))
        st.markdown(f'<div class="card"><h4>🧠 Pourquoi cette prédiction ? (SHAP)</h4>{chips}</div>',
                    unsafe_allow_html=True)
    with c2:
        zone = go.Figure()
        for x0, x1, col, name in ((0, urgent, "#7f1d1d", "Urgent"), (urgent, plan, "#78350f", "À planifier"),
                                  (plan, CAP + 5, "#14532d", "Normal")):
            zone.add_vrect(x0=x0, x1=x1, fillcolor=col, opacity=.55, line_width=0, annotation_text=name,
                           annotation_position="top left")
        zone.add_trace(go.Scatter(x=[r["low"], r["high"]], y=[0, 0], mode="lines",
                                  line=dict(color="#e2e8f0", width=10), name="Intervalle 80 %"))
        zone.add_trace(go.Scatter(x=[r["rul"]], y=[0], mode="markers", name="RUL estimée",
                                  marker=dict(size=20, color="#38bdf8", line=dict(color="white", width=2))))
        zone.add_trace(go.Scatter(x=[r["rul_cap"]], y=[0], mode="markers", name="RUL réelle",
                                  marker=dict(size=16, symbol="diamond", color="#f59e0b")))
        zone.update_yaxes(visible=False, range=[-1, 1]); zone.update_xaxes(range=[0, CAP + 5], title="cycles restants")
        zone.update_layout(legend=dict(orientation="h", y=-0.35))
        st.plotly_chart(style(zone, 230, "Position de la RUL dans les zones d'alerte"), width="stretch")

        options = [c for c in sens.columns if c not in ("unit", "cycle")]
        pick = st.multiselect("Capteurs (6 max)", options, default=options[:6], max_selections=6)
        d = sens[sens["unit"] == unit].sort_values("cycle")
        if pick:
            rows_n = int(np.ceil(len(pick) / 3))
            sub = make_subplots(rows=rows_n, cols=3, subplot_titles=pick, vertical_spacing=.18)
            for i, s in enumerate(pick):
                rr, cc = i // 3 + 1, i % 3 + 1
                sub.add_trace(go.Scatter(x=d["cycle"], y=d[s], mode="lines", line=dict(width=1, color="#475569"),
                                         showlegend=False), rr, cc)
                sub.add_trace(go.Scatter(x=d["cycle"], y=d[s].rolling(10, min_periods=1).mean(), mode="lines",
                                         line=dict(width=2.5, color="#38bdf8"), showlegend=False), rr, cc)
            st.plotly_chart(style(sub, 200 * rows_n + 60, "Signaux capteurs : brut (gris) et tendance 10 cycles (bleu)"),
                            width="stretch")

# ============================================================================ 3. DECISION
with tabs[2]:
    st.markdown("#### À partir de quelle RUL prédite faut-il déclencher la maintenance ?")
    st.caption("Simulation sur le jeu de test. Modifiez les coûts : le seuil optimal et l'économie sont recalculés en direct.")
    a, b, c, d = st.columns(4)
    c_fail = a.number_input("Coût d'une panne imprévue", 1.0, 5000.0, float(biz["c_fail"]), 10.0)
    c_maint = b.number_input("Coût d'une maintenance", 1.0, 1000.0, float(biz["c_maint"]), 1.0)
    waste = c.number_input("Coût / cycle de vie gaspillé", 0.0, 10.0, float(biz["waste_per_cycle"]), 0.05)
    horizon = d.number_input("Horizon avant inspection (cycles)", 5, 100, int(biz["horizon"]), 5)

    p, y_raw = fleet["rul"].to_numpy(), fleet["rul_reelle"].to_numpy()
    taus = np.arange(0, CAP + 6, 5)
    costs = np.array([total_cost(t, p, y_raw, horizon, c_fail, c_maint, waste) for t in taus])
    tau_opt, cost_opt = int(taus[costs.argmin()]), float(costs.min())
    never = total_cost(-1, p, y_raw, horizon, c_fail, c_maint, waste)
    always = total_cost(10 ** 9, p, y_raw, horizon, c_fail, c_maint, waste)
    oracle = min(total_cost(t, y_raw, y_raw, horizon, c_fail, c_maint, waste) for t in taus)
    naive = min(never, always)
    saving = (naive - cost_opt) / naive * 100 if naive > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Seuil optimal", f"{tau_opt}", "cycles de RUL prédite", "#22c55e"), unsafe_allow_html=True)
    k2.markdown(kpi("Coût avec TurboSentinel", f"{cost_opt:,.0f}", f"vs {naive:,.0f} (meilleure stratégie simple)", "#38bdf8"),
                unsafe_allow_html=True)
    k3.markdown(kpi("Économie estimée", f"{saving:.0f} %", "par rapport à la meilleure stratégie simple", "#22c55e"),
                unsafe_allow_html=True)
    k4.markdown(kpi("Moteurs à traiter", int((p <= tau_opt).sum()), f"avec RUL ≤ {tau_opt}", "#f59e0b"),
                unsafe_allow_html=True)
    st.write("")

    g1, g2 = st.columns(2)
    fig = go.Figure(go.Scatter(x=taus, y=costs, mode="lines", line=dict(color="#818cf8", width=3), fill="tozeroy",
                               fillcolor="rgba(129,140,248,.12)", name="Coût total"))
    fig.add_trace(go.Scatter(x=[tau_opt], y=[cost_opt], mode="markers", name="Optimum",
                             marker=dict(size=16, color="#22c55e", line=dict(color="white", width=2))))
    fig.update_layout(xaxis_title="Seuil de RUL prédite (cycles)", yaxis_title="Coût total", legend=dict(orientation="h", y=1.1))
    g1.plotly_chart(style(fig, 360, "Coût total selon le seuil de déclenchement"), width="stretch")
    strat = pd.DataFrame({"Stratégie": ["Jamais maintenir", "Toujours maintenir", "TurboSentinel", "Idéal (oracle)"],
                          "Coût": [never, always, cost_opt, oracle]})
    fig2 = px.bar(strat, x="Stratégie", y="Coût", color="Stratégie", text_auto=".0f",
                  color_discrete_sequence=["#64748b", "#94a3b8", "#38bdf8", "#22c55e"])
    fig2.update_layout(showlegend=False)
    g2.plotly_chart(style(fig2, 360, "Comparaison des stratégies"), width="stretch")

    grid_f, grid_w = [50, 100, 200, 400], [0.1, 0.2, 0.5]
    heat = np.array([[taus[int(np.argmin([total_cost(t, p, y_raw, horizon, cf, c_maint, w) for t in taus]))]
                      for w in grid_w] for cf in grid_f])
    hm = px.imshow(heat, x=[str(w) for w in grid_w], y=[str(cf) for cf in grid_f], text_auto=True,
                   color_continuous_scale="Viridis", aspect="auto",
                   labels=dict(x="Coût par cycle gaspillé", y="Coût d'une panne", color="Seuil"))
    hm.update_coloraxes(showscale=False)
    s1, s2 = st.columns([2, 3])
    s1.plotly_chart(style(hm, 300, "Sensibilité : seuil optimal selon les coûts"), width="stretch")
    with s2:
        st.success(f"**Décision recommandée :** déclencher la maintenance dès que la RUL prédite est ≤ **{tau_opt} cycles**.")
        st.markdown("La heatmap montre si cette décision reste stable quand les hypothèses de coût changent : "
                    "plus la panne est coûteuse, plus le seuil optimal est élevé (on intervient plus tôt).")
        st.caption("Les coûts sont des hypothèses illustratives à valider avec les équipes de maintenance.")

# ============================================================================ 4. PLANIFICATION
with tabs[3]:
    st.markdown("#### Planifier les interventions sous contrainte de capacité")
    st.caption("Les moteurs « Urgent » et « À planifier » sont classés par échéance ; chaque période traite un nombre limité de moteurs.")
    p1, p2, p3 = st.columns(3)
    slots = p1.slider("Moteurs traitables par période", 1, 20, 5)
    period = p2.slider("Durée d'une période (cycles)", 5, 40, 10)
    basis = p3.radio("Échéance basée sur", ["RUL estimée", "Borne basse (prudent)"], horizontal=True)
    todo = fleet[fleet["statut"] != "Normal"].copy()
    todo["échéance"] = todo["rul"] if basis == "RUL estimée" else todo["low"]
    todo = todo.sort_values("échéance").reset_index(drop=True)
    if todo.empty:
        st.success("Aucun moteur à planifier avec les seuils actuels.")
    else:
        todo["période"] = todo.index // slots + 1
        todo["début_cycles"] = (todo["période"] - 1) * period
        todo["en_retard"] = todo["début_cycles"] >= todo["échéance"]
        late = int(todo["en_retard"].sum())
        m1, m2, m3 = st.columns(3)
        m1.markdown(kpi("Moteurs à traiter", len(todo), "Urgent + À planifier", "#f59e0b"), unsafe_allow_html=True)
        m2.markdown(kpi("Périodes nécessaires", int(todo["période"].max()), f"{period} cycles chacune", "#38bdf8"),
                    unsafe_allow_html=True)
        m3.markdown(kpi("Moteurs à risque", late, "intervention prévue après l'échéance",
                        COLORS["Urgent"] if late else COLORS["Normal"]), unsafe_allow_html=True)
        st.write("")
        todo["label"] = "Moteur " + todo["unit"].astype(str)
        fig = go.Figure()
        fig.add_trace(go.Bar(y=todo["label"], x=todo["échéance"], orientation="h", name="Vie restante (échéance)",
                             marker_color=["#ef4444" if x else "#334155" for x in todo["en_retard"]]))
        fig.add_trace(go.Scatter(y=todo["label"], x=todo["début_cycles"], mode="markers", name="Intervention planifiée",
                                 marker=dict(size=11, color="#38bdf8", symbol="diamond", line=dict(color="white", width=1))))
        fig.update_yaxes(autorange="reversed", showticklabels=len(todo) <= 40)
        fig.update_layout(xaxis_title="cycles", legend=dict(orientation="h", y=1.08), barmode="overlay")
        st.plotly_chart(style(fig, min(900, 120 + 18 * len(todo)),
                              "Planning : échéance (barre) et date d'intervention (losange) — rouge = intervention trop tardive"),
                        width="stretch")
        st.dataframe(todo[["unit", "statut", "rul", "low", "échéance", "période", "début_cycles", "en_retard"]],
                     width="stretch", hide_index=True)
        if late:
            st.warning(f"{late} moteur(s) seraient traités après leur échéance : augmentez la capacité, "
                       "raccourcissez la période ou utilisez la borne basse.")

# ============================================================================ 5. FIABILITE
with tabs[4]:
    name = cfg["model"]["name"]
    row = results[results["modèle"] == name]
    row = row.iloc[0] if len(row) else results.sort_values("rmse_test").iloc[0]
    inside = float(((fleet["rul_cap"] >= fleet["low"]) & (fleet["rul_cap"] <= fleet["high"])).mean())
    err = fleet["rul"] - fleet["rul_cap"]
    q1, q2, q3, q4 = st.columns(4)
    q1.markdown(kpi("RMSE test", f"{row['rmse_test']:.1f}", "cycles", "#38bdf8"), unsafe_allow_html=True)
    q2.markdown(kpi("MAE test", f"{row['mae_test']:.1f}", "cycles", "#818cf8"), unsafe_allow_html=True)
    q3.markdown(kpi("Score NASA", f"{row['score_nasa']:.0f}", "plus bas = mieux", "#a78bfa"), unsafe_allow_html=True)
    q4.markdown(kpi("Couverture de l'intervalle", f"{inside:.0%}", "cible nominale 80 %",
                    COLORS["Normal"] if 0.65 <= inside <= 0.95 else COLORS["À planifier"]), unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns(2)
    d_ = fleet.sort_values("rul_cap")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d_["rul_cap"], y=d_["rul"], mode="markers", name="Moteurs",
                             error_y=dict(type="data", symmetric=False, array=(d_["high"] - d_["rul"]).clip(lower=0),
                                          arrayminus=(d_["rul"] - d_["low"]).clip(lower=0), color="rgba(148,163,184,.45)"),
                             marker=dict(size=7, color=np.where(d_["rul"] > d_["rul_cap"], "#ef4444", "#22c55e"))))
    fig.add_shape(type="line", x0=0, y0=0, x1=CAP, y1=CAP, line=dict(color="#e2e8f0", dash="dash"))
    fig.update_layout(xaxis_title="RUL réelle", yaxis_title="RUL prédite", showlegend=False)
    c1.plotly_chart(style(fig, 380, "Prédit vs réel (rouge = trop optimiste)"), width="stretch")
    fig = px.histogram(err, nbins=22, color_discrete_sequence=["#818cf8"], labels={"value": "Erreur (prédit − réel)"})
    fig.add_vline(x=0, line_dash="dash", line_color="#e2e8f0"); fig.update_layout(showlegend=False)
    c2.plotly_chart(style(fig, 380, f"Distribution des erreurs — {(err > 0).sum()}/{n} moteurs sur-estimés"), width="stretch")

    c3, c4 = st.columns(2)
    fig = px.bar(imp.sort_values("importance"), x="importance", y="variable", orientation="h",
                 color="importance", color_continuous_scale="Blues")
    fig.update_coloraxes(showscale=False)
    c3.plotly_chart(style(fig, 420, "Variables les plus influentes (|SHAP| moyen)"), width="stretch")
    fig = px.bar(bench, x="sous_ensemble", y="rmse", text="rmse", color="conditions_de_vol",
                 color_continuous_scale="Purples", labels={"conditions_de_vol": "Conditions de vol"})
    fig.update_traces(texttemplate="%{text:.1f}")
    c4.plotly_chart(style(fig, 420, "Généralisation : RMSE sur FD001 → FD004"), width="stretch")
    st.markdown("##### Comparaison de tous les modèles")
    st.dataframe(results, width="stretch", hide_index=True)

# ============================================================================ 6. METHODOLOGIE
with tabs[5]:
    phases = [("1 · Business Understanding", "Objectifs métier, hypothèses de coûts, critères de succès mesurables, plan de projet."),
              ("2 · Data Understanding", "Collecte NASA C-MAPSS, dictionnaire des variables, contrôle qualité, exploration."),
              ("3 · Data Preparation", "Cible RUL plafonnée, normalisation par condition de vol, moyennes et écarts-types glissants."),
              ("4 · Modeling", "Validation par moteur (GroupKFold), 5 modèles + CNN-LSTM, réglage des hyperparamètres."),
              ("5 · Evaluation", "Métriques, analyse d'erreurs, intervalles, SHAP, simulation de coûts, revue du processus."),
              ("6 · Deployment", "Modèle sauvegardé, surveillance de la dérive, tableau de bord, plan de maintenance du modèle.")]
    cols = st.columns(3)
    for i, (t, txt) in enumerate(phases):
        cols[i % 3].markdown(f'<div class="card"><h4>{t}</h4><p>{txt}</p></div>', unsafe_allow_html=True)
    st.markdown("##### Limites à garder en tête")
    st.markdown("- Données **simulées** (NASA C-MAPSS) : le comportement réel peut différer.\n"
                "- Les **coûts** de la simulation sont des hypothèses illustratives.\n"
                "- La RUL est **plafonnée** à " + str(CAP) + " cycles pour l'apprentissage.")
    st.markdown("**Source des données :** " + cfg["dataset"]["citation"])