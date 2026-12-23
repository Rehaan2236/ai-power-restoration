"""Design tokens, global CSS and the Plotly chart template."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# --------------------------------------------------------------------------- palette
BG = "#0A1120"
SURFACE = "#0F1A2C"
SURFACE_2 = "#15233A"
BORDER = "#1F2F4A"
GRID = "#1A2740"
TEXT = "#E4EBF5"
MUTED = "#8C9DB8"
FAINT = "#5A6C88"

TEAL = "#2CC4AE"     # supplied / healthy
CYAN = "#3AB8E8"     # primary action / information
RED = "#F05252"      # fault / critical alarm
AMBER = "#F2A93B"    # restoration recommended / pending / constraint
GREY = "#55657D"     # healthy but de-energised / unavailable

# Ordinal ramp for the four load categories (brightest = highest priority).
CAT_COLOR = {"Hospital": "#9FE7F5", "Emergency services": "#4FC3DC",
             "Industrial": "#2B8BA6", "Residential": "#2F5F78"}
CAT_SHORT = {"Hospital": "HOSP", "Emergency services": "EMRG", "Industrial": "IND", "Residential": "RES"}

STRATEGY_COLOR = {"full": TEAL, "optimizer_no_replan": AMBER, "static": "#8C9DB8"}
STRATEGY_LABEL = {"full": "Optimizer + re-planning", "optimizer_no_replan": "Optimizer, no re-planning",
                  "static": "Static rule-based baseline"}
STRATEGY_SHORT = {"full": "Opt. + re-plan", "optimizer_no_replan": "Opt., no re-plan", "static": "Static baseline"}

SANS = '"Segoe UI", Inter, system-ui, -apple-system, Roboto, "Helvetica Neue", Arial, sans-serif'
MONO = '"JetBrains Mono", "Cascadia Mono", Consolas, "SF Mono", Menlo, monospace'


# --------------------------------------------------------------------------- plotly template
def _register_template() -> None:
    axis = dict(automargin=True, gridcolor=GRID, zerolinecolor=GRID, linecolor=BORDER, tickcolor=BORDER,
                tickfont=dict(color=MUTED, size=11), title=dict(font=dict(color=MUTED, size=12)))
    pio.templates["gridops"] = go.layout.Template(layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=SANS, color=TEXT, size=12),
        title=dict(font=dict(size=13, color=TEXT), x=0, xanchor="left", y=0.98, yanchor="top"),
        xaxis=axis, yaxis=axis,
        legend=dict(font=dict(color=MUTED, size=11), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=SURFACE_2, bordercolor=BORDER, font=dict(family=SANS, color=TEXT, size=12)),
        colorway=[CYAN, TEAL, AMBER, "#A78BFA", "#8C9DB8", RED],
        margin=dict(l=10, r=10, t=36, b=10),
    ))
    pio.templates.default = "gridops"


_register_template()


# --------------------------------------------------------------------------- global CSS
CSS = f"""
<style>
:root {{
  --bg:{BG}; --surface:{SURFACE}; --surface-2:{SURFACE_2}; --border:{BORDER};
  --text:{TEXT}; --muted:{MUTED}; --faint:{FAINT};
  --teal:{TEAL}; --cyan:{CYAN}; --red:{RED}; --amber:{AMBER}; --grey:{GREY};
  --mono:{MONO}; --sans:{SANS};
}}
html, body, [data-testid="stAppViewContainer"] {{ background: var(--bg); font-family: var(--sans); }}
[data-testid="stHeader"] {{ background: transparent; height: 2.4rem; }}
#MainMenu, footer {{ visibility: hidden; }}
[data-testid="stHeaderActionElements"] {{ display: none; }}
[data-testid="stMainBlockContainer"], .block-container {{ padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1760px; }}
h1, h2, h3, h4 {{ letter-spacing: -0.01em; }}
code {{ font-family: var(--mono); }}

/* sidebar */
[data-testid="stSidebar"] {{ background: #0C1526; border-right: 1px solid var(--border); }}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{ padding-top: 0.6rem; }}
[data-testid="stSidebar"] label p {{ font-size: 12.5px; color: var(--muted); }}
[data-testid="stSidebar"] [data-testid="stExpander"] details {{ background: transparent; }}
.gr-brand {{ display:flex; align-items:center; gap:10px; margin: 0 0 12px 0; }}
.gr-brand .name {{ font-family: var(--mono); font-weight: 700; font-size: 15px; letter-spacing: 0.08em; color: var(--text); }}
.gr-brand .tag {{ font-size: 11.5px; color: var(--muted); margin-top: 1px; }}
.gr-side-h {{ font-size: 10.5px; font-weight: 700; letter-spacing: 0.12em; color: var(--faint);
  text-transform: uppercase; margin: 16px 0 6px 0; padding-top: 10px; border-top: 1px solid var(--border); }}
.gr-res-h {{ font-family: var(--mono); font-size: 12px; color: var(--text); margin: 10px 0 2px 0; }}
.gr-res-h span {{ color: var(--muted); font-family: var(--sans); }}
.gr-disclaimer {{ margin-top: 18px; padding: 8px 10px; border: 1px solid var(--border); border-radius: 6px;
  font-family: var(--mono); font-size: 10.5px; letter-spacing: 0.06em; color: var(--amber); text-align: center; }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 2px; border-bottom: 1px solid var(--border); }}
.stTabs [data-baseweb="tab"] {{ height: 40px; padding: 0 14px; background: transparent; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 13px; font-weight: 600; color: var(--muted); }}
.stTabs [aria-selected="true"] p {{ color: var(--text); }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: var(--cyan); }}
.stTabs [data-baseweb="tab-border"] {{ display: none; }}
.stTabs [data-baseweb="tab-panel"] {{ padding-top: 14px; }}

/* native widgets */
.stButton button, .stDownloadButton button {{ border-radius: 6px; font-weight: 600; }}
[data-testid="stExpander"] details {{ border: 1px solid var(--border); border-radius: 8px; background: var(--surface); }}
[data-testid="stExpander"] summary p {{ font-size: 13px; font-weight: 600; }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--border); border-radius: 8px; }}
[data-testid="stAlert"] {{ border-radius: 8px; }}
[data-testid="stPlotlyChart"] {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 6px 6px 2px 6px; }}

/* header */
.gr-header {{ display:flex; justify-content:space-between; align-items:flex-end; gap: 16px; flex-wrap: wrap;
  padding: 0 0 14px 0; margin-bottom: 14px; border-bottom: 1px solid var(--border); }}
.gr-eyebrow {{ font-family: var(--mono); font-size: 11px; letter-spacing: 0.14em; color: var(--faint); }}
.gr-header h1 {{ font-size: 24px; font-weight: 700; margin: 2px 0 0 0; padding: 0; color: var(--text); }}
.gr-h-right {{ display:flex; gap: 18px; align-items:flex-end; flex-wrap: wrap; }}
.gr-meta {{ display:flex; flex-direction:column; gap: 3px; }}
.gr-meta .lbl {{ font-size: 10px; letter-spacing: 0.12em; color: var(--faint); font-weight: 700; }}
.gr-meta .v {{ font-family: var(--mono); font-size: 13px; color: var(--text); }}
.gr-meta .v small {{ color: var(--muted); font-size: 11px; }}
.gr-status {{ display:inline-flex; align-items:center; gap: 8px; padding: 6px 12px; border-radius: 6px;
  font-family: var(--mono); font-size: 12.5px; font-weight: 700; letter-spacing: 0.08em; border: 1px solid; }}
.gr-status .dot {{ width: 8px; height: 8px; border-radius: 50%; background: currentColor; }}
.gr-status.normal {{ color: var(--teal); border-color: rgba(44,196,174,.45); background: rgba(44,196,174,.08); }}
.gr-status.fault {{ color: var(--red); border-color: rgba(240,82,82,.5); background: rgba(240,82,82,.08); }}
.gr-status.progress {{ color: var(--cyan); border-color: rgba(58,184,232,.45); background: rgba(58,184,232,.08); }}
.gr-status.partial {{ color: var(--amber); border-color: rgba(242,169,59,.5); background: rgba(242,169,59,.08); }}
.gr-chip {{ display:inline-block; padding: 2px 8px; border-radius: 4px; font-family: var(--mono); font-size: 11px;
  font-weight: 600; letter-spacing: .05em; border: 1px solid var(--border); color: var(--muted); background: var(--surface-2); }}
.gr-chip.sim {{ color: var(--amber); border-color: rgba(242,169,59,.45); }}

/* KPI cards */
.gr-kpis {{ display:grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; margin: 0 0 16px 0; }}
@media (max-width: 1500px) {{ .gr-kpis {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
@media (max-width: 760px) {{ .gr-kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.gr-kpi {{ background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--grey);
  border-radius: 8px; padding: 10px 12px 10px 12px; min-width: 0; }}
.gr-kpi .lbl {{ font-size: 10.5px; letter-spacing: .1em; font-weight: 700; color: var(--muted); text-transform: uppercase;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.gr-kpi .val {{ font-family: var(--mono); font-size: 24px; font-weight: 600; color: var(--text); margin-top: 4px; line-height: 1.15; }}
.gr-kpi .val .unit {{ font-size: 13px; color: var(--muted); margin-left: 4px; font-weight: 500; }}
.gr-kpi .sub {{ font-size: 11.5px; color: var(--muted); margin-top: 3px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.gr-kpi.teal {{ border-left-color: var(--teal); }} .gr-kpi.red {{ border-left-color: var(--red); }}
.gr-kpi.amber {{ border-left-color: var(--amber); }} .gr-kpi.cyan {{ border-left-color: var(--cyan); }}
.gr-kpi.red .val {{ color: #FF8A80; }}

/* section title & cards */
.gr-sec {{ display:flex; align-items:baseline; gap: 10px; margin: 2px 0 10px 0; }}
.gr-sec .n {{ font-family: var(--mono); font-size: 11px; color: var(--cyan); letter-spacing: .1em; font-weight: 700; }}
.gr-sec .t {{ font-size: 16px; font-weight: 700; color: var(--text); }}
.gr-sec .d {{ font-size: 12.5px; color: var(--muted); }}
.gr-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; margin-bottom: 10px; }}
.gr-card .h {{ font-size: 11px; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin: 0 0 8px 0; padding: 0; font-weight: 700; }}
.gr-card p, .gr-card li {{ font-size: 13px; color: var(--text); line-height: 1.5; }}
.gr-card ul {{ margin: 0; padding-left: 18px; }}
.gr-card .muted {{ color: var(--muted); }}
.gr-info {{ background: rgba(58,184,232,.06); border: 1px solid rgba(58,184,232,.25); border-radius: 8px;
  padding: 10px 12px; font-size: 12.5px; color: var(--muted); line-height: 1.55; margin-bottom: 10px; }}
.gr-info b {{ color: var(--text); }}
.gr-kv {{ display:grid; grid-template-columns: auto 1fr; gap: 5px 12px; font-size: 12.5px; }}
.gr-kv .k {{ color: var(--muted); white-space: nowrap; }}
.gr-kv .v {{ color: var(--text); font-family: var(--mono); font-size: 12px; }}
.gr-kv.prose .v {{ font-family: var(--sans); font-size: 12.5px; color: var(--muted); }}
.mono {{ font-family: var(--mono); }}
.c-teal {{ color: var(--teal); }} .c-red {{ color: var(--red); }} .c-amber {{ color: var(--amber); }}
.c-grey {{ color: var(--muted); }} .c-cyan {{ color: var(--cyan); }}
.gr-pill {{ display:inline-block; padding: 1px 7px; border-radius: 10px; font-size: 11px; font-weight: 600; border: 1px solid; white-space: nowrap; }}
.gr-pill.teal {{ color: var(--teal); border-color: rgba(44,196,174,.45); }}
.gr-pill.red {{ color: var(--red); border-color: rgba(240,82,82,.5); }}
.gr-pill.amber {{ color: var(--amber); border-color: rgba(242,169,59,.5); }}
.gr-pill.grey {{ color: var(--muted); border-color: var(--border); }}
.gr-pill.cyan {{ color: var(--cyan); border-color: rgba(58,184,232,.45); }}

/* restoration steps */
.gr-steps {{ display:flex; flex-direction:column; gap: 6px; }}
.gr-step {{ display:grid; grid-template-columns: 34px 1fr auto; gap: 10px; align-items:center;
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }}
.gr-step .no {{ width: 28px; height: 28px; border-radius: 50%; border: 1px solid var(--amber); color: var(--amber);
  display:flex; align-items:center; justify-content:center; font-family: var(--mono); font-size: 12px; font-weight: 700; }}
.gr-step.approved .no {{ border-color: var(--cyan); color: var(--cyan); }}
.gr-step .a {{ font-size: 13px; color: var(--text); }}
.gr-step .m {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
.gr-step .m .mono {{ color: var(--text); }}
.gr-step .r {{ text-align:right; font-family: var(--mono); font-size: 12px; color: var(--text); white-space: nowrap; }}
.gr-step .r small {{ display:block; color: var(--muted); font-size: 10.5px; }}
.gr-step.end {{ border-style: dashed; }}
.gr-step.end .no {{ border-color: var(--grey); color: var(--muted); }}

/* event log */
.gr-log {{ background: #08101D; border: 1px solid var(--border); border-radius: 8px; padding: 6px 0; max-height: 420px; overflow-y: auto; }}
.gr-log .e {{ display:grid; grid-template-columns: 62px 92px 1fr; gap: 10px; padding: 4px 12px; font-size: 12px; border-bottom: 1px solid rgba(31,47,74,.5); }}
.gr-log .e:last-child {{ border-bottom: none; }}
.gr-log .t {{ font-family: var(--mono); color: var(--muted); }}
.gr-log .k {{ font-family: var(--mono); font-size: 10.5px; font-weight: 700; letter-spacing: .06em; padding-top: 1px; }}
.gr-log .x {{ color: var(--text); }}

/* footer */
.gr-footer {{ margin-top: 26px; padding-top: 12px; border-top: 1px solid var(--border); font-size: 11.5px; color: var(--faint);
  display:flex; justify-content:space-between; flex-wrap: wrap; gap: 8px; }}
.gr-footer b {{ color: var(--muted); font-weight: 600; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
