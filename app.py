import os
import re
import time
from pathlib import Path
import duckdb
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError

st.set_page_config(
    page_title="VaultLens · Source-Independent Sales GenBI",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 0. VaultLens Studio Theme & Custom CSS (matches docs/index.html aesthetic)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .stApp {
        background-color: #070b14;
        background-image:
          radial-gradient(ellipse 75% 45% at 12% -5%, rgba(56, 189, 248, 0.14), transparent),
          radial-gradient(ellipse 65% 40% at 88% 0%, rgba(139, 92, 246, 0.14), transparent);
        color: #f8fafc;
      }
      section[data-testid="stSidebar"] {
        background-color: #0b1120;
        border-right: 1px solid rgba(148, 163, 184, 0.16);
      }
      .vl-topbar {
        display: flex; align-items: center; justify-content: space-between;
        padding: 12px 18px; border-radius: 14px;
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.18);
        margin-bottom: 18px;
      }
      .vl-brand { display: flex; align-items: center; gap: 12px; }
      .vl-logo {
        width: 36px; height: 36px; border-radius: 10px;
        background: linear-gradient(135deg, #38bdf8, #818cf8);
        color: #090e1a; font-weight: 900; font-size: 1rem;
        display: flex; align-items: center; justify-content: center;
        box-shadow: 0 4px 14px rgba(56, 189, 248, 0.35);
      }
      .vl-title { font-size: 1.05rem; font-weight: 800; color: #f8fafc; line-height: 1.1; }
      .vl-title span {
        background: linear-gradient(90deg, #38bdf8, #a78bfa);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      }
      .vl-sub { font-size: 0.66rem; font-weight: 700; letter-spacing: 0.9px; color: #94a3b8; text-transform: uppercase; }
      .vl-badges { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
      .vl-live {
        font-size: 0.72rem; font-weight: 700; color: #34d399;
        background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(52, 211, 153, 0.3);
        padding: 4px 10px; border-radius: 999px;
      }
      .vl-pill {
        font-size: 0.74rem; font-weight: 600; color: #e2e8f0;
        background: #162033; border: 1px solid rgba(148, 163, 184, 0.2);
        padding: 4px 11px; border-radius: 8px; text-decoration: none;
      }
      .vl-pill:hover { border-color: #38bdf8; color: #38bdf8; }
      .vl-hero { margin-bottom: 16px; }
      .vl-eyebrow {
        font-size: 0.7rem; font-weight: 700; letter-spacing: 1px;
        text-transform: uppercase; color: #38bdf8; margin-bottom: 4px;
      }
      .vl-hero h1 {
        font-size: 1.95rem; font-weight: 800; letter-spacing: -0.6px; margin: 0; color: #f8fafc;
      }
      .vl-hero h1 em {
        font-style: normal;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
      }
      .vl-hero p { color: #94a3b8; font-size: 0.9rem; margin-top: 4px; }
      .kpi-grid {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
        gap: 12px; margin-bottom: 18px;
      }
      .kpi-card {
        background: #0f172a; border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 13px; padding: 14px 16px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
      }
      .kpi-lbl { font-size: 0.67rem; font-weight: 700; letter-spacing: 0.7px; color: #94a3b8; text-transform: uppercase; }
      .kpi-val { font-size: 1.25rem; font-weight: 800; color: #f8fafc; margin-top: 4px; }
      .kpi-sub { font-size: 0.72rem; color: #38bdf8; margin-top: 2px; }
      .schema-card {
        background: #0f172a; border: 1px solid rgba(148, 163, 184, 0.24);
        border-radius: 12px; padding: 14px 16px; margin-bottom: 12px;
      }
      .schema-head {
        display: flex; align-items: center; justify-content: space-between;
        border-bottom: 1px solid rgba(148, 163, 184, 0.15);
        padding-bottom: 8px; margin-bottom: 8px;
      }
      .tag-fact {
        font-size: 0.66rem; font-weight: 800; padding: 2px 7px; border-radius: 5px;
        background: rgba(56, 189, 248, 0.16); color: #38bdf8;
      }
      .tag-dim {
        font-size: 0.66rem; font-weight: 800; padding: 2px 7px; border-radius: 5px;
        background: rgba(16, 185, 129, 0.16); color: #34d399;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 1. Load exported Mart CSVs into an in-memory DuckDB database (`mart` schema)
# ---------------------------------------------------------------------------
MART_DIR = Path(__file__).parent / "data" / "mart"
MART_TABLES = [
    "dim_customer", "dim_product", "dim_salesperson",
    "dim_date", "fact_sales_event", "fact_sales_line"
]

TABLE_META = {
    "dim_customer": ("Dimension", "Conformed customer master uniting Salesforce Accounts and Odoo Partners via canonical SHA-256 hash keys."),
    "dim_product": ("Dimension", "Conformed product catalogue harmonising Salesforce product families and Odoo hierarchical categories."),
    "dim_salesperson": ("Dimension", "Conformed sales representative dimension combining Salesforce regions and Odoo sales teams."),
    "dim_date": ("Dimension", "Calendar date dimension covering 2025-01-01 to 2026-12-31 for trend and period reporting."),
    "fact_sales_event": ("Fact", "Event-grain sales fact table holding unified lifecycle statuses, governed MYR measures, and mismatch audit flags."),
    "fact_sales_line": ("Fact", "Line-item grain fact table supporting product breakdowns and tax-stripped net unit pricing."),
}

@st.cache_resource
def init_duckdb():
    con = duckdb.connect(database=":memory:")
    con.execute("CREATE SCHEMA IF NOT EXISTS mart;")
    for tbl in MART_TABLES:
        csv_path = MART_DIR / f"{tbl}.csv"
        con.execute(f"""
            CREATE OR REPLACE TABLE mart.{tbl} AS
            SELECT * FROM read_csv_auto('{csv_path.as_posix()}', header=True);
        """)
    # Block external file/network reads after loading local CSVs
    con.execute("SET enable_external_access=false;")
    return con

con = init_duckdb()

@st.cache_data
def get_schema_context():
    lines = []
    for tbl in MART_TABLES:
        cols = con.cursor().execute(f"DESCRIBE mart.{tbl}").fetchall()
        col_str = ", ".join([f"{row[0]} ({row[1]})" for row in cols])
        lines.append(f"Table mart.{tbl}: {col_str}")
    return "\n".join(lines)

@st.cache_data
def get_live_kpis():
    cur = con.cursor()
    ev = cur.execute("""
        SELECT
            COUNT(*) AS total_events,
            ROUND(COALESCE(SUM(CASE WHEN unified_status = 'Confirmed' THEN clean_net_amount END), 0), 2) AS confirmed_net,
            ROUND(COALESCE(SUM(CASE WHEN unified_status = 'Open Pipeline' THEN clean_net_amount END), 0), 2) AS pipeline_net,
            ROUND(
                100.0 * COUNT(*) FILTER (WHERE unified_status = 'Confirmed')
                / NULLIF(COUNT(*) FILTER (WHERE unified_status IN ('Confirmed', 'Lost/Cancelled')), 0),
                2
            ) AS win_rate_pct,
            MIN(CAST(event_date AS DATE)) AS min_event_date,
            MAX(CAST(event_date AS DATE)) AS max_event_date,
            COUNT(DISTINCT event_year_month) AS active_months
        FROM mart.fact_sales_event
    """).fetchone()
    cust = cur.execute("SELECT COUNT(*) FROM mart.dim_customer").fetchone()[0]
    min_dt = str(ev[4]) if ev[4] else "N/A"
    max_dt = str(ev[5]) if ev[5] else "N/A"
    return {
        "total_events": ev[0],
        "confirmed_net": ev[1],
        "pipeline_net": ev[2],
        "win_rate_pct": ev[3] or 0.0,
        "min_date": min_dt,
        "max_date": max_dt,
        "active_months": ev[6] or 0,
        "total_customers": cust,
    }

MART_SCHEMA_CONTEXT = get_schema_context()
KPIS = get_live_kpis()

# ---------------------------------------------------------------------------
# 2. Top Studio Header & Live Warehouse Telemetry Strip
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="vl-topbar">
      <div class="vl-brand">
        <div class="vl-logo">◈</div>
        <div>
          <div class="vl-title">vault<span>lens</span> · GenBI Studio</div>
          <div class="vl-sub">Source-Independent Sales Analytics</div>
        </div>
      </div>
      <div class="vl-badges">
        <span class="vl-live">● DuckDB Mart Active</span>
        <span class="vl-pill">📅 {KPIS['min_date']} → {KPIS['max_date']}</span>
        <span class="vl-pill">⬡ 23 Vault + Mart Tables</span>
        <a class="vl-pill" href="https://yuyanglau222.github.io/datavault-genbi-sales-analytics/" target="_blank">
          ↗ Full ERD Explorer
        </a>
      </div>
    </div>

    <div class="vl-hero">
      <div class="vl-eyebrow">◆ Conversational Business Intelligence over Data Vault 2.0</div>
      <h1>Ask Salesforce &amp; Odoo <em>as one.</em></h1>
      <p>Query the conformed Dimensional Information Mart in natural language with governed MYR metrics, read-only SQL guardrails, and live schema inspection.</p>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-lbl">Dataset Timeframe</div>
        <div class="kpi-val">{KPIS['min_date']} – {KPIS['max_date']}</div>
        <div class="kpi-sub">Batch 1 + Batch 2 ({KPIS['active_months']} Active Months)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-lbl">Confirmed Net Sales</div>
        <div class="kpi-val">MYR {KPIS['confirmed_net']:,.2f}</div>
        <div class="kpi-sub">Unified Closed-Won &amp; Sale/Done</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-lbl">Open Pipeline Net</div>
        <div class="kpi-val">MYR {KPIS['pipeline_net']:,.2f}</div>
        <div class="kpi-sub">Active Opportunities &amp; Quotations</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-lbl">Overall Win Rate</div>
        <div class="kpi-val">{KPIS['win_rate_pct']:.2f}%</div>
        <div class="kpi-sub">Confirmed / (Confirmed + Lost)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-lbl">Conformed Entities</div>
        <div class="kpi-val">{KPIS['total_events']:,} Events</div>
        <div class="kpi-sub">Across {KPIS['total_customers']:,} Unified Customers</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 3. Gemini Client, System Prompt & Guardrails
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = f"""
You are a senior Business Intelligence SQL generator for an analytical database using DuckDB SQL.
Translate the user's business question into a single valid, read-only SELECT query using ONLY the schema below.

{MART_SCHEMA_CONTEXT}

Domain & Schema Rules:
1. Output ONLY raw executable SQL—no markdown fences (```), no explanations, no comments.
2. Always qualify table names with mart. (e.g., mart.fact_sales_event).
3. Use mart.fact_sales_event for deal/event-level counts and totals (clean_net_amount, clean_tax_amount, clean_gross_amount), and mart.fact_sales_line when breaking down by product (hk_product, line_net_amount, quantity).
4. Valid values for unified_status are 'Confirmed', 'Open Pipeline', and 'Lost/Cancelled'. Use unified_status = 'Confirmed' for closed-won revenue and unified_status = 'Open Pipeline' for active pipeline unless stated otherwise.
5. Valid values for source_presence (in dim_customer and dim_product) are 'Both', 'Salesforce Only', and 'Odoo Only'.
6. Round monetary totals to 2 decimal places using ROUND(..., 2). All monetary amounts are in MYR. Never generate INSERT, UPDATE, DELETE, DROP, or ALTER statements.
"""

CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
]

FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|copy|pragma|install|load)\b",
    re.I,
)

def generate_sql(question: str, api_key: str):
    client = genai.Client(api_key=api_key)
    last_err = None
    for model_id in CANDIDATE_MODELS:
        try:
            cfg = types.GenerateContentConfig(
                temperature=0.0,
                system_instruction=SYSTEM_PROMPT,
            )
            resp = client.models.generate_content(
                model=model_id,
                contents=question,
                config=cfg,
            )
            return resp.text.strip(), model_id
        except ClientError as e:
            last_err = e
            if getattr(e, "code", None) in (404, 429) or "429" in str(e):
                continue
            raise
        except ServerError as e:
            last_err = e
            time.sleep(1)
    raise last_err

def try_render_chart(df: pd.DataFrame):
    """Automatically plot compact aggregated results for instant visual exploration."""
    if df.empty or len(df) < 2 or len(df) > 25 or len(df.columns) < 2:
        return
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]
    if not num_cols or not cat_cols:
        return
    x_col = cat_cols[0]
    y_col = num_cols[0]
    chart_df = df[[x_col, y_col]].dropna().set_index(x_col)
    if "month" in x_col.lower() or "date" in x_col.lower():
        st.line_chart(chart_df, width="stretch")
    else:
        st.bar_chart(chart_df, width="stretch")

# ---------------------------------------------------------------------------
# 4. Sidebar Configuration & Session History
# ---------------------------------------------------------------------------
if "query_input" not in st.session_state:
    st.session_state.query_input = "What is the total confirmed net sales in MYR and total count of confirmed deals?"
if "history" not in st.session_state:
    st.session_state.history = []

configured_key = ""
try:
    configured_key = st.secrets.get("GEMINI_API_KEY", "")
except Exception:
    pass
if not configured_key:
    configured_key = os.getenv("GEMINI_API_KEY", "")

with st.sidebar:
    st.markdown("### ⚙ Engine Configuration")
    if configured_key:
        st.success("Gemini API key loaded from secrets.")
        api_key = configured_key
    else:
        api_key = st.text_input("Gemini API Key", type="password", placeholder="Paste AI Studio key...")

    st.info(f"**Data Coverage:** `{KPIS['min_date']}` to `{KPIS['max_date']}` ({KPIS['active_months']} months across Batch 1 & Batch 2)")

    st.markdown("---")
    st.markdown("### 🧪 Benchmark Presets")
    presets = {
        "Aggregation · Confirmed Sales": "What is the total confirmed net sales in MYR and total count of confirmed deals?",
        "KPI Ratio · Win Rate": "What is the overall win rate percentage across all closed deals?",
        "Dimension Join · Top Customers": "Which top 5 customers generated the highest confirmed net sales in MYR?",
        "Line-Item Join · Product Family": "Show total confirmed net revenue and total units sold by product family.",
        "Time Trend · Monthly Revenue": "Show monthly confirmed net sales in MYR ordered chronologically by event_year_month.",
        "Source Independence · CRM Overlap": "How many customers exist in each source presence category (Both, Salesforce Only, Odoo Only)?",
        "Data Quality Audit · Mismatches": "How many sales events have a Salesforce amount mismatch or an Odoo header mismatch?",
    }
    for label, prompt_text in presets.items():
        if st.button(label, width="stretch"):
            st.session_state.query_input = prompt_text

    if st.session_state.history:
        st.markdown("---")
        st.markdown("### 🕘 Recent Queries")
        for idx, item in enumerate(reversed(st.session_state.history[-5:])):
            if st.button(f"{idx+1}. {item['question'][:42]}...", key=f"hist_{idx}", width="stretch"):
                st.session_state.query_input = item["question"]

# ---------------------------------------------------------------------------
# 5. Main Interactive Workspace Tabs
# ---------------------------------------------------------------------------
tab_chat, tab_schema = st.tabs(["⚡ Conversational GenBI Workspace", "▦ Mart Schema & Data Explorer"])

with tab_chat:
    q_col, btn_col = st.columns([5, 1])
    with q_col:
        question = st.text_input(
            "Ask a sales analytics question in plain English:",
            key="query_input",
            label_visibility="collapsed",
            placeholder="e.g., Compare confirmed net sales between customers in Both CRMs vs Salesforce Only...",
        )
    with btn_col:
        run_clicked = st.button("Run Query ▶", type="primary", width="stretch")

    if run_clicked and question:
        if not api_key:
            st.error("Please enter your Gemini API Key in the sidebar.")
        else:
            try:
                t0 = time.perf_counter()
                raw_sql, used_model = generate_sql(question, api_key)
                llm_sec = round(time.perf_counter() - t0, 3)

                # Strip markdown fences and enforce single-statement read-only SQL
                sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", raw_sql, flags=re.IGNORECASE).strip()
                if not sql.upper().lstrip().startswith(("SELECT", "WITH")):
                    st.error(f"Blocked non-read-only SQL statement: {sql}")
                    st.stop()
                if ";" in sql.rstrip().rstrip(";") or FORBIDDEN_SQL.search(sql):
                    st.error("Blocked: only a single read-only SELECT statement is allowed.")
                    st.stop()

                t1 = time.perf_counter()
                result_df = con.cursor().execute(sql).df()
                db_sec = round(time.perf_counter() - t1, 3)

                st.session_state.history.append({"question": question, "sql": sql, "rows": len(result_df)})

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("LLM Model", used_model)
                m2.metric("LLM Latency", f"{llm_sec} s")
                m3.metric("DuckDB Latency", f"{db_sec} s")
                m4.metric("Rows Returned", f"{len(result_df):,}")

                res_col, sql_col = st.columns([3, 2])
                with res_col:
                    st.markdown("#### Query Result")
                    try_render_chart(result_df)
                    st.dataframe(result_df, width="stretch")
                    st.download_button(
                        "⬇ Export Result as CSV",
                        data=result_df.to_csv(index=False).encode("utf-8"),
                        file_name="genbi_query_result.csv",
                        mime="text/csv",
                    )
                with sql_col:
                    st.markdown("#### Generated DuckDB SQL")
                    st.code(sql, language="sql")
                    st.caption("Validated against read-only regex & external-access sandbox.")

            except Exception as e:
                st.error(f"Query failed: {e}")

with tab_schema:
    st.markdown("#### Dimensional Information Mart Blueprint (`mart` Schema)")
    st.caption(f"Data window covered: {KPIS['min_date']} to {KPIS['max_date']} ({KPIS['active_months']} active months). Inspect column types, row counts, and sample records loaded into DuckDB.")

    selected_tbl = st.selectbox("Inspect table:", MART_TABLES, index=4)
    role, desc = TABLE_META[selected_tbl]
    cur = con.cursor()
    row_cnt = cur.execute(f"SELECT COUNT(*) FROM mart.{selected_tbl}").fetchone()[0]
    desc_df = cur.execute(f"DESCRIBE mart.{selected_tbl}").df()[["column_name", "column_type", "null"]]
    preview_df = cur.execute(f"SELECT * FROM mart.{selected_tbl} LIMIT 10").df()

    tag_cls = "tag-fact" if role == "Fact" else "tag-dim"
    st.markdown(
        f"""
        <div class="schema-card">
          <div class="schema-head">
            <div><strong style="font-size:1.05rem;">mart.{selected_tbl}</strong></div>
            <div><span class="{tag_cls}">{role}</span> &nbsp; <span style="color:#94a3b8;font-size:0.8rem;">{row_cnt:,} rows · {len(desc_df)} columns</span></div>
          </div>
          <div style="color:#cbd5e1;font-size:0.85rem;">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_left, c_right = st.columns([1, 2])
    with c_left:
        st.markdown("**Column Definitions**")
        st.dataframe(desc_df, width="stretch", hide_index=True)
    with c_right:
        st.markdown("**Sample Records (Top 10)**")
        st.dataframe(preview_df, width="stretch", hide_index=True)