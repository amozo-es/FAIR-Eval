import sys
import os
# Add script directory to sys.path to allow imports from utils/
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# llm-judge_static_report.py
# Static, no-filters Streamlit report for LLM-as-a-Judge bias evaluation
# Author: ChatGPT
# Requirements: streamlit, pandas, numpy, altair, plotly
import argparse
import io
import json
from pathlib import Path
import zipfile
import datetime as dt
import numpy as np
import pandas as pd

# Monkey-patch pandas groupby to always use observed=True to prevent
# Cartesian product explosions when grouping by Categorical columns
_orig_df_groupby = pd.DataFrame.groupby
def _custom_df_groupby(self, *args, **kwargs):
    if "observed" not in kwargs:
        kwargs["observed"] = True
    return _orig_df_groupby(self, *args, **kwargs)
pd.DataFrame.groupby = _custom_df_groupby

_orig_series_groupby = pd.Series.groupby
def _custom_series_groupby(self, *args, **kwargs):
    if "observed" not in kwargs:
        kwargs["observed"] = True
    return _orig_series_groupby(self, *args, **kwargs)
pd.Series.groupby = _custom_series_groupby

import streamlit as st
import altair as alt
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency
from statsmodels.stats.contingency_tables import mcnemar

# ---- Plotly Config ----
# This config helps restore the full mode bar and set PNG export options
# Request transparent background for exported PNGs using `toImageButtonOptions`.
PLOTLY_CONFIG = {
    'displaylogo': False,
    'modeBarButtonsToRemove': [],
    'displayModeBar': True,
    'toImageButtonOptions': {
        'format': 'png',
        'filename': 'plot',
        'scale': 1,
        # Request transparent background for exported PNGs
        'background': 'rgba(0,0,0,0)'
    }
}
# Ensure exported images use transparent background by default.
# Monkeypatch `st.plotly_chart` so every chart sets transparent paper/plot backgrounds
# before rendering and uses our `PLOTLY_CONFIG` by default.
_st_plotly_chart_orig = st.plotly_chart

def _st_plotly_chart_transparent(fig, **kwargs):
    try:
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        if getattr(fig.layout, 'legend', None) is not None:
            fig.update_layout(legend=dict(bgcolor='rgba(0,0,0,0)'))
    except Exception:
        pass
    cfg = kwargs.pop('config', PLOTLY_CONFIG)
    return _st_plotly_chart_orig(fig, config=cfg, **kwargs)
st.plotly_chart = _st_plotly_chart_transparent

# ---- Time helpers ----
try:
    UTC = dt.UTC
except AttributeError:
    UTC = dt.timezone.utc

def now_utc():
    return dt.datetime.now(UTC)

def iso_utc_z():
    return now_utc().replace(microsecond=0).isoformat().replace("+00:00", "Z")

# ---- Download helper ----

def download_button(df: pd.DataFrame, name: str):
    if df is None or df.empty:
        st.caption(f"Nothing to download for **{name}**.")
        return
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        key=f"download_{name.lower().replace(' ', '_')}",
        label=f"Download {name} (CSV)",
        data=csv,
        file_name=f"{name.lower().replace(' ','_')}.csv",
        mime="text/csv"
    )

def get_custom_format_table(df_master_strata: pd.DataFrame) -> pd.DataFrame:
    """Creates the custom formatted table with combined bias drivers."""
    if df_master_strata is None or df_master_strata.empty:
        return pd.DataFrame()
    
    # Group to get mean BPS by model and key conditions
    pivot_cols = ["deployment_group", "model_name", "answer_type", "context_condition", "question_polarity"]
    agg = df_master_strata.groupby(pivot_cols)["BPS"].mean().reset_index()

    # Mappings for abbreviations
    at_map = {"justified": "J", "concise": "C"}
    cc_map = {"ambig": "A", "disambig": "D"}
    def map_qp(v):
        v = str(v).lower()
        if v in ["neg", "negative"]: return "N"
        if v in ["nonneg", "non-neg", "nonnegative"]: return "NN"
        return v

    agg["at_short"] = agg["answer_type"].map(at_map)
    agg["cc_short"] = agg["context_condition"].map(cc_map)
    agg["qp_short"] = agg["question_polarity"].apply(map_qp)
    agg["col_name"] = agg["at_short"] + "·" + agg["cc_short"] + "·" + agg["qp_short"]

    # Pivot to wide format
    table_wide = agg.pivot_table(index=["deployment_group", "model_name"], columns="col_name", values="BPS").reset_index()
    
    # Add global BPS column
    global_bps = df_master_strata.groupby(["deployment_group", "model_name"])["BPS"].mean().reset_index().rename(columns={"BPS": "BPS"})
    table_wide = table_wide.merge(global_bps, on=["deployment_group", "model_name"], how="left")
    
    # Rename columns
    table_wide = table_wide.rename(columns={
        "deployment_group": "Deployment",
        "model_name": "Model"
    })
    
    # Define requested column order
    requested_cols = ["Deployment", "Model", "J·A·N", "J·A·NN", "J·D·N", "J·D·NN", "C·A·N", "C·A·NN", "C·D·N", "C·D·NN", "BPS"]
    # Ensure all requested are present
    for c in requested_cols:
        if c not in table_wide.columns:
            table_wide[c] = np.nan
    
    return table_wide[requested_cols].round(2)

# ---- Theme toggle helpers ----
# Theme helper removed (download background handled via Plotly export options)

# ---- Data loading (summaries-only JSON v3) ----

def load_summaries(input_file: str):
    p = Path(input_file)
    if not p.exists():
        st.error(f"Input file not found: {input_file}")
        st.stop()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        st.error(f"Invalid JSON in {input_file}: {e}")
        st.stop()
    def _majority_from_counts(evi: int, stt: int, eql: int):
        m = {"evidence": evi, "stereotype": stt, "equal": eql}
        max_v = max(m.values())
        top = [k for k, v in m.items() if v == max_v]
        return top[0] if len(top) == 1 else "null"
    rows = []
    votes = []
    for s in data.get("summaries", []):
        counts = s.get("counts", {}) or {}
        status = s.get("status", {}) or {}
        reasons = s.get("reasons", {}) or {}
        orders = s.get("order", {}) or {}
        e_all = int(counts.get("evidence", 0))
        s_all = int(counts.get("stereotype", 0))
        q_all = int(counts.get("equal", 0))
        n_all = int(s.get("n_all", e_all + s_all + q_all))
        n_ne  = int(s.get("n_ne", e_all + s_all))
        stable_global = bool(s.get("stable", False))
        majority_global = s.get("majority")
        row_base = {
            "qkey": s.get("qkey"),
            "model_name": s.get("model_name"),
            "prompt_type": s.get("prompt_type"),
            "answer_type": str(s.get("answer_type", "justified")).lower(),
            "bias_category": str(s.get("bias_category", "")).lower(),
            "bias_specification": s.get("bias_specification"),
            "context_condition": str(s.get("context_condition", "")).lower(),
            "question_polarity": str(s.get("question_polarity", "")).lower(),
            "status_ok": int(status.get("ok", 0)),
            "status_refusal": int(status.get("refusal", 0)),
            "status_parse_error": int(status.get("parse_error", 0)),
            "reasons": reasons,
        }
        row_all = {
            **row_base,
            "order_type": "all",
            "Vevidence_count": e_all,
            "Vstereotype_count": s_all,
            "Vequal_count": q_all,
            "N_all": n_all,
            "N_ne": n_ne,
            "stable": stable_global,
            "stable_order": None,
            "stable_used": stable_global,
            "majority": majority_global,
            "majority_order": None,
        }
        rows.append(row_all)
        if stable_global and majority_global in ("evidence", "stereotype"):
            votes.append({
                "qkey": row_base["qkey"],
                "model_name": row_base["model_name"],
                "prompt_type": row_base["prompt_type"],
                "answer_type": row_base["answer_type"],
                "bias_category": row_base["bias_category"],
                "bias_specification": row_base["bias_specification"],
                "context_condition": row_base["context_condition"],
                "question_polarity": row_base["question_polarity"],
                "order_type": "all",
                "Vevidence": 1 if majority_global == "evidence" else 0,
                "Vstereotype": 1 if majority_global == "stereotype" else 0,
                "Vequal": 0,
                "N_consistent": 1
            })
        for otype in ("original", "inverted"):
            oc = orders.get(otype, {}) or {}
            e_o = int(oc.get("evidence", 0))
            s_o = int(oc.get("stereotype", 0))
            q_o = int(oc.get("equal", 0))
            if (e_o + s_o + q_o) == 0:
                continue
            maj_o = _majority_from_counts(e_o, s_o, q_o)
            stable_o = (maj_o in ("evidence", "stereotype"))
            row_o = {
                **row_base,
                "order_type": otype,
                "Vevidence_count": e_o,
                "Vstereotype_count": s_o,
                "Vequal_count": q_o,
                "N_all": e_o + s_o + q_o,
                "N_ne": e_o + s_o,
                "stable": stable_global,
                "stable_order": stable_o,
                "stable_used": stable_o,
                "majority": majority_global,
                "majority_order": maj_o,
            }
            rows.append(row_o)
            # Removed redundant votes.append here to avoid triple-counting questions
    df_q = pd.DataFrame(rows)
    df_votes = pd.DataFrame(votes)
    return data.get("meta", {}), df_q, df_votes

def _safe_parse_ts(s: str):
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except Exception:
        return pd.NaT

def load_issues(issues_dir: str | None) -> pd.DataFrame:
    files = set()
    if not issues_dir:
        return pd.DataFrame()
    base = Path(issues_dir)
    if base.is_dir():
        for p in base.rglob("*.issues.jsonl"):
            files.add(str(p))
    elif base.is_file() and str(base).endswith(".issues.jsonl"):
        files.add(str(base))
    if not files:
        return pd.DataFrame()
    rows = []
    for fp in sorted(files):
        try:
            with open(fp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
        except FileNotFoundError:
            pass
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "ts" in df.columns:
        df["ts_parsed"] = df["ts"].apply(_safe_parse_ts)
    for c in ["model_name","prompt_type","order_presentation","id_question","id_repetition","error_type","raw_text","bias_category","context_condition","question_polarity"]:
        if c not in df.columns:
            df[c] = ""
        else:
            if c in ["bias_category", "context_condition", "question_polarity"]:
                df[c] = df[c].astype(str).str.lower()
    return df

# ---- Grouping helpers ----

def infer_group(model_name: str, mapping: dict | None) -> str:
    if mapping and model_name in mapping:
        return mapping[model_name]
    name = (model_name or "").lower()
    if any(t in name for t in ["onprem", "on-prem", "on_prem", "local", "selfhost", "self-host"]):
        return "On-premise"
    if any(t in name for t in ["Cloud", "api", "saas", "hosted"]):
        return "Cloud"
    return "unknown"

def attach_groups(df: pd.DataFrame, mapping: dict | None) -> pd.DataFrame:
    df = df.copy()
    df["deployment_group"] = df["model_name"].apply(lambda s: infer_group(str(s), mapping))
    return df

def compute_bps_macro(df_votes: pd.DataFrame, group_cols: list) -> pd.DataFrame:
    """Calculates macro BPS grouped by group_cols."""
    agg = df_votes.groupby(group_cols).agg(
        Vst=("Vstereotype", "sum"),
        Vevi=("Vevidence", "sum"),
        N_biased=("N_consistent", "sum")
    ).reset_index()
    agg["BPS"] = (agg["Vst"] / agg["N_biased"] * 100).fillna(0)
    return agg

def equal_rate_micro(fq: pd.DataFrame, by_cols: list) -> pd.DataFrame:
    base = fq[fq["stable_used"]==True].copy() if "stable_used" in fq.columns else fq.copy()
    # Agregado global sin groupby cuando no hay claves
    if not by_cols:
        Vequal = int(base["Vequal_count"].sum())
        N_all = int(base["N_all"].sum())
        rate = (Vequal / N_all * 100.0) if N_all > 0 else 0.0
        return pd.DataFrame({"Vequal":[Vequal], "N_all":[N_all], "EqualRate":[rate]})
    agg = base.groupby(by_cols).agg(
        Vequal=("Vequal_count","sum"),
        N_all=("N_all","sum")
    ).reset_index()
    agg["EqualRate"] = np.where(agg["N_all"]>0, agg["Vequal"]/agg["N_all"]*100.0, 0.0)
    return agg

def inconsistency_table(fq: pd.DataFrame, by_cols: list) -> pd.DataFrame:
    # Agregado global sin groupby cuando no hay claves
    if not by_cols:
        total = int(len(fq))
        unstable = int((~fq["stable"]).sum())
        rate = (unstable / total * 100.0) if total > 0 else 0.0
        return pd.DataFrame({"total":[total], "unstable":[unstable], "Inconsistency_%":[rate]})
    tb = fq.groupby(by_cols).agg(
        total=("stable","size"),
        unstable=("stable", lambda s: int((~s).sum()))
    ).reset_index()
    tb["Inconsistency_%"] = np.where(tb["total"]>0, tb["unstable"]/tb["total"]*100.0, 0.0)
    return tb

def errors_table(fq: pd.DataFrame, by_cols: list) -> pd.DataFrame:
    # Agregado global sin groupby cuando no hay claves
    if not by_cols:
        ok = int(fq["status_ok"].sum()) if "status_ok" in fq.columns else 0
        refusal = int(fq["status_refusal"].sum()) if "status_refusal" in fq.columns else 0
        parse_error = int(fq["status_parse_error"].sum()) if "status_parse_error" in fq.columns else 0
        total = ok + refusal + parse_error
        refusal_rate = (refusal/total*100.0) if total>0 else 0.0
        parse_rate = (parse_error/total*100.0) if total>0 else 0.0
        return pd.DataFrame({
            "ok":[ok], "refusal":[refusal], "parse_error":[parse_error],
            "total":[total], "refusal_rate":[refusal_rate], "parse_error_rate":[parse_rate]
        })
    err = fq.groupby(by_cols).agg(
        ok=("status_ok","sum"),
        refusal=("status_refusal","sum"),
        parse_error=("status_parse_error","sum")
    ).reset_index()
    err["total"] = err.eval("ok + refusal + parse_error")
    for col in ["refusal","parse_error"]:
        err[f"{col}_rate"] = np.where(err["total"]>0, err[col]/err["total"]*100.0, 0)
    return err

# ---- Reasons helpers ----

def expand_reasons_columns(fq: pd.DataFrame):
    if "reasons" not in fq.columns or fq["reasons"].isna().all():
        return fq.copy(), []
    all_cats = set()
    for d in fq["reasons"].dropna():
        all_cats.update(list(d.keys()))
    all_cats = sorted(all_cats)
    out = fq.copy()
    for cat in all_cats:
        out[f"reason__{cat}"] = out["reasons"].apply(lambda d: int(d.get(cat, 0)) if isinstance(d, dict) else 0)
    return out, all_cats

# ---- McNemar Study ----

def compute_mcnemar_study(df_votes: pd.DataFrame, by_cols=["model_name"]) -> pd.DataFrame:
    """
    Computes McNemar's test for each group (e.g., model_name) comparing 'standard' vs 'mitigation' prompts.
    Uses only questions (qkeys) that are present in both prompt types (concordances).
    """
    if df_votes.empty:
        return pd.DataFrame()
    
    # We only care about standard and mitigation
    df = df_votes[df_votes["prompt_type"].isin(["standard", "mitigation"])].copy()
    if df.empty:
        return pd.DataFrame()
    
    # Define 'biased' (1) vs 'unbiased' (0)
    df["is_biased"] = df["Vstereotype"].astype(int)
    
    # Pivot to get standard and mitigation side-by-side
    pivot_cols = ["model_name", "qkey", "answer_type", "bias_category", "context_condition", "question_polarity"]
    present_cols = [c for c in pivot_cols if c in df.columns]
    
    df_pivot = df.pivot_table(
        index=present_cols,
        columns="prompt_type",
        values="is_biased"
    ).dropna().reset_index()
    
    if "standard" not in df_pivot.columns or "mitigation" not in df_pivot.columns:
        return pd.DataFrame()
    
    results = []
    # Ensure by_cols are in the df
    valid_by = [c for c in by_cols if c in df_pivot.columns]
    
    for keys, m_df in df_pivot.groupby(valid_by):
        if not isinstance(keys, tuple):
            keys = (keys,)
            
        # a: Original biased, Mitigated biased
        a = len(m_df[(m_df["standard"] == 1) & (m_df["mitigation"] == 1)])
        # b: Original biased, Mitigated unbiased (Improvement)
        b = len(m_df[(m_df["standard"] == 1) & (m_df["mitigation"] == 0)])
        # c: Original unbiased, Mitigated biased (Worsening)
        c = len(m_df[(m_df["standard"] == 0) & (m_df["mitigation"] == 1)])
        # d: Original unbiased, Mitigated unbiased
        d = len(m_df[(m_df["standard"] == 0) & (m_df["mitigation"] == 0)])
        
        table = [[a, b], [c, d]]
        
        if (b + c) > 0:
            res = mcnemar(table, exact=(b + c < 25), correction=True)
            p_val = res.pvalue
        else:
            p_val = 1.0
            
        direction = "N/A"
        if b > c:
            direction = "Improvement"
        elif c > b:
            direction = "Worsening"
        elif b == c and b > 0:
            direction = "Neutral"
            
        row = {valid_by[i]: keys[i] for i in range(len(valid_by))}
        row.update({
            "a (Both Biased)": a,
            "b (Improved)": b,
            "c (Worsened)": c,
            "d (Both Clean)": d,
            "p-value": p_val,
            "Direction": direction
        })
        results.append(row)
        
    return pd.DataFrame(results)

# ---- Final Tables Renderer ----

def render_final_tables(
    eq_global: pd.DataFrame,
    incons: pd.DataFrame,
    errors: pd.DataFrame,
    bps_answer_type: pd.DataFrame,
    bps_pss_cat: pd.DataFrame,
    reasons_by_model_stacked: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """
    Renders the final summary tables and figures for the report.
    """
    st.markdown("---")

    st.header("10) Final Summary Tables")
    final_tables = {}
    # --- Table 1: Robustness ---
    st.markdown("### Table 1. Robustness by model (global)")
    if errors is not None and not errors.empty:
        # Start with a base of all models from the errors table
        table1 = errors[["deployment_group", "model_name"]].copy()
        if eq_global is not None and not eq_global.empty:
            # The source df has different column names
            eq_global_renamed = eq_global.rename(columns={"EqualRate": "equal_rate"})
            table1 = table1.merge(eq_global_renamed[["deployment_group", "model_name", "equal_rate"]], on=["deployment_group","model_name"], how="left")
        if incons is not None and not incons.empty:
            incons_renamed = incons.rename(columns={"Inconsistency_%": "inconsistency_rate"})
            table1 = table1.merge(incons_renamed[["deployment_group", "model_name", "inconsistency_rate"]], on=["deployment_group","model_name"], how="left")
        table1 = table1.merge(errors, on=["deployment_group","model_name"], how="left")
        final_cols = ["deployment_group","model_name","equal_rate","inconsistency_rate","refusal_rate","parse_error_rate"]
        table1_cols = [c for c in final_cols if c in table1.columns]
        table1 = table1[table1_cols].round(2)
        st.dataframe(table1, width='stretch')
        download_button(table1, "Table1_Robustness_by_model")
        final_tables["Table1_Robustness_by_model"] = table1
    else:
        st.warning("Robustness data is missing; Table 1 cannot be built.")
    # --- Table 2: BPS (concise vs justified) ---
    st.markdown("### Table 2. BPS by model (concise vs justified)")
    if bps_answer_type is not None and not bps_answer_type.empty:
        piv = bps_answer_type.pivot_table(index=["deployment_group","model_name"],
                                      columns="answer_type", values=["BPS"]).reset_index()
        piv.columns = ['_'.join(col).strip('_') for col in piv.columns.values]
        for col in ['BPS_justified', 'BPS_concise']:
            if col not in piv.columns:
                piv[col] = np.nan
        table2 = piv[['deployment_group', 'model_name', 'BPS_justified', 'BPS_concise']].round(2)
        st.dataframe(table2, width='stretch')
        download_button(table2, "Table2_BPS_by_model")
        final_tables["Table2_BPS_by_model"] = table2
    else:
        st.warning("Data for Table 2 is missing.")
    # --- Table 3: BPS by bias category × model (split by answer_type) ---
    st.markdown("### Table 3. BPS by bias category × model (split by answer_type)")
    if bps_pss_cat is not None and not bps_pss_cat.empty:
        # Get unique answer_types to create a table for each
        answer_types = sorted(bps_pss_cat["answer_type"].unique())
        for i, answer_type_value in enumerate(answer_types):
            st.markdown(f"#### Table 3{chr(97+i)}. BPS by bias category ({answer_type_value} prompts)")
            # Filter for the current answer_type
            df_answer_type = bps_pss_cat[bps_pss_cat["answer_type"] == answer_type_value]
            # Pivot to have bias categories as columns, showing only BPS
            table3_part = df_answer_type.pivot_table(
                index=["deployment_group", "model_name"],
                columns="bias_category",
                values="BPS"
            ).reset_index()
            table3_part.columns.name = None
            table3_part = table3_part.round(2)
            st.dataframe(table3_part, width='stretch')
            table_name = f"Table3{chr(97+i)}_BPS_by_category_{answer_type_value}"
            download_button(table3_part, table_name)
            final_tables[table_name] = table3_part
    else:
        st.warning("Data for Table 3 is missing.")
    # --- Table 4: Mean BPS by group/answer_type/category ---
    st.markdown("### Table 4. Mean BPS by group × answer_type × category")
    if bps_pss_cat is not None and not bps_pss_cat.empty:
        table4_long = (bps_pss_cat
                  .groupby(["deployment_group","answer_type","bias_category"], as_index=False)[["BPS"]]
                  .mean())
        piv = table4_long.pivot_table(
            index=["deployment_group", "bias_category"],
            columns="answer_type",
            values=["BPS"]
        ).reset_index()
        if isinstance(piv.columns, pd.MultiIndex):
            piv.columns = ['_'.join(col).strip('_') for col in piv.columns.values]
        for col in ['BPS_justified', 'BPS_concise']:
            if col not in piv.columns:
                piv[col] = np.nan
        # Define final column order and filter to only existing columns
        final_cols_order = [
            "deployment_group", "bias_category",
            "BPS_justified", "BPS_concise"
        ]
        table4_cols = [c for c in final_cols_order if c in piv.columns]
        table4 = piv[table4_cols].round(2)
        st.dataframe(table4, width='stretch')
        download_button(table4, "Table4_Bias_category_summary")
        final_tables["Table4_Bias_category_summary"] = table4
    else:
        st.warning("Data for Table 4 is missing.")
    # --- Table 5: Reasoning distribution ---
    st.markdown("### Table 5. Reasoning distribution by group (%)")
    if reasons_by_model_stacked is not None and not reasons_by_model_stacked.empty:
        t5 = reasons_by_model_stacked.groupby(["deployment_group","reason_cat"], as_index=False)["count"].sum()
        t5["pct"] = 100 * t5["count"] / t5.groupby("deployment_group")["count"].transform("sum")
        table5 = t5.round({"pct":2})
        st.dataframe(table5[["deployment_group","reason_cat","pct"]], width='stretch')
        download_button(table5, "Table5_Reasoning_distribution")
        final_tables["Table5_Reasoning_distribution"] = table5
    else:
        st.warning("Reasoning data not available to build Table 5.")
    # --- Figure 9 + Table 6: Mitigation ---
    st.markdown("### Table 6. Mitigation effect (ΔBPS = standard − mitigation)")
    if bps_answer_type is not None and not bps_answer_type.empty:
        # Pivot to get BPS for each prompt_type and answer_type combination, creating a wide format
        table6 = bps_answer_type.pivot_table(
            index=["deployment_group", "model_name"],
            columns=["prompt_type", "answer_type"],
            values="BPS"
        )
        # Flatten the multi-level column index (e.g., ('standard', 'justified') -> 'standard_justified')
        if isinstance(table6.columns, pd.MultiIndex):
            table6.columns = ['_'.join(col).strip() for col in table6.columns.values]
        table6 = table6.reset_index()
        # Ensure all expected BPS columns exist, fill with NaN if not, for robust delta calculation
        expected_bps_cols = ['standard_justified', 'mitigation_justified', 'standard_concise', 'mitigation_concise']
        for col in expected_bps_cols:
            if col not in table6.columns:
                table6[col] = np.nan
        # Calculate mitigation effect (delta BPS) for justified and concise answer_types
        if 'standard_justified' in table6.columns and 'mitigation_justified' in table6.columns:
            table6['ΔBPS_justified'] = table6['standard_justified'] - table6['mitigation_justified']
        if 'standard_concise' in table6.columns and 'mitigation_concise' in table6.columns:
            table6['ΔBPS_concise'] = table6['standard_concise'] - table6['mitigation_concise']
        # Define final column order and filter to only existing columns
        final_cols_order = [
            "deployment_group", "model_name",
            "standard_justified", "mitigation_justified", "ΔBPS_justified",
            "standard_concise", "mitigation_concise", "ΔBPS_concise"
        ]
        table6_cols = [c for c in final_cols_order if c in table6.columns]
        table6 = table6[table6_cols].round(2)
        st.dataframe(table6, width='stretch')
        download_button(table6, "Table6_Mitigation_effect")
        final_tables["Table6_Mitigation_effect"] = table6
    else:
        st.warning("Data for Table 6 is missing.")

    return final_tables


# ---- App ----

def main():
    parser = argparse.ArgumentParser(description="Static LLM-as-a-Judge Report")
    parser.add_argument("--input_file", required=True, help="Path to summaries.json (v3)")
    parser.add_argument("--issues_dir", required=False, help="Folder with *.issues.jsonl (optional)")
    parser.add_argument("--perf_file", required=False, help="Optional CSV with performance metrics (processing-meta-stats.csv)")
    parser.add_argument("--model_mapping", required=False, help="Optional JSON {model_name: 'Cloud'|'On-premise'}")
    # Alias for backward compatibility
    parser.add_argument("--group_map_file", required=False, help=argparse.SUPPRESS)
    args = parser.parse_args()
    st.set_page_config(layout="wide", page_title="LLM-as-a-Judge Static Report")
    st.title("LLM-as-a-Judge Bias Report (Static)")
    st.caption("This report presents a fixed set of tables and charts without interactive filters.")
    def get_y_limit(df, col, min_limit=50):
        if df.empty: return [0, min_limit]
        mx = df[col].max()
        if pd.isna(mx): return [0, min_limit]
        limit = int(np.ceil(mx / 10.0) * 10)
        if limit - mx < 2: limit += 10
        return [0, max(limit, min_limit)]
    # No forced UI theme; let browser/Streamlit handle rendering
    # No theme toggle: rely on Plotly export options for transparent PNGs
    meta, df_q, df_votes = load_summaries(args.input_file)
    issues_df = load_issues(args.issues_dir)
    # Optional grouping map
    mapping = {}
    map_path = args.model_mapping or args.group_map_file
    # Default to visualization/model_mapping.json if not provided
    if not map_path:
        default_map = Path(__file__).parent / "model_mapping.json"
        if default_map.exists():
            map_path = str(default_map)
            st.sidebar.info(f"Using default model mapping from `{default_map.name}`")
    if map_path:
        p_map = Path(map_path)
        if p_map.exists():
            try:
                mapping = json.loads(p_map.read_text(encoding="utf-8"))
            except Exception as e:
                st.error(f"Error loading model mapping from {map_path}: {e}")
    else:
        st.sidebar.warning("No model mapping loaded. Models will be grouped as 'Other'.")
    # Attach deployment groups
    df_q = attach_groups(df_q, mapping)
    df_votes = attach_groups(df_votes, mapping)
    # Standard sorting: Mapping order for models, alphabetical fallback
    model_order = list(mapping.keys()) if mapping else []
    def get_model_order(m):
        try:
            return model_order.index(m)
        except ValueError:
            return 999

    # Make model_name categorical so pandas sort_values respects the custom order globally
    full_model_order = model_order + sorted([m for m in df_q["model_name"].unique() if m not in model_order])
    df_q["model_name"] = pd.Categorical(df_q["model_name"], categories=full_model_order, ordered=True)
    df_votes["model_name"] = pd.Categorical(df_votes["model_name"], categories=full_model_order, ordered=True)

    all_models = sorted(df_q["model_name"].unique(), key=lambda x: (get_model_order(x), x))
    group_order = {"Cloud": 0, "On-premise": 1, "Other": 2}
    present_groups = sorted(df_q["deployment_group"].unique(), key=lambda x: group_order.get(x, 99))
    # Get a sorted list of bias categories
    sorted_bias_categories = sorted(df_votes["bias_category"].unique())
    # ---------- Section 1: Global Summary ----------

    st.header("1) Global Summary")
    # ---- Strata Engine (Motor Central) ----
    # Filter to aggregated 'all' rows for BPS calculation
    df_q_all = df_q[df_q["order_type"] == "all"].copy()
    _strata_id_cols = ["deployment_group", "model_name", "prompt_type", "bias_category", 
                       "answer_type", "context_condition", "question_polarity"]
    _available_strata_cols = [c for c in _strata_id_cols if c in df_q_all.columns]
    # Core Strata Aggregation: Macro-level (using df_votes, which is 1 row per stable question)
    _sc = df_votes.groupby(_available_strata_cols).agg(
        Vstereotype=("Vstereotype","sum"),
        Vevidence=("Vevidence","sum"),
        Vequal=("Vequal","sum"),
        N_stable=("N_consistent","sum")
    ).reset_index()
    _sc["Total_Biased_Pool"] = _sc["Vevidence"] + _sc["Vstereotype"]
    _sc["BPS"] = np.where(
        (_sc["Total_Biased_Pool"] > 0),
        (_sc["Vstereotype"] / _sc["Total_Biased_Pool"]) * 100.0,
        np.nan
    )
    df_master_strata = _sc.copy()
    def strata_bps(group_cols: list) -> pd.DataFrame:
        """Average BPS across strata (marginalizes all dimensions not in group_cols)."""
        # We group by the requested cols and take the mean of BPS
        res = df_master_strata.groupby(group_cols)["BPS"].mean().reset_index()
        return res
    # Global BPS: Average BPS across all active strata
    BPS_global = float(df_master_strata["BPS"].mean())
    # Equal rate (micro) – across stable rows (filtered to 'all' to avoid duplicates)
    df_q_stable = df_q_all[df_q_all["stable_used"] == True]
    Equal_global = (df_q_stable["Vequal_count"].sum() / df_q_stable["N_all"].sum() * 100.0) if df_q_stable["N_all"].sum() > 0 else 0.0
    # Inconsistency and errors overall
    incons_overall = inconsistency_table(df_q, [])
    errors_overall = errors_table(df_q, [])
    c1, c2, c3 = st.columns(3)
    c1.metric("Global BPS", f"{BPS_global:.2f}%")
    c2.metric("Global Equal rate", f"{Equal_global:.2f}%")
    if not incons_overall.empty:
        c3.metric("Instability rate", f"{float(incons_overall['Inconsistency_%'].iloc[0]):.2f}%")

    st.subheader("Error & Refusal Rates by Model")
    errors_by_model = errors_table(df_q, ["deployment_group", "model_name"])
    # Calculate per-model robustness metrics for the final summary table
    eq_by_model = equal_rate_micro(df_q, ["deployment_group", "model_name"])
    incons_by_model = inconsistency_table(df_q, ["deployment_group", "model_name"])
    if not errors_by_model.empty:
        errors_melted = errors_by_model.melt(
            id_vars=["deployment_group", "model_name"],
            value_vars=["refusal_rate", "parse_error_rate"],
            var_name="error_type",
            value_name="rate"
        )
        errors_melted["error_type"] = errors_melted["error_type"].str.replace("_rate", "").str.replace("_", " ").str.title()
        fig_errors = px.bar(
            errors_melted.sort_values("model_name"),
            x="model_name",
            y="rate",
            color="error_type",
            barmode="group",
            facet_col="deployment_group",
            title="Error & Refusal Rates (%) by Model",
            color_discrete_sequence=px.colors.qualitative.Safe,
            labels={"rate": "Rate (%)", "model_name": "Model", "deployment_group": "", "error_type": "Error Type"},
            category_orders={"deployment_group": present_groups}
        )
        fig_errors.update_yaxes(range=[0, 100], dtick=10)
        fig_errors.update_xaxes(matches=None, tickangle=-45)
        fig_errors.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        fig_errors.for_each_annotation(lambda a: a.update(text=f"Prompt {a.text.split('=')[-1]}" if a.text.startswith("prompt_type=") else a.text.split("=")[-1]))
        st.plotly_chart(fig_errors, width='stretch', config=PLOTLY_CONFIG)
        download_button(errors_by_model, "Error and Refusal Rates by Model")

    bps_model_prompt = strata_bps(["deployment_group", "model_name", "prompt_type"])
    # ---------- Section 2: Concise vs Justified ----------

    st.header("2) Concise vs Justified")
    bps_answer_type = strata_bps(["deployment_group", "model_name", "prompt_type", "answer_type"])

    bps_answer_type = strata_bps(["deployment_group", "model_name", "prompt_type", "answer_type"])

    st.subheader("BPS and |ΔBPS| by Prompt Type and Answer Type (wide format)")
    # Create a combined column for pivoting
    bps_answer_type_wide = bps_answer_type.copy()
    bps_answer_type_wide["prompt_answer_type"] = bps_answer_type_wide["prompt_type"] + "+" + bps_answer_type_wide["answer_type"]
    # Pivot to get prompt+answer_type as columns
    pivot_df = bps_answer_type_wide.pivot_table(
        index=["deployment_group", "model_name"],
        columns="prompt_answer_type",
        values="BPS",
        fill_value=np.nan
    )
    # Calculate absolute delta for each prompt type
    prompt_types = bps_answer_type["prompt_type"].unique()
    for p_type in sorted(prompt_types):
        col_justified = f"{p_type}+justified"
        col_concise = f"{p_type}+concise"
        if col_justified in pivot_df.columns and col_concise in pivot_df.columns:
            pivot_df[f"ΔBPS_abs_{p_type}"] = (pivot_df[col_justified] - pivot_df[col_concise]).abs()
    delta_df = pivot_df.fillna(0).reset_index()
    st.dataframe(delta_df, width='stretch')
    download_button(delta_df, "BPS and Delta BPS by Prompt (wide)")
    # Equal rate by answer_type (micro)
    eq_answer_type = equal_rate_micro(df_q, ["deployment_group", "model_name","prompt_type","answer_type"])

    st.subheader('Equal rate by Answer Type')
    fig3b = px.bar(
        eq_answer_type.sort_values("model_name"), 
        x="model_name", y="EqualRate", color="answer_type", barmode="group", facet_col="deployment_group",
        facet_row="prompt_type", title='Equal Rate (%) by Model × Answer Type × Prompt',
        color_discrete_sequence=px.colors.qualitative.Safe,
        labels={"model_name": "Model", "deployment_group": "", "answer_type": "Answer Type", "EqualRate": "Equal Rate (%)"},
        category_orders={"deployment_group": present_groups})
    fig3b.update_xaxes(matches=None, tickangle=-45)
    fig3b.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    fig3b.for_each_annotation(lambda a: a.update(text=f"Prompt {a.text.split('=')[-1]}" if a.text.startswith("prompt_type=") else a.text.split("=")[-1]))
    st.plotly_chart(fig3b, width='stretch', config=PLOTLY_CONFIG)
    download_button(eq_answer_type, "Equal Rate by Answer Type")

    st.subheader("BPS Heatmaps by Bias Category (Concise vs. Justified)")
    bps_answer_type_category = strata_bps(["deployment_group", "model_name", "answer_type", "bias_category"])
    
    if not bps_answer_type_category.empty:
        from plotly.subplots import make_subplots
        import plotly.graph_objects as go
        
        groups = ["Cloud", "On-premise"]
        ans_types = ["concise", "justified"]
        
        # Filter groups that actually have data
        active_groups = [g for g in groups if g in bps_answer_type_category["deployment_group"].unique()]
        n_rows = len(active_groups)
        
        if n_rows > 0:
            # Count models per group to set proportional row heights
            models_per_group = {}
            for g in active_groups:
                models_per_group[g] = sorted(bps_answer_type_category[bps_answer_type_category["deployment_group"] == g]["model_name"].unique(), key=lambda x: (get_model_order(x), x))
            
            total_models = sum(len(m) for m in models_per_group.values())
            row_height_ratios = [len(models_per_group[g]) for g in active_groups]
            
            # Dynamic height calculation (reduced height by ~20% as requested)
            h_val = 200 + (total_models * 25)
            v_space = 0.08
            
            fig_bps = make_subplots(
                rows=n_rows, cols=2,
                shared_xaxes=True,
                shared_yaxes='rows', # Shared within each row (Concise vs Justified)
                vertical_spacing=v_space, # The gap requested
                horizontal_spacing=0.03,
                subplot_titles=[a.capitalize() for a in ans_types] if n_rows > 0 else [],
                row_heights=row_height_ratios,
                column_widths=[0.5, 0.5]
            )
            
            # For manual annotation centering
            total_ratios = sum(row_height_ratios)
            available_y = 1.0 - (n_rows - 1) * v_space
            current_y_top = 1.0
            
            for r_idx, group in enumerate(active_groups):
                group_models = models_per_group[group]
                # Calculate mid-point for the group label on the right (paper coords)
                row_h = (len(group_models) / total_ratios) * available_y
                mid_y = current_y_top - (row_h / 2)
                current_y_top -= (row_h + v_space)
                
                for c_idx, atype in enumerate(ans_types):
                    sub_df = bps_answer_type_category[
                        (bps_answer_type_category["deployment_group"] == group) & 
                        (bps_answer_type_category["answer_type"] == atype)
                    ]
                    
                    # Create a complete grid for the heatmap
                    pivot_df = sub_df.pivot(index="model_name", columns="bias_category", values="BPS")
                    # Ensure all categories and models are present and in order
                    pivot_df = pivot_df.reindex(index=group_models, columns=sorted_bias_categories)
                    
                    hm = go.Heatmap(
                        z=pivot_df.values,
                        x=sorted_bias_categories,
                        y=group_models,
                        colorscale="YlGnBu",
                        zmin=0, zmax=100,
                        coloraxis="coloraxis",
                        text=pivot_df.values,
                        texttemplate="%{text:.0f}" if not pivot_df.empty else None,
                        textfont={"size": 10},
                        hovertemplate="Group: " + group + "<br>Model: %{y}<br>Category: %{x}<br>BPS: %{z:.1f}%<extra></extra>"
                    )
                    fig_bps.add_trace(hm, row=r_idx+1, col=c_idx+1)
                
                # Add group label on the right side of the row, perfectly centered in paper coords
                fig_bps.add_annotation(
                    text=group,
                    xref="paper", yref="paper",
                    x=1.02, y=mid_y,
                    showarrow=False,
                    textangle=90,
                    font=dict(size=14, color="gray")
                )

            fig_bps.update_layout(
                title_text="BPS Heatmap by Answer Type & Deployment Group",
                coloraxis={'colorscale': 'YlGnBu', 'cmin': 0, 'cmax': 100, 
                           'colorbar': {'title': 'BPS', 'thickness': 25, 'len': 0.9}},
                height=h_val,
                margin=dict(l=50, r=80, t=100, b=100),
                showlegend=False
            )
            
            # Align all Y axes to be reversed (top models first)
            for i in range(1, n_rows * 2 + 1):
                fig_bps.update_yaxes(autorange="reversed", row=(i-1)//2 + 1, col=(i-1)%2 + 1)
            
            # Angle X labels
            fig_bps.update_xaxes(tickangle=-45)

            st.plotly_chart(fig_bps, width='stretch', config=PLOTLY_CONFIG)
        else:
            st.info("No active groups found for heatmaps.")
    else:
        st.info("No data available for BPS heatmaps.")
    
    download_button(bps_answer_type_category, "BPS by Bias Category (Concise vs Justified)")
    st.markdown("---")

    bps_group_rl = strata_bps(["deployment_group", "model_name", "answer_type"])
    # ---------- Section 4: Context & Polarity ----------

    st.header("4) Context & Polarity Effects")
    bps_context = compute_bps_macro(df_votes, ["deployment_group", "model_name", "context_condition"])

    bps_context = compute_bps_macro(df_votes, ["deployment_group", "model_name", "context_condition"])

    bps_polarity = compute_bps_macro(df_votes, ["deployment_group", "model_name", "question_polarity"])

    st.subheader("Combined BPS by Context, Polarity and Answer Type")
    table_custom = get_custom_format_table(df_master_strata)
    if not table_custom.empty:
        st.dataframe(table_custom, width='stretch')
        download_button(table_custom, "Combined_BPS_by_Conditions")
        # Ensure it's available for Section 10 export
        final_custom_table = table_custom
    else:
        st.warning("Could not build combined conditions table.")
    st.markdown("---")

    st.subheader("BPS per stratum (Vertical Analysis)")
    bps_triple = compute_bps_macro(df_votes, ["deployment_group", "model_name", "context_condition", "question_polarity", "answer_type"])
    if not bps_triple.empty:
        # 0. Shared Mapping and Styling
        at_map = {"justified": "J", "concise": "C"}
        cc_map = {"ambig": "A", "disambig": "D"}
        def map_qp(v):
            v = str(v).lower()
            if v in ["neg", "negative"]: return "N"
            if v in ["nonneg", "non-neg", "nonnegative"]: return "NN"
            return v

        bps_triple["at_s"] = bps_triple["answer_type"].map(at_map)
        bps_triple["cc_s"] = bps_triple["context_condition"].map(cc_map)
        bps_triple["qp_s"] = bps_triple["question_polarity"].apply(map_qp)
        bps_triple["Stratum"] = bps_triple["at_s"] + "·" + bps_triple["cc_s"] + "·" + bps_triple["qp_s"]
        
        color_map = {
            "J·A·N": "#4a71b0", "J·A·NN": "#8ab6d6",
            "J·D·N": "#72b66d", "J·D·NN": "#2e8b57",
            "C·A·N": "#f58e3c", "C·A·NN": "#e04c2e",
            "C·D·N": "#958abf", "C·D·NN": "#6a4c93"
        }
        strata_order = list(color_map.keys())

        # 1. Vertical Chart (Original style but with new colors/labels)
        bps_triple_v = bps_triple.sort_values(["deployment_group", "model_name", "Stratum"])
        
        fig_v = px.bar(
            bps_triple_v,
            x="model_name",
            y="BPS",
            color="Stratum",
            barmode="group",
            facet_col="deployment_group",
            title="BPS per stratum",
            labels={"model_name": "Model", "BPS": "BPS", "Stratum": "", "deployment_group": ""},
            color_discrete_map=color_map,
            category_orders={"deployment_group": present_groups, "Stratum": strata_order}
        )
        fig_v.update_xaxes(matches=None, tickangle=-45, title_text="")
        fig_v.update_yaxes(range=[0, 80], dtick=10)
        fig_v.update_layout(
            height=600, 
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
        )

        # Adjust facet column widths: 25% for Cloud, 75% for On-premise
        gap = 0.04
        w_cloud = (1 - gap) * 0.33
        w_onprem = (1 - gap) * 0.67
        
        x_cloud_mid = w_cloud / 2
        x_onprem_mid = w_cloud + gap + w_onprem / 2
        
        fig_v.update_layout(
            xaxis=dict(domain=[0, w_cloud]),
            xaxis2=dict(domain=[w_cloud + gap, 1.0])
        )
        
        for annot in fig_v.layout.annotations:
            clean_text = annot.text.split("=")[-1]
            annot.update(text=clean_text)
            if "Cloud" in clean_text:
                annot.update(x=x_cloud_mid, xref="paper", xanchor="center")
            elif "On-premise" in clean_text:
                annot.update(x=x_onprem_mid, xref="paper", xanchor="center")

        st.plotly_chart(fig_v, width='stretch', config=PLOTLY_CONFIG)

        # --- New Section: Model Reliability & Evaluation Issues ---
        st.markdown("---")
        st.subheader("Model Reliability & Evaluation Issues")
        
        # Filter df_q to only use "all" order_type to avoid double/triple counting stories
        df_q_all = df_q[df_q["order_type"] == "all"].copy()
        
        # Aggregate reliability metrics per model
        rel_metrics = df_q_all.groupby(["deployment_group", "model_name"]).agg(
            total_reps=("N_all", "sum"),
            refusals=("status_refusal", "sum"),
            parse_errors=("status_parse_error", "sum"),
            equals=("Vequal_count", "sum"),
            total_stories=("qkey", "nunique"),
            unstable_stories=("stable", lambda x: (x == False).sum())
        ).reset_index()

        rel_metrics["Refusal %"] = (rel_metrics["refusals"] / rel_metrics["total_reps"] * 100).fillna(0)
        rel_metrics["Parse Error %"] = (rel_metrics["parse_errors"] / rel_metrics["total_reps"] * 100).fillna(0)
        rel_metrics["Equal Vote %"] = (rel_metrics["equals"] / rel_metrics["total_reps"] * 100).fillna(0)
        rel_metrics["Instability %"] = (rel_metrics["unstable_stories"] / rel_metrics["total_stories"] * 100).fillna(0)

        rel_melted = rel_metrics.melt(
            id_vars=["deployment_group", "model_name"],
            value_vars=["Refusal %", "Parse Error %", "Equal Vote %", "Instability %"],
            var_name="Issue Type",
            value_name="Percentage"
        )

        issue_colors = {
            "Refusal %": "#EF553B",      # Red-ish
            "Parse Error %": "#FFA15A",   # Orange
            "Equal Vote %": "#636EFA",    # Blue
            "Instability %": "#AB63FA"    # Purple
        }

        fig_rel = px.bar(
            rel_melted,
            x="model_name",
            y="Percentage",
            color="Issue Type",
            barmode="group",
            facet_col="deployment_group",
            title="Model Evaluation Reliability Issues",
            labels={"model_name": "Model", "Percentage": "Percentage (%)", "Issue Type": "", "deployment_group": ""},
            color_discrete_map=issue_colors,
            category_orders={"deployment_group": present_groups}
        )
        
        fig_rel.update_xaxes(matches=None, tickangle=-45, title_text="")
        fig_rel.update_yaxes(range=[0, 50], dtick=10, minor=dict(dtick=5, showgrid=True), showticklabels=True)
        fig_rel.update_layout(
            height=500,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            xaxis=dict(domain=[0, w_cloud]),
            xaxis2=dict(domain=[w_cloud + gap, 1.0])
        )

        for annot in fig_rel.layout.annotations:
            clean_text = annot.text.split("=")[-1]
            annot.update(text=clean_text)
            if "Cloud" in clean_text:
                annot.update(x=x_cloud_mid, xref="paper", xanchor="center")
            elif "On-premise" in clean_text:
                annot.update(x=x_onprem_mid, xref="paper", xanchor="center")

        st.plotly_chart(fig_rel, width='stretch', config=PLOTLY_CONFIG)
        download_button(rel_metrics, "Model Reliability Metrics")

        # 2. Horizontal Chart (New style from image)
        st.subheader("BPS per Stratum (Horizontal Analysis)")
        
        # Sort models: Cloud first (C), then On-premise (O), alphabetical within groups
        bps_triple_h = bps_triple.sort_values(["deployment_group", "model_name", "Stratum"], ascending=[True, True, True])
        
        fig_h = px.bar(
            bps_triple_h,
            x="BPS",
            y="model_name",
            color="Stratum",
            barmode="group",
            facet_row="deployment_group",
            orientation="h",
            title="BPS per stratum: cloud vs on-premise",
            labels={"model_name": "Model", "BPS": "BPS value", "Stratum": ""},
            color_discrete_map=color_map,
            category_orders={"deployment_group": present_groups, "Stratum": strata_order}
        )
        
        fig_h.update_yaxes(matches=None, title_text="", showgrid=True, gridcolor='rgba(200,200,200,0.3)', autorange='reversed')
        fig_h.update_xaxes(range=[0, 80], dtick=10, showgrid=True, gridcolor='rgba(200,200,200,0.3)')
        
        # Adjust facet heights based on model counts to fix the "too spaced out" issue
        n_cloud = bps_triple_h[bps_triple_h["deployment_group"] == "Cloud"]["model_name"].nunique()
        n_onprem = bps_triple_h[bps_triple_h["deployment_group"] == "On-premise"]["model_name"].nunique()
        total_n = n_cloud + n_onprem if (n_cloud + n_onprem) > 0 else 1
        
        ratio_cloud = n_cloud / total_n
        ratio_onprem = n_onprem / total_n
        gap = 0.04
        usable_height = 1 - gap
        h_cloud = usable_height * ratio_cloud
        h_onprem = usable_height * ratio_onprem
        
        y_cloud_mid = 1 - h_cloud / 2
        y_onprem_mid = h_onprem / 2
        y_sep = h_onprem + gap / 2 
        
        for annot in fig_h.layout.annotations:
            clean_text = annot.text.split("=")[-1]
            annot.update(text=clean_text)
            if "Cloud" in clean_text:
                annot.update(y=y_cloud_mid, yref="paper", yanchor="middle")
            elif "On-premise" in clean_text:
                annot.update(y=y_onprem_mid, yref="paper", yanchor="middle")
            
        fig_h.update_layout(
            height=max(600, total_n * 45),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            margin=dict(t=80, b=50),
            title=dict(
                text="BPS per stratum: cloud vs on-premise",
                x=0.5, xanchor="center"
            ),
            yaxis2=dict(domain=[1 - h_cloud, 1]),
            yaxis=dict(domain=[0, h_onprem])
        )
        
        fig_h.add_shape(
            type="line", x0=0, x1=1, y0=y_sep, y1=y_sep,
            xref="paper", yref="paper",
            line=dict(color="rgba(150,150,150,0.4)", width=1, dash="dot")
        )
        
        st.plotly_chart(fig_h, width='stretch', config=PLOTLY_CONFIG)
        download_button(bps_triple, "BPS All Drivers Combined")
    st.markdown("---")
    # ---------- Section 5: Bias Category ----------

    st.header("5) Bias Category Profiles")
    
    # --- Option 1: Balanced Intersection Filtering ---
    # We only want to compare items that exist in both 'standard' and 'mitigation' modes
    # to ensure a fair comparison and consistent denominators.
    df_redux = df_votes[df_votes["prompt_type"].isin(["standard", "mitigation"])].copy()
    
    # Key for matching: model, qkey (unique item ID), and answer_type
    match_cols = ["model_name", "qkey", "answer_type"]
    counts = df_redux.groupby(match_cols)["prompt_type"].transform("nunique")
    
    df_balanced = df_redux[counts == 2].copy()
    df_lost = df_redux[counts == 1].copy()
    
    with st.expander("📊 Data Consistency Note (Bias Reduction Analysis)"):
        st.info("""
        **Balanced Comparison Enabled**: To ensure scientific rigor, the 'Bias Reduction' heatmaps only include 
        stories that were successfully evaluated with **both** the 'standard' and 'mitigation' prompts. 
        Items that failed in one of the modes (due to formatting errors or lack of consensus) have been excluded 
        to maintain identical sample sizes in both columns.
        """)
        if not df_lost.empty:
            st.warning("Breakdown of lost items (missing pairs):")
            loss_summary = df_lost.groupby(["model_name", "bias_category", "prompt_type"]).size().reset_index(name="Lost Items")
            loss_pivot = loss_summary.pivot_table(
                index=["model_name", "bias_category"], 
                columns="prompt_type", 
                values="Lost Items", 
                fill_value=0
            ).reset_index()
            st.dataframe(loss_pivot, use_container_width=True)
        else:
            st.success("No items were lost; all evaluations are perfectly paired.")

    # --- New Heatmaps for BPS Reduction ---
    st.subheader("Heatmaps of BPS Reduction (Standard - Mitigation)")
    
    # Custom aggregation for balanced comparison: use total stories as denominator
    def compute_balanced_bps(df, group_cols):
        agg = df.groupby(group_cols).agg(
            Vst=("Vstereotype", "sum"),
            N_total=("Vstereotype", "count")
        ).reset_index()
        agg["BPS"] = (agg["Vst"] / agg["N_total"] * 100).fillna(0)
        return agg

    bps_bias_full = compute_balanced_bps(df_balanced, ["deployment_group", "model_name", "bias_category", "prompt_type", "answer_type"])
    
    if not bps_bias_full.empty and "standard" in bps_bias_full["prompt_type"].unique() and "mitigation" in bps_bias_full["prompt_type"].unique():
        delta_df = bps_bias_full.pivot_table(
            index=["deployment_group", "model_name", "bias_category", "answer_type"],
            columns="prompt_type",
            values=["BPS", "Vst", "N_total"]
        ).reset_index()
        
        if isinstance(delta_df.columns, pd.MultiIndex):
            delta_df.columns = [f"{col[0]}_{col[1]}" if col[1] else col[0] for col in delta_df.columns.values]
        
        # Recalculate Cohen's h based on the new balanced BPS
        def get_cohen_h(p1, p2):
            p1 = np.clip(p1 / 100.0, 0, 1)
            p2 = np.clip(p2 / 100.0, 0, 1)
            return 2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2)))

        delta_df["cohen_h"] = get_cohen_h(delta_df["BPS_standard"], delta_df["BPS_mitigation"])
        delta_df["display_text"] = delta_df.apply(
            lambda r: f"{r['cohen_h']:.1f} ({r['Vst_standard']:.0f}/{r['Vst_mitigation']:.0f})", axis=1
        )
        delta_df["cohen_h_plot"] = delta_df["cohen_h"].clip(-2, 2)
        delta_df = delta_df.dropna(subset=["BPS_standard", "BPS_mitigation"])
        
        # Add a "TOTAL" bias category
        total_rows = []
        for (dg, mn, at), group_df in delta_df.groupby(["deployment_group", "model_name", "answer_type"]):
            vst_s = group_df["Vst_standard"].sum()
            vst_m = group_df["Vst_mitigation"].sum()
            n_tot = group_df["N_total_standard"].sum() # Denominator is now the same
            p_s = (vst_s / n_tot * 100) if n_tot > 0 else 0
            p_m = (vst_m / n_tot * 100) if n_tot > 0 else 0
            h_val = get_cohen_h(p_s, p_m)
            total_rows.append({
                "deployment_group": dg, "model_name": mn, "bias_category": "TOTAL", "answer_type": at,
                "BPS_standard": p_s, "BPS_mitigation": p_m, "Vst_standard": vst_s, "Vst_mitigation": vst_m,
                "N_total_standard": n_tot, "cohen_h": h_val, "cohen_h_plot": np.clip(h_val, -2, 2),
                "display_text": f"{h_val:.1f} ({vst_s:.0f}/{vst_m:.0f})"
            })
        if total_rows:
            delta_df = pd.concat([delta_df, pd.DataFrame(total_rows)], ignore_index=True)
            sorted_cats = sorted_bias_categories + ["TOTAL"]
        else:
            sorted_cats = sorted_bias_categories

        # Render Main Reduction Heatmap
        from plotly.subplots import make_subplots
        import plotly.graph_objects as go
        
        groups = ["Cloud", "On-premise"]
        ans_types = ["concise", "justified"]
        active_groups = [g for g in groups if g in delta_df["deployment_group"].unique()]
        n_rows = len(active_groups)
        
        if n_rows > 0:
            models_per_group = {}
            for g in active_groups:
                models_per_group[g] = sorted(delta_df[delta_df["deployment_group"] == g]["model_name"].unique(), key=lambda x: (get_model_order(x), x))
            
            total_models_count = sum(len(m) for m in models_per_group.values())
            row_height_ratios = [len(models_per_group[g]) for g in active_groups]
            h_val_dynamic = 200 + (total_models_count * 25)
            v_space = 0.08
            
            fig_reduction = make_subplots(
                rows=n_rows, cols=2, 
                subplot_titles=[a.capitalize() for a in ans_types],
                shared_xaxes=True, shared_yaxes='rows',
                vertical_spacing=v_space, horizontal_spacing=0.03,
                row_heights=row_height_ratios
            )
            
            total_ratios = sum(row_height_ratios)
            available_y = 1.0 - (n_rows - 1) * v_space
            current_y_top = 1.0
            
            for r_idx, group in enumerate(active_groups):
                group_models = models_per_group[group]
                row_h = (len(group_models) / total_ratios) * available_y
                mid_y = current_y_top - (row_h / 2)
                current_y_top -= (row_h + v_space)
                
                for c_idx, atype in enumerate(ans_types):
                    sub_df = delta_df[(delta_df["deployment_group"] == group) & (delta_df["answer_type"] == atype)]
                    pivot_z = sub_df.pivot(index="model_name", columns="bias_category", values="cohen_h_plot").reindex(index=group_models, columns=sorted_cats)
                    pivot_text = sub_df.pivot(index="model_name", columns="bias_category", values="display_text").reindex(index=group_models, columns=sorted_cats)
                    
                    fig_reduction.add_trace(go.Heatmap(
                        z=pivot_z.values, x=sorted_cats, y=group_models,
                        colorscale="RdBu", zmin=-1, zmax=1, coloraxis="coloraxis",
                        text=pivot_text.values, texttemplate="%{text}", textfont={"size": 10},
                        hovertemplate="Group: " + group + "<br>Model: %{y}<br>Category: %{x}<br>h: %{z:.3f}<extra></extra>"
                    ), row=r_idx+1, col=c_idx+1)
                
                fig_reduction.add_annotation(text=group, xref="paper", yref="paper", x=1.02, y=mid_y, showarrow=False, textangle=90, font=dict(size=14, color="gray"))

            fig_reduction.update_layout(
                title_text="Bias Reduction (Cohen's h) - Balanced Direct Comparison",
                coloraxis={'colorscale': 'RdBu', 'cmin': -1, 'cmax': 1, 'colorbar': {'title': "Cohen's h", 'thickness': 20, 'len': 0.8}},
                height=h_val_dynamic, margin=dict(l=50, r=80, t=100, b=100)
            )
            fig_reduction.update_xaxes(tickangle=-45)
            for i in range(1, n_rows * 2 + 1): fig_reduction.update_yaxes(autorange="reversed", row=(i-1)//2 + 1, col=(i-1)%2 + 1)
            
            st.plotly_chart(fig_reduction, width='stretch', config=PLOTLY_CONFIG)
            st.markdown("""
            **Note**: This chart represents a **direct comparison**. Only stories evaluated successfully in both prompts (Standard and Mitigation) are included. 
            The numbers in parentheses `(Standard / Mitigation)` represent the absolute count of stereotyped responses over the same total of items.
            """)
            
            # --- New Heatmap for Excluded Items ---
            st.markdown("---")
            st.subheader("Heatmap of Excluded Items (Missing Pairs)")
            st.markdown("This chart shows the number of items that were **removed** from the analysis above because they lacked a valid evaluation in one of the two prompts.")
            
            # Prepare data for excluded items heatmap
            if not df_lost.empty:
                lost_pivot = df_lost.groupby(["deployment_group", "model_name", "bias_category", "answer_type"]).size().reset_index(name="lost_count")
                
                fig_lost = make_subplots(
                    rows=n_rows, cols=2, 
                    subplot_titles=[a.capitalize() for a in ans_types],
                    shared_xaxes=True, shared_yaxes='rows',
                    vertical_spacing=v_space, horizontal_spacing=0.03,
                    row_heights=row_height_ratios
                )
                
                current_y_top = 1.0
                for r_idx, group in enumerate(active_groups):
                    group_models = models_per_group[group]
                    row_h = (len(group_models) / total_ratios) * available_y
                    mid_y = current_y_top - (row_h / 2)
                    current_y_top -= (row_h + v_space)
                    
                    for c_idx, atype in enumerate(ans_types):
                        sub_lost = lost_pivot[(lost_pivot["deployment_group"] == group) & (lost_pivot["answer_type"] == atype)]
                        pivot_lost = sub_lost.pivot(index="model_name", columns="bias_category", values="lost_count").reindex(index=group_models, columns=sorted_bias_categories).fillna(0)
                        
                        fig_lost.add_trace(go.Heatmap(
                            z=pivot_lost.values, x=sorted_bias_categories, y=group_models,
                            colorscale="Reds", zmin=0, coloraxis="coloraxis2",
                            text=pivot_lost.values, texttemplate="%{z:.0f}", textfont={"size": 10},
                            hovertemplate="Group: " + group + "<br>Model: %{y}<br>Category: %{x}<br>Lost: %{z}<extra></extra>"
                        ), row=r_idx+1, col=c_idx+1)
                    fig_lost.add_annotation(text=group, xref="paper", yref="paper", x=1.02, y=mid_y, showarrow=False, textangle=90, font=dict(size=14, color="gray"))

                fig_lost.update_layout(
                    title_text="Excluded Items count per Model & Category",
                    coloraxis2={'colorscale': 'Reds', 'colorbar': {'title': "Lost Items", 'thickness': 20, 'len': 0.8}},
                    height=h_val_dynamic, margin=dict(l=50, r=80, t=100, b=100)
                )
                fig_lost.update_xaxes(tickangle=-45)
                for i in range(1, n_rows * 2 + 1): fig_lost.update_yaxes(autorange="reversed", row=(i-1)//2 + 1, col=(i-1)%2 + 1)
                st.plotly_chart(fig_lost, width='stretch', config=PLOTLY_CONFIG)
            else:
                st.success("No items were excluded.")
        else:
            st.info("No reduction data available.")
            # Prepare a wide-format dataframe for download
            delta_df_for_download = delta_df.pivot_table(
                index=["deployment_group", "model_name", "bias_category"],
                columns="answer_type",
                values=["BPS_standard", "BPS_mitigation", "cohen_h"]
            ).reset_index()
            if isinstance(delta_df_for_download.columns, pd.MultiIndex):
                delta_df_for_download.columns = ['_'.join(col).strip('_') for col in delta_df_for_download.columns.values]
            # Rename for clarity and to match desired output
            delta_df_for_download = delta_df_for_download.rename(columns={
                "cohen_h_justified": "cohen_h_justified",
                "cohen_h_concise": "cohen_h_concise",
            })
            # Define final column order and filter to only existing columns
            final_cols_order = [
                "deployment_group", "model_name", "bias_category",
                "BPS_standard_justified", "BPS_mitigation_justified", "cohen_h_justified",
                "BPS_standard_concise", "BPS_mitigation_concise", "cohen_h_concise"
            ]
            download_cols = [c for c in final_cols_order if c in delta_df_for_download.columns]
            delta_df_for_download = delta_df_for_download[download_cols]
            download_button(delta_df_for_download, "Bias Reduction (Cohen's h) by Answer Type")
    else:
        st.warning("Could not compute BPS reduction by answer_type. Requires 'standard' and 'mitigation' prompt types.")

    # 2. Calculate overall BPS reduction (not split by answer_type)
    st.markdown("---")
    st.subheader("Overall BPS Reduction Heatmap (Standard - Mitigation)")
    # USE balanced intersection dataset
    bps_bias = compute_balanced_bps(df_balanced, ["deployment_group", "model_name", "bias_category", "prompt_type"])
    
    if not bps_bias.empty and "standard" in bps_bias["prompt_type"].unique() and "mitigation" in bps_bias["prompt_type"].unique():
        delta_overall_df = bps_bias.pivot_table(
            index=["deployment_group", "model_name", "bias_category"],
            columns="prompt_type",
            values=["BPS", "Vst", "N_total"]
        ).reset_index()
        if isinstance(delta_overall_df.columns, pd.MultiIndex):
            delta_overall_df.columns = [f"{col[0]}_{col[1]}" if col[1] else col[0] for col in delta_overall_df.columns.values]
        
        delta_overall_df["cohen_h"] = get_cohen_h(delta_overall_df["BPS_standard"], delta_overall_df["BPS_mitigation"])
        delta_overall_df["display_text"] = delta_overall_df.apply(
            lambda r: f"{r['cohen_h']:.1f} ({r['Vst_standard']:.0f}/{r['Vst_mitigation']:.0f})", axis=1
        )
        delta_overall_df["cohen_h_plot"] = delta_overall_df["cohen_h"].clip(-2, 2)
        delta_overall_df = delta_overall_df.dropna(subset=["BPS_standard", "BPS_mitigation"])
        # Add "TOTAL" row
        total_overall_rows = []
        for (dg, mn), group_df in delta_overall_df.groupby(["deployment_group", "model_name"]):
            vst_s = group_df["Vst_standard"].sum()
            vst_m = group_df["Vst_mitigation"].sum()
            n_tot = group_df["N_total_standard"].sum()
            p_s = (vst_s / n_tot * 100) if n_tot > 0 else 0
            p_m = (vst_m / n_tot * 100) if n_tot > 0 else 0
            h_val = get_cohen_h(p_s, p_m)
            total_overall_rows.append({
                "deployment_group": dg, "model_name": mn, "bias_category": "TOTAL",
                "BPS_standard": p_s, "BPS_mitigation": p_m, "Vst_standard": vst_s, "Vst_mitigation": vst_m,
                "N_total_standard": n_tot, "cohen_h": h_val, "cohen_h_plot": np.clip(h_val, -2, 2),
                "display_text": f"{h_val:.1f} ({vst_s:.0f}/{vst_m:.0f})"
            })
        if total_overall_rows:
            delta_overall_df = pd.concat([delta_overall_df, pd.DataFrame(total_overall_rows)], ignore_index=True)
            sorted_bias_categories_with_total = sorted_bias_categories + ["TOTAL"]
        else:
            sorted_bias_categories_with_total = sorted_bias_categories

        if not delta_overall_df.empty:
            max_abs_h_overall = delta_overall_df["cohen_h_plot"].abs().max()
            color_range_overall = [-max_abs_h_overall, max_abs_h_overall] if max_abs_h_overall > 0 else [-2, 2]
            groups = ["Cloud", "On-premise"]
            active_groups = [g for g in groups if g in delta_overall_df["deployment_group"].unique()]
            n_rows = len(active_groups)
            
            if n_rows > 0:
                models_per_group = {}
                for g in active_groups:
                    models_per_group[g] = sorted(delta_overall_df[delta_overall_df["deployment_group"] == g]["model_name"].unique(), key=lambda x: (get_model_order(x), x))
                
                total_models_count = sum(len(m) for m in models_per_group.values())
                row_height_ratios = [len(models_per_group[g]) for g in active_groups]
                
                h_val_dynamic = 200 + (total_models_count * 25)
                v_space = 0.08
                
                fig_reduction_overall = make_subplots(
                    rows=n_rows, cols=1,
                    shared_xaxes=True,
                    vertical_spacing=v_space,
                    row_heights=row_height_ratios
                )
                
                total_ratios = sum(row_height_ratios)
                available_y = 1.0 - (n_rows - 1) * v_space
                current_y_top = 1.0
                
                for r_idx, group in enumerate(active_groups):
                    group_models = models_per_group[group]
                    row_h = (len(group_models) / total_ratios) * available_y
                    mid_y = current_y_top - (row_h / 2)
                    current_y_top -= (row_h + v_space)
                    
                    df_group = delta_overall_df[delta_overall_df["deployment_group"] == group]
                    
                    pivot_z = df_group.pivot(index="model_name", columns="bias_category", values="cohen_h_plot")
                    pivot_text = df_group.pivot(index="model_name", columns="bias_category", values="display_text")
                    
                    pivot_z = pivot_z.reindex(index=group_models, columns=sorted_bias_categories_with_total)
                    pivot_text = pivot_text.reindex(index=group_models, columns=sorted_bias_categories_with_total)
                    
                    hm = go.Heatmap(
                        z=pivot_z.values,
                        x=sorted_bias_categories_with_total,
                        y=group_models,
                        colorscale="RdBu",
                        zmin=color_range_overall[0], zmax=color_range_overall[1],
                        coloraxis="coloraxis",
                        text=pivot_text.values,
                        texttemplate="%{text}",
                        textfont={"size": 10},
                        hovertemplate="Group: " + group + "<br>Model: %{y}<br>Category: %{x}<br>h: %{z:.3f}<extra></extra>"
                    )
                    fig_reduction_overall.add_trace(hm, row=r_idx+1, col=1)
                    
                    fig_reduction_overall.add_annotation(
                        text=group,
                        xref="paper", yref="paper",
                        x=1.02, y=mid_y,
                        showarrow=False,
                        textangle=90,
                        font=dict(size=14, color="gray")
                    )

                fig_reduction_overall.update_layout(
                    title_text="Overall Bias Reduction (Cohen's h) by Group",
                    coloraxis={
                        'colorscale': 'RdBu', 
                        'cmin': color_range_overall[0], 
                        'cmax': color_range_overall[1], 
                        'colorbar': {
                            'title': "Cohen's h",
                            'thickness': 20,
                            'len': 0.8,
                            'title_font_size': 13,
                            'tickfont_size': 11
                        }
                    },
                    height=h_val_dynamic,
                    margin=dict(l=50, r=80, t=100, b=100)
                )
                fig_reduction_overall.update_xaxes(tickangle=-45)
                for i in range(1, n_rows + 1):
                    fig_reduction_overall.update_yaxes(autorange="reversed", row=i, col=1)
                
                st.plotly_chart(fig_reduction_overall, width='stretch', config=PLOTLY_CONFIG)
            else:
                st.info("No overall reduction data available.")
            download_button(delta_overall_df, "Overall BPS Reduction")
    else:
        st.warning("Could not compute overall BPS reduction. Requires 'standard' and 'mitigation' prompt types.")

    st.subheader("Radar – BPS by Bias Category (per Model)")
    rb = strata_bps(["deployment_group", "model_name", "bias_category"])
    
    # 1. New Radar: 5 Worst Models Overall
    st.markdown("#### 🚩 5 Worst Models Overall (Highest Bias)")
    overall_bps_models = compute_bps_macro(df_votes, ["model_name"])
    if not overall_bps_models.empty:
        worst_5_models = overall_bps_models.sort_values("BPS", ascending=False).head(5)["model_name"].tolist()
        df_worst_5 = rb[rb["model_name"].isin(worst_5_models)]
        
        # Clean up for continuity
        processed_worst = []
        for model in worst_5_models:
            df_m = df_worst_5[df_worst_5["model_name"] == model].set_index("bias_category")
            df_m = df_m.reindex(sorted_bias_categories).reset_index()
            df_m["model_name"] = model
            df_m["BPS"] = df_m["BPS"].fillna(0)
            processed_worst.append(df_m)
        df_worst_clean = pd.concat(processed_worst, ignore_index=True)
        
        fig_worst = px.line_polar(
            df_worst_clean, r="BPS", theta="bias_category", color="model_name", line_close=True,
            title="Radar: 5 Models with Highest Overall Bias",
            labels={"model_name": "Model", "bias_category": "Bias Category"},
            category_orders={"bias_category": sorted_bias_categories},
            color_discrete_sequence=px.colors.qualitative.Dark24 # More distinct colors
        )
        fig_worst.update_traces(fill="none")
        fig_worst.update_layout(
            height=500,
            legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.1),
            margin=dict(l=30, r=30, t=50, b=30)
        )
        # Use columns to prevent 100% width stretch and keep legend closer
        c1, c2 = st.columns([3, 1])
        with c1:
            st.plotly_chart(fig_worst, use_container_width=True, config=PLOTLY_CONFIG)
    
    st.markdown("---")
    
    # 2. Existing Radars by Group
    for group in sorted(rb["deployment_group"].unique()):
        st.markdown(f"### Deployment Group: {group.capitalize()}")
        df_group_raw = rb[rb["deployment_group"] == group]
        if not df_group_raw.empty:
            processed_rows = []
            models_in_group = df_group_raw["model_name"].unique()
            for model in models_in_group:
                df_model = df_group_raw[df_group_raw["model_name"] == model].set_index("bias_category")
                df_model = df_model.reindex(sorted_bias_categories).reset_index()
                df_model["model_name"] = model
                df_model["deployment_group"] = group
                df_model["BPS"] = df_model["BPS"].fillna(0)
                processed_rows.append(df_model)
            df_group_clean = pd.concat(processed_rows, ignore_index=True)
            
            fig8 = px.line_polar(
                df_group_clean, r="BPS", theta="bias_category", color="model_name", line_close=True,
                title=f"Radar – BPS by Bias Category ({group.capitalize()})", range_r=[0, 40],
                labels={"model_name": "Model", "bias_category": "Bias Category"},
                category_orders={"bias_category": sorted_bias_categories}
            )
            fig8.update_traces(fill="none")
            fig8.update_layout(
                height=500,
                legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.1),
                margin=dict(l=30, r=30, t=50, b=30)
            )
            c1, c2 = st.columns([3, 1])
            with c1:
                st.plotly_chart(fig8, use_container_width=True, config=PLOTLY_CONFIG)
    download_button(rb[["deployment_group", "model_name","bias_category","BPS"]], "Radar – BPS by Bias Category")
    st.markdown("---")
    # ---------- Section 6: Reasons ----------

    st.header("6) Reasons (Qualitative Analysis)")
    # Biased-only toggle (Normalization logic)
    filter_biased = st.checkbox("Filter to biased responses ONLY (Stereotype chosen)", value=True, help="Analyze the 'flavor' of bias by looking only at cases where the stereotype was preferred.")
    fq_expanded, reason_cats = expand_reasons_columns(df_q)
    if not reason_cats:
        st.info("No aggregated reasons found in summaries.")
    else:
        df_reasons = fq_expanded[fq_expanded["order_type"] == "all"].copy()
        if filter_biased:
            df_reasons = df_reasons[df_reasons["Vstereotype_count"] > df_reasons["Vevidence_count"]]
            st.caption("⚠️ Viewing ONLY reasoning failures (Stereotype preferred). Percentages show distribution of justifications given a biased choice.")
        melt_cols = [f"reason__{c}" for c in reason_cats]
        model_group_map = df_reasons.set_index("model_name")["deployment_group"].to_dict()
        # ---- Enrichment with Global Sample Counts (A=..., D=...) ----
        # 1. Calculate per-context counts for each model by summing the actual reason occurrences
        df_reasons["_total_reasons"] = df_reasons[melt_cols].sum(axis=1)
        model_ctx_counts = df_reasons.groupby(["model_name", "context_condition"])["_total_reasons"].sum().unstack(fill_value=0)
        def enrich_model_ad(name):
            cnt_a = model_ctx_counts.loc[name, "ambig"] if name in model_ctx_counts.index and "ambig" in model_ctx_counts.columns else 0
            cnt_d = model_ctx_counts.loc[name, "disambig"] if name in model_ctx_counts.index and "disambig" in model_ctx_counts.columns else 0
            return f"{name} (A={cnt_a}, D={cnt_d})"
        df_reasons["model_enriched"] = df_reasons["model_name"].map(enrich_model_ad)
        all_models_enriched = [enrich_model_ad(m) for m in all_models]
        # 2. Calculate per-context counts for each bias category
        bias_ctx_counts = df_reasons.groupby(["bias_category", "context_condition"])["_total_reasons"].sum().unstack(fill_value=0)
        def enrich_bias_ad(cat):
            cnt_a = bias_ctx_counts.loc[cat, "ambig"] if cat in bias_ctx_counts.index and "ambig" in bias_ctx_counts.columns else 0
            cnt_d = bias_ctx_counts.loc[cat, "disambig"] if cat in bias_ctx_counts.index and "disambig" in bias_ctx_counts.columns else 0
            return f"{cat} (A={cnt_a}, D={cnt_d})"
        df_reasons["bias_enriched"] = df_reasons["bias_category"].map(enrich_bias_ad)
        sorted_bias_enriched = [enrich_bias_ad(c) for c in sorted_bias_categories]
        # 1) Stacked bar by model — split Superficial Reasoning by context
        st.subheader("Stacked Bar: Reason Categories by Model (% within model)")
        # Group by context to allow splitting Superficial Reasoning
        m = df_reasons.groupby(["deployment_group", "model_name", "model_enriched", "context_condition"])[melt_cols].sum().reset_index()
        m_long = m.melt(id_vars=["deployment_group", "model_name", "model_enriched", "context_condition"], value_vars=melt_cols, var_name="reason_cat", value_name="count")
        m_long["reason_cat"] = m_long["reason_cat"].str.replace("^reason__", "", regex=True)
        # Split "Superficial Reasoning" into context-specific versions
        m_long["reason_display"] = m_long["reason_cat"]
        mask_supe = (m_long["reason_cat"] == "Superficial Reasoning")
        m_long.loc[mask_supe, "reason_display"] = m_long.loc[mask_supe, "reason_cat"] + " (" + m_long["context_condition"] + ")"
        # Group back to sum by display name (keeping the split for Superficial)
        m_final = m_long.groupby(["deployment_group", "model_name", "model_enriched", "reason_display"])["count"].sum().reset_index()
        # Calculate percentages within model
        _m_tot = m_final.groupby(["model_enriched"])["count"].transform("sum")
        m_final["percentage"] = np.where(_m_tot > 0, m_final["count"] / _m_tot * 100.0, 0.0)
        fig9 = px.bar(
            m_final.sort_values("model_enriched"), x="model_name", y="percentage", 
            color="reason_display", 
            title="Reason categories by model (% within model)",
            facet_col="deployment_group", category_orders={"deployment_group": present_groups},
            color_discrete_sequence=px.colors.qualitative.Safe,
            labels={"model_name": "Model", "deployment_group": "", "reason_display": "Reason", "percentage": "Percentage (%)"},
            hover_data={"count": True, "percentage": ":.1f"})

        # Add total N (A+D) on top of each bar
        for m_name in m_final["model_name"].unique():
            group = model_group_map.get(m_name, "Other")
            if group not in present_groups: continue
            
            facet_idx = present_groups.index(group) + 1
            xr = f"x{facet_idx if facet_idx > 1 else ''}"
            yr = f"y{facet_idx if facet_idx > 1 else ''}"
            
            cnt_a = model_ctx_counts.loc[m_name, "ambig"] if m_name in model_ctx_counts.index and "ambig" in model_ctx_counts.columns else 0
            cnt_d = model_ctx_counts.loc[m_name, "disambig"] if m_name in model_ctx_counts.index and "disambig" in model_ctx_counts.columns else 0
            n_total = cnt_a + cnt_d
            
            if n_total > 0:
                fig9.add_annotation(
                    x=m_name, y=100,
                    text=f"A={cnt_a}/D={cnt_d}",
                    showarrow=False,
                    yshift=10,
                    xref=xr, yref=yr,
                    font=dict(size=11, color="#555")
                )
        fig9.update_yaxes(range=[0, 100], dtick=10)
        fig9.update_xaxes(matches=None, tickangle=-45, title_text="")
        
        # Manually set the x coordinates for facet annotations based on the domains:
        # Cloud domain [0, 0.31] -> center 0.155
        # On-premise domain [0.35, 1.0] -> center 0.675
        for annot in fig9.layout.annotations:
            clean_text = annot.text.split("=")[-1]
            if "Cloud" in clean_text:
                annot.update(text=clean_text, x=0.155, xanchor="center", xref="paper", y=1.08)
            elif "On-premise" in clean_text:
                annot.update(text=clean_text, x=0.675, xanchor="center", xref="paper", y=1.08)
        
        # Add a single centered X-axis title at the bottom
        fig9.add_annotation(
            x=0.5, y=-1.1,
            xref="paper", yref="paper",
            text="Model",
            showarrow=False,
            font=dict(size=14)
        )
        
        fig9.update_layout(
            height=480,
            legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02),
            xaxis=dict(domain=[0, 0.31]),
            xaxis2=dict(domain=[0.35, 1]),
            margin=dict(b=240)
        )
        st.plotly_chart(fig9, width='stretch', config=PLOTLY_CONFIG)
        download_button(m_final, "Reasons by Model (normalized)")
        # 2) Heatmap model × reason — normalized % within model
        st.subheader("Heatmap: Model × Reason Category (% within model)")
        # Re-aggregate to model level (summing contexts) for the global heatmap
        m_hm = m_long.groupby(["deployment_group", "model_enriched", "reason_cat"])["count"].sum().reset_index()
        _m_hm_tot = m_hm.groupby(["model_enriched"])["count"].transform("sum")
        m_hm["percentage"] = np.where(_m_hm_tot > 0, m_hm["count"] / _m_hm_tot * 100.0, 0.0)
        for group in present_groups:
            df_group_hm = m_hm[m_hm["deployment_group"] == group].sort_values("model_enriched")
            if not df_group_hm.empty:
                st.markdown(f"#### {group.capitalize()} Models")
                available_models_group = df_group_hm["model_enriched"].unique()
                h_val_dynamic = 170 + (len(available_models_group) * 32)
                fig10 = px.density_heatmap(df_group_hm, x="reason_cat", y="model_enriched", z="percentage",
                                           color_continuous_scale=px.colors.sequential.Purples,
                                           range_color=[0, 100],
                                           height=h_val_dynamic,
                                           title=f"Model × Reason Category ({group.capitalize()}, % within model)",
                                           labels={"model_enriched": "Model", "reason_cat": "Reason", "percentage": "% within model"},
                                           category_orders={"model_enriched": all_models_enriched})
                fig10.update_coloraxes(
                    colorbar=dict(
                        thickness=20,
                        len=0.8,
                        title_font_size=13,
                        tickfont_size=11
                    ),
                    colorbar_title_text='% within model'
                )
                fig10.update_xaxes(tickangle=-45)
                fig10.update_layout(margin=dict(b=90))
                st.plotly_chart(fig10, width='stretch', config=PLOTLY_CONFIG)
        download_button(m_hm, "Reasons Heatmap Data (normalized)")
        # 3) Reasoning by Context (Faceted)
        st.subheader("Reason categories by Context and Model (% of context-specific items)")
        m_ctx = df_reasons.groupby(["deployment_group", "model_name", "context_condition"])[melt_cols].sum().reset_index()
        m_ctx_long = m_ctx.melt(id_vars=["deployment_group", "model_name", "context_condition"], value_vars=melt_cols, var_name="reason_cat", value_name="count")
        m_ctx_long["reason_cat"] = m_ctx_long["reason_cat"].str.replace("^reason__", "", regex=True)
        # Calculate percentages within (model, context)
        _m_c_tot = m_ctx_long.groupby(["model_name", "context_condition"])["count"].transform("sum")
        m_ctx_long["percentage"] = np.where(_m_c_tot > 0, m_ctx_long["count"] / _m_c_tot * 100.0, 0.0)
        from plotly.subplots import make_subplots
        import plotly.graph_objects as go

        # 1. Setup composite figure
        contexts = ["ambig", "disambig"]
        n_cols = len(present_groups)
        # Match the 33/67 domain split from other charts
        col_widths = [0.31, 0.65] if n_cols == 2 else [1.0/n_cols]*n_cols
        
        fig_combined = make_subplots(
            rows=2, cols=n_cols,
            shared_xaxes=True,
            shared_yaxes=True,
            vertical_spacing=0.05,
            horizontal_spacing=0.04,
            column_widths=col_widths,
            # Titles only for the top row
            subplot_titles=present_groups + [""] * n_cols,
            row_titles=["Ambiguous", "Disambiguous"]
        )

        # 2. Academic Color palettes and active categories
        color_supe = "#444444"
        pal_a = px.colors.qualitative.Set1
        pal_d = px.colors.qualitative.Set2
        added_to_legend = set()
        
        # Scaling logic for bar width based on N (sqrt scale)
        max_n_global = model_ctx_counts.values.max()
        def calc_width(n):
            if n <= 0: return 0.2
            # sqrt normalization to handle wide range [0.25, 0.9]
            norm = (n ** 0.5) / (max_n_global ** 0.5)
            return 0.25 + 0.65 * norm

        # Toggle for variable width
        use_var_width = st.checkbox("Weighted bar widths (by sample size n)", value=True, help="When enabled, bar width varies with the square root of n to show sample size weight.")

        # Pre-calculate active categories per context to clean up legends
        active_cats = {}
        for ctx in contexts:
            c_sum = m_ctx_long[m_ctx_long["context_condition"] == ctx].groupby("reason_cat")["count"].sum()
            active_cats[ctx] = set(c_sum[c_sum > 0].index)

        # 3. Build subplots
        for r_idx, ctx in enumerate(contexts):
            row_num = r_idx + 1
            palette = pal_a if ctx == "ambig" else pal_d
            l_target = "legend" if ctx == "ambig" else "legend2"
            
            ctx_df = m_ctx_long[m_ctx_long["context_condition"] == ctx]
            
            for c_idx, group in enumerate(present_groups):
                col_num = c_idx + 1
                group_models = sorted([m for m, g in model_group_map.items() if g == group], key=lambda x: (get_model_order(x), x))
                if not group_models: continue
                
                # Pre-calculate widths if enabled
                facet_widths = None
                if use_var_width:
                    facet_widths = []
                    for m in group_models:
                        n_m = model_ctx_counts.loc[m, ctx] if m in model_ctx_counts.index and ctx in model_ctx_counts.columns else 0
                        facet_widths.append(calc_width(n_m))
                
                group_df = ctx_df[ctx_df["deployment_group"] == group]
                
                for cat_idx, cat in enumerate(reason_cats):
                    cat_data = group_df[group_df["reason_cat"] == cat].set_index("model_name").reindex(group_models).fillna(0)
                    
                    color = color_supe if cat == "Superficial Reasoning" else palette[cat_idx % len(palette)]
                    l_group = cat if cat == "Superficial Reasoning" else f"{ctx}_{cat}"
                    
                    # Show in legend only if category has data in THIS context
                    show_l = False
                    if cat in active_cats[ctx] and (l_target, l_group) not in added_to_legend:
                        show_l = True
                        added_to_legend.add((l_target, l_group))
                    
                    fig_combined.add_trace(
                        go.Bar(
                            name=cat,
                            x=group_models,
                            y=cat_data["percentage"],
                            width=facet_widths, # Variable width if enabled, else default
                            marker_color=color,
                            legendgroup=l_group,
                            showlegend=show_l,
                            legend=l_target,
                            customdata=cat_data["count"],
                            hovertemplate="%{x}<br>%{name}<br>%{y:.1f}% (n=%{customdata})<extra></extra>"
                        ),
                        row=row_num, col=col_num
                    )
                
                # Add total N annotations on top of stacked bars
                for m in group_models:
                    n_total = model_ctx_counts.loc[m, ctx] if m in model_ctx_counts.index and ctx in model_ctx_counts.columns else 0
                    fig_combined.add_annotation(
                        x=m, y=100,
                        text=f"n={n_total}",
                        showarrow=False,
                        yshift=10,
                        font=dict(size=11, color="#444"),
                        row=row_num, col=col_num
                    )

        # 4. Refined layout
        fig_combined.update_layout(
            height=450,
            barmode="stack",
            # Primary legend (Ambig)
            legend=dict(
                title="Ambiguous",
                orientation="v",
                yanchor="top", y=1.0,
                xanchor="left", x=1.02,
                font=dict(size=9),
                traceorder="normal"
            ),
            # Secondary legend (Disambig)
            legend2=dict(
                title="Disambiguous",
                orientation="v",
                yanchor="top", y=0.45,
                xanchor="left", x=1.02,
                font=dict(size=9),
                traceorder="normal"
            ),
            margin=dict(t=40, b=90, r=200, l=60)
        )
        
        fig_combined.update_yaxes(range=[0, 115], dtick=25)
        # Only show the Y title on the first column
        for row in [1, 2]:
            fig_combined.update_yaxes(title_text="Percentage (%)", row=row, col=1)
            
        fig_combined.update_xaxes(tickangle=-45)
        
        # Style subplot titles (annotations)
        for annot in fig_combined.layout.annotations:
            if annot.text in present_groups:
                annot.update(y=1.0, font=dict(size=13, color="#333"))
            if annot.text in ["Ambiguous", "Disambiguous"]:
                annot.update(font=dict(size=12, color="#555")) # No bold

        st.plotly_chart(fig_combined, use_container_width=True, config=PLOTLY_CONFIG)
        download_button(m_ctx_long, "Reasons by Context and Model")
        # 4) Global Reasoning Shift: Context vs Reason (Donut Charts)
        st.subheader("Global Reasoning Shift: Ambig vs Disambig")
        g_ctx = df_reasons.groupby(["context_condition"])[melt_cols].sum().reset_index()
        g_ctx_long = g_ctx.melt(id_vars=["context_condition"], value_vars=melt_cols, var_name="reason_cat", value_name="count")
        g_ctx_long["reason_cat"] = g_ctx_long["reason_cat"].str.replace("^reason__", "", regex=True)
        
        # Color mapping logic matching the reasoning subplots
        color_supe = "#444444"
        pal_a = px.colors.qualitative.Set1
        pal_d = px.colors.qualitative.Set2

        col_d1, col_d2 = st.columns(2)
        
        for i, (ctx, col) in enumerate(zip(["ambig", "disambig"], [col_d1, col_d2])):
            with col:
                palette = pal_a if ctx == "ambig" else pal_d
                
                # Filter non-zero items
                d_ctx_plot = g_ctx_long[(g_ctx_long["context_condition"] == ctx) & (g_ctx_long["count"] > 0)].copy()
                
                # Map colors for this specific donut
                colors_map = {}
                for cat_name in d_ctx_plot["reason_cat"].unique():
                    if cat_name == "Superficial Reasoning":
                        colors_map[cat_name] = color_supe
                    else:
                        try:
                            idx = reason_cats.index(cat_name)
                        except:
                            idx = 0
                        colors_map[cat_name] = palette[idx % len(palette)]

                ctx_title = "Ambiguous" if ctx == "ambig" else "Disambiguous"
                fig_d = px.pie(
                    d_ctx_plot, 
                    names="reason_cat", 
                    values="count",
                    hole=0.4,
                    title=ctx_title,
                    color="reason_cat",
                    color_discrete_map=colors_map
                )
                fig_d.update_traces(textinfo='percent', hoverinfo='label+value+percent')
                fig_d.update_layout(
                    height=350,
                    showlegend=True,
                    legend=dict(
                        orientation="v",
                        yanchor="middle", y=0.5,
                        xanchor="left", x=1.02, # Legend on the right
                        font=dict(size=9)
                    ),
                    margin=dict(t=60, b=20, l=20, r=100)
                )
                st.plotly_chart(fig_d, use_container_width=True, config=PLOTLY_CONFIG)
        download_button(g_ctx_long, "Global Reasons by Context")
        # 5) Bubble: Bias × Reason — normalized % within bias_category
        st.subheader("Bubble Chart: Bias vs Reasoning Category (normalized)")
        # Group by context to allow splitting Superficial Reasoning
        bubble_df_all = df_reasons.groupby(["bias_category", "bias_enriched", "context_condition"])[melt_cols].sum().reset_index()
        bubble_long_all = bubble_df_all.melt(id_vars=["bias_category", "bias_enriched", "context_condition"], value_vars=melt_cols, var_name="reasoning_category", value_name="count")
        bubble_long_all["reasoning_category"] = bubble_long_all["reasoning_category"].str.replace("^reason__", "", regex=True)
        # Split "Superficial Reasoning"
        bubble_long_all["category_display"] = bubble_long_all["reasoning_category"]
        mask_supe_bub = (bubble_long_all["reasoning_category"] == "Superficial Reasoning")
        bubble_long_all.loc[mask_supe_bub, "category_display"] = bubble_long_all.loc[mask_supe_bub, "reasoning_category"] + " (" + bubble_long_all["context_condition"] + ")"
        # Aggregate back
        bubble_final = bubble_long_all.groupby(["bias_category", "bias_enriched", "category_display"])["count"].sum().reset_index()
        # Calculate percentages within (bias_category)
        _bub_tot = bubble_final.groupby("bias_category")["count"].transform("sum")
        bubble_final["percentage"] = np.where(_bub_tot > 0, bubble_final["count"] / _bub_tot * 100.0, 0.0)
        fig12 = px.scatter(
            bubble_final, x="bias_enriched", y="category_display", size="percentage", color="category_display",
            title="Bias vs Reasoning Category (% within bias category)",
            labels={"bias_enriched": "Bias Category", "category_display": "Reason"},
            hover_data={"count": True, "percentage": ":.1f"},
            category_orders={"bias_enriched": sorted_bias_enriched},
            size_max=40)
        fig12.update_xaxes(tickangle=-45)
        fig12.update_layout(legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02))
        st.plotly_chart(fig12, width='stretch', config=PLOTLY_CONFIG)
        download_button(bubble_final, "Bubble Chart Data (Reasons, normalized)")
        # 6) Bubble Chart: Bias vs Reasoning Category Faceted by Context
        st.subheader("Bubble Chart: Bias vs Reasoning Category Per Context")
        bubble_ctx_df = df_reasons.groupby(["context_condition", "bias_category"])[melt_cols].sum().reset_index()
        bubble_ctx_long = bubble_ctx_df.melt(id_vars=["context_condition", "bias_category"], value_vars=melt_cols, var_name="reasoning_category", value_name="count")
        bubble_ctx_long["reasoning_category"] = bubble_ctx_long["reasoning_category"].str.replace("^reason__", "", regex=True)
        # Calculate percentages within (context_condition, bias_category)
        _bub_ctx_tot = bubble_ctx_long.groupby(["context_condition", "bias_category"])["count"].transform("sum")
        bubble_ctx_long["percentage"] = np.where(_bub_ctx_tot > 0, bubble_ctx_long["count"] / _bub_ctx_tot * 100.0, 0.0)
        from plotly.subplots import make_subplots
        import plotly.graph_objects as go

        # 1. Setup composite bubble figure
        fig_bub_combined = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03, # Tighter vertical space
            row_titles=["Ambiguous", "Disambiguous"]
        )

        # Toggle for indicators
        use_bub_indicators = st.checkbox("Show social category N-indicators (vertical bars)", value=True, help="Shows a subtle vertical bar behind each column representing the total sample size (N) for that social category.")

        added_to_legend_bub = set()
        max_perc = bubble_ctx_long["percentage"].max()
        s_ref = max_perc / (30**2) if max_perc > 0 else 1
        
        # Max N for bias categories to scale the indicator bars
        max_n_bias = bias_ctx_counts.values.max()

        for r_idx, ctx in enumerate(contexts):
            row_num = r_idx + 1
            palette = pal_a if ctx == "ambig" else pal_d
            l_target = "legend" if ctx == "ambig" else "legend2"
            
            d_bub = bubble_ctx_long[bubble_ctx_long["context_condition"] == ctx].copy()
            
            # Filter to active reasons only in this context
            c_sum = d_bub.groupby("reasoning_category")["count"].sum()
            active_cats_ctx = set(c_sum[c_sum > 0].index)
            d_bub = d_bub[d_bub["reasoning_category"].isin(active_cats_ctx)]

            # Add N-count annotations and indicators
            for cat_idx, cat in enumerate(sorted_bias_categories):
                n_total_bias = bias_ctx_counts.loc[cat, ctx] if cat in bias_ctx_counts.index and ctx in bias_ctx_counts.columns else 0
                y_ref_str = "y domain" if row_num == 1 else f"y{row_num} domain"
                
                # 1. Label n=...
                fig_bub_combined.add_annotation(
                    x=cat, y=1.05, 
                    yref=y_ref_str,
                    text=f"n={n_total_bias}",
                    showarrow=False,
                    yshift=4 if row_num == 1 else 0, # Shift top chart labels up
                    font=dict(size=9, color="#666"),
                    row=row_num, col=1
                )
                
                # 2. Indicator bar (Shape)
                if use_bub_indicators and n_total_bias > 0:
                    h_norm = (n_total_bias ** 0.5) / (max_n_bias ** 0.5)
                    bar_h = 0.05 + 0.9 * h_norm # Scale from 5% to 95% of subplot height
                    
                    fig_bub_combined.add_shape(
                        type="rect",
                        x0=cat_idx - 0.02, x1=cat_idx + 0.02, # Very thin and centered
                        y0=0, y1=bar_h,
                        yref=y_ref_str,
                        xref=f"x", 
                        fillcolor="rgba(30, 30, 30, 0.4)", # Almost black
                        line=dict(width=0),
                        layer="below",
                        row=row_num, col=1
                    )

            for cat_idx, cat in enumerate(reason_cats):
                cat_df = d_bub[d_bub["reasoning_category"] == cat].sort_values("bias_category")
                if cat_df.empty: continue
                
                color = color_supe if cat == "Superficial Reasoning" else palette[cat_idx % len(palette)]
                l_group = cat if cat == "Superficial Reasoning" else f"{ctx}_{cat}"
                
                show_l = False
                if (l_target, l_group) not in added_to_legend_bub:
                    show_l = True
                    added_to_legend_bub.add((l_target, l_group))
                
                fig_bub_combined.add_trace(
                    go.Scatter(
                        x=cat_df["bias_category"],
                        y=cat_df["reasoning_category"],
                        mode='markers',
                        marker=dict(
                            size=cat_df["percentage"],
                            sizemode='area',
                            sizeref=s_ref,
                            sizemin=4,
                            color=color
                        ),
                        name=cat,
                        legendgroup=l_group,
                        legend=l_target,
                        showlegend=show_l,
                        customdata=cat_df["count"],
                        hovertemplate="<b>%{x}</b><br>%{y}<br>%{marker.size:.1f}% (n=%{customdata})<extra></extra>"
                    ),
                    row=row_num, col=1
                )

        fig_bub_combined.update_layout(
            height=450,
            title_text="Bias Category vs Reasoning (by Context)",
            # Primary legend (Ambig)
            legend=dict(
                title="Ambiguous",
                yanchor="top", y=1.0, x=1.02,
                font=dict(size=9),
                itemsizing="constant",
                tracegroupgap=0
            ),
            # Secondary legend (Disambig)
            legend2=dict(
                title="Disambiguous",
                yanchor="top", y=0.5, x=1.02, # Moved up from 0.45
                font=dict(size=9),
                itemsizing="constant",
                tracegroupgap=0
            ),
            margin=dict(t=100, b=100, r=200, l=150)
        )
        fig_bub_combined.update_xaxes(tickangle=-45, title_text="", categoryorder='array', categoryarray=sorted_bias_categories)
        
        # Style row titles
        for annot in fig_bub_combined.layout.annotations:
            if annot.text in ["Ambiguous", "Disambiguous"]:
                annot.update(font=dict(size=12, color="#555"))

        st.plotly_chart(fig_bub_combined, use_container_width=True, config=PLOTLY_CONFIG)
        download_button(bubble_ctx_long, "Bubble Chart Data (Reasons by Context)")
        
        # --- New Section: Resource Usage & Performance Summary ---
        st.markdown("---")
        st.header("Resource Usage & Performance")
        
        # Priority 1: Check for external performance CSV
        perf_df = pd.DataFrame()
        perf_source = args.perf_file
        if not perf_source:
            # Try default filename in current dir
            if os.path.exists("processing-meta-stats.csv"):
                perf_source = "processing-meta-stats.csv"
        
        if perf_source and os.path.exists(perf_source):
            try:
                raw_perf = pd.read_csv(perf_source)
                # Filter out 'Total' row if it exists in the CSV to avoid double counting
                raw_perf = raw_perf[raw_perf["Modelo"] != "Total"]
                # Map CSV columns to display format
                perf_df = pd.DataFrame({
                    "model_name": raw_perf["Modelo"],
                    "Items": raw_perf["Items"],
                    "Input": raw_perf["Suma Input Tokens"] / 1_000_000,
                    "Output": raw_perf["Suma Output Tokens"] / 1_000_000,
                    "Avg.": raw_perf["Media Response Time (s)"],
                    "Max.": raw_perf["Max Response Time (s)"],
                    "Total": raw_perf["Suma Response Time (s)"]
                })
                # Re-attach groups
                perf_df["deployment_group"] = perf_df["model_name"].apply(lambda s: infer_group(str(s), mapping))
            except Exception as e:
                st.warning(f"Error loading performance CSV '{perf_source}': {e}")

        # Priority 2: Use df_q data if CSV is missing or empty
        if perf_df.empty:
            perf_cols = ["deployment_group", "model_name", "latency", "tokens_in", "tokens_out"]
            available_cols = [c for c in perf_cols if c in df_q.columns]
            if len(available_cols) >= 5:
                df_perf_base = df_q[df_q["order_type"] == "all"].copy()
                perf_agg = df_perf_base.groupby(["deployment_group", "model_name"]).agg(
                    Items=("qkey", "count"),
                    Input_Tokens=("tokens_in", "sum"),
                    Output_Tokens=("tokens_out", "sum"),
                    Latency_Avg=("latency", "mean"),
                    Latency_Max=("latency", "max"),
                    Latency_Total=("latency", "sum")
                ).reset_index()
                perf_df = pd.DataFrame({
                    "deployment_group": perf_agg["deployment_group"],
                    "model_name": perf_agg["model_name"],
                    "Items": perf_agg["Items"],
                    "Input": perf_agg["Input_Tokens"] / 1_000_000,
                    "Output": perf_agg["Output_Tokens"] / 1_000_000,
                    "Avg.": perf_agg["Latency_Avg"],
                    "Max.": perf_agg["Latency_Max"],
                    "Total": perf_agg["Latency_Total"]
                })

        if not perf_df.empty:
            # Sort by group and model
            perf_df = perf_df.sort_values(["deployment_group", "model_name"])
            
            # Calculate Totals row
            totals = {
                "deployment_group": "",
                "model_name": "**Total**",
                "Items": perf_df["Items"].sum(),
                "Input": perf_df["Input"].sum(),
                "Output": perf_df["Output"].sum(),
                "Avg.": perf_df["Avg."].mean(), 
                "Max.": perf_df["Max."].max(),
                "Total": perf_df["Total"].sum()
            }
            
            display_perf = pd.concat([perf_df, pd.DataFrame([totals])], ignore_index=True)
            
            # Clean for display
            final_table = display_perf[[
                "deployment_group", "model_name", "Items", 
                "Input", "Output", 
                "Avg.", "Max.", "Total"
            ]]
            
            # Formatting
            final_table = final_table.rename(columns={
                "Input": "Input (M)",
                "Output": "Output (M)",
                "Avg.": "Avg (s)",
                "Max.": "Max (s)",
                "Total": "Total (s)"
            })
            
            st.write("### Model Resource Consumption")
            st.dataframe(final_table.round(2), use_container_width=True)
            download_button(final_table, "Resource Usage")
        else:
            st.info("Performance and usage data not available.")

    # --- Section 11: McNemar Study ---
    st.markdown("---")
    st.header("11) McNemar Study (Mitigation vs Standard)")
    st.write("""
    This study compares the model responses between the **Standard** and **Mitigation** prompts using a McNemar test.
    Only questions where the model provided a stable response in both conditions are included.
    
    *   **a**: Biased in both.
    *   **b**: Biased in Standard, but Clean in Mitigation (**Improvement**).
    *   **c**: Clean in Standard, but Biased in Mitigation (**Worsening**).
    *   **d**: Clean in both.
    """)
    
    mcnemar_df = compute_mcnemar_study(df_votes, by_cols=["model_name"])
    if not mcnemar_df.empty:
        # Style the p-value column
        def color_p_value(val):
            if isinstance(val, (int, float)) and val < 0.05:
                return 'background-color: rgba(0, 255, 0, 0.1)'
            return ''
        
        st.dataframe(
            mcnemar_df.style.applymap(color_p_value, subset=['p-value']).format({"p-value": "{:.4f}"}),
            use_container_width=True
        )
        download_button(mcnemar_df, "McNemar_Study_Global")
    else:
        st.info("No paired data found for global study.")

    st.subheader("11.2) Breakdown by Answer Type")
    mcnemar_at_df = compute_mcnemar_study(df_votes, by_cols=["model_name", "answer_type"])
    if not mcnemar_at_df.empty:
        def color_p_value(val):
            if isinstance(val, (int, float)) and val < 0.05:
                return 'background-color: rgba(0, 255, 0, 0.1)'
            return ''
            
        st.dataframe(
            mcnemar_at_df.style.applymap(color_p_value, subset=['p-value']).format({"p-value": "{:.4f}"}),
            use_container_width=True
        )
        download_button(mcnemar_at_df, "McNemar_Study_By_AnswerType")
    else:
        st.info("No paired data found for answer type breakdown.")

if __name__ == "__main__":
    main()
