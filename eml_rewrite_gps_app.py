import json
import math
from pathlib import Path
from typing import Dict

import pandas as pd
import streamlit as st

from eml_rewrite_gps import run_gps_analysis, run_gps_auto_rewrite, save_auto_rewrite_outputs, write_csv
from eml_rewrite_gps_geometry import run_gps_geometry_analysis
from eml_rewrite_gps_logsign_geometry import run_gps_logsign_geometry_analysis, save_logsign_outputs
from eml_rewrite_gps_lookahead import run_gps_lookahead_analysis


UI_OUT_DIR = Path("phase3_outputs") / "rewrite_gps_ui_demo"
UI_JSON = UI_OUT_DIR / "gps_ui_last_output.json"
UI_MD = UI_OUT_DIR / "gps_ui_last_output.md"
UI_CSV = UI_OUT_DIR / "gps_ui_candidate_rankings.csv"
UI_README = UI_OUT_DIR / "EML_REWRITE_GPS_UI_README.md"

LOOK_UI_OUT_DIR = Path("phase3_outputs") / "rewrite_gps_lookahead_ui_demo"
LOOK_UI_JSON = LOOK_UI_OUT_DIR / "lookahead_ui_last_output.json"
LOOK_UI_CSV = LOOK_UI_OUT_DIR / "lookahead_ui_candidate_rankings.csv"
LOOK_UI_README = LOOK_UI_OUT_DIR / "EML_REWRITE_GPS_LOOKAHEAD_UI_README.md"
AUTO_UI_OUT_DIR = Path("phase3_outputs") / "rewrite_gps_auto_rewrite"

SAFE_GEOMETRY_EXPLANATION = (
    "This recommendation uses the validated safe geometry ranking lens: basin margin improvement plus "
    "distance-to-H. It favors moves that improve basin position while staying close to the H target region."
)

RISK_PROFILES = [
    "aggressive_H",
    "balanced",
    "conservative",
    "short_horizon",
    "long_horizon",
    "fastest_terminal",
]


def parse_lines(text: str):
    out = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if "=>" in s:
            parts = [p.strip() for p in s.split("=>") if p.strip()]
            out.extend(parts)
        else:
            out.append(s)
    return out


def color_for_tier(tier: str):
    if tier in {"hard", "likely"}:
        return "#2e7d32"
    if tier in {"soft", "emerging"}:
        return "#b28704"
    return "#b23b3b"


def color_for_risk(risk: float):
    if risk <= 0.35:
        return "#2e7d32"
    if risk <= 0.60:
        return "#b28704"
    return "#b23b3b"


def to_float(x):
    try:
        return float(x)
    except Exception:
        return 0.0


def card(label: str, value: str, color: str):
    st.markdown(
        f"""
<div style="padding:10px 12px; border:1px solid #DDD; border-radius:8px; margin-bottom:8px;">
  <div style="font-size:0.85rem; color:#666;">{label}</div>
  <div style="font-size:1.1rem; font-weight:600; color:{color};">{value}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def layered_explanation_from_row(row: pd.Series) -> Dict[str, str]:
    local = str(row.get("local_move_effect", "")).strip()
    traj = str(row.get("short_horizon_trajectory_effect", "")).strip()
    term = str(row.get("terminal_forecast", "")).strip()
    caveat = str(row.get("explanation_caveat", "")).strip()
    scope = str(row.get("explanation_scope", "")).strip()

    if not local:
        local_bits = []
        if to_float(row.get("delta_denominator_log_obstruction", 0.0)) < 0:
            local_bits.append("This candidate reduces denominator-log obstruction.")
        if to_float(row.get("delta_exp_log_tower_count", 0.0)) > 0:
            local_bits.append("This candidate preserves Exp-Log tower structure.")
        if to_float(row.get("delta_branch_symmetry", 0.0)) > 0:
            local_bits.append("This candidate increases branch symmetry.")
        if to_float(row.get("delta_branch_imbalance", 0.0)) > 0:
            local_bits.append("This candidate increases branch imbalance.")
        local = " ".join(local_bits) if local_bits else "This candidate changes local morphology with mixed effects."

    if not traj:
        if "h3_completion_trajectory" in row and "h3_failure_trajectory" in row:
            if to_float(row.get("h3_completion_trajectory", 0.0)) > 0.55 and to_float(row.get("h3_failure_trajectory", 1.0)) < 0.45:
                traj = "Over 3-step lookahead, visibility improves and failed-H risk declines."
            elif to_float(row.get("h3_failure_trajectory", 0.0)) >= 0.50:
                traj = "Obstruction persists through lookahead."
            else:
                traj = "This appears to be a delayed-cleanup path."
        else:
            traj = "Short-horizon trajectory evidence is mixed in current-only mode."

    if not term:
        if to_float(row.get("true_H_likelihood", 0.0)) >= 0.60 and to_float(row.get("Other_failed_H_risk", 1.0)) <= 0.35:
            term = "Associated with higher true_H outcomes in held-out fork validation."
        elif to_float(row.get("Other_failed_H_risk", 0.0)) >= 0.50:
            term = "Still carries high Other_failed_H risk."
        else:
            term = "Terminal outcome remains uncertain."

    if not caveat:
        caveat = "Local improvement does not guarantee terminal completion. This is empirical steering guidance, not a theorem."

    if not scope:
        # V6.1 scoped default: prioritize trajectory when lookahead signals are present.
        if ("h3_completion_trajectory" in row) or ("h3_failure_trajectory" in row):
            scope = "trajectory"
        elif "terminal" in term.lower():
            scope = "terminal forecast"
        else:
            scope = "local"

    return {
        "local_move_effect": local,
        "short_horizon_trajectory_effect": traj,
        "terminal_forecast": term,
        "explanation_caveat": caveat,
        "explanation_scope": scope,
    }


def write_ui_readme(enable_lookahead: bool = False):
    out_dir = LOOK_UI_OUT_DIR if enable_lookahead else UI_OUT_DIR
    out_readme = LOOK_UI_README if enable_lookahead else UI_README
    out_json = LOOK_UI_JSON if enable_lookahead else UI_JSON
    out_csv = LOOK_UI_CSV if enable_lookahead else UI_CSV
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    lines.append("# EML Rewrite GPS UI")
    lines.append("")
    lines.append("Lightweight Streamlit wrapper for `eml_rewrite_gps.py`.")
    lines.append("")
    lines.append("## Run")
    lines.append("```bash")
    lines.append("streamlit run eml_rewrite_gps_app.py")
    lines.append("```")
    lines.append("")
    lines.append("## What the UI does")
    lines.append("- Collects expression / candidates / chain prefix")
    lines.append("- Calls `run_gps_analysis(...)` from `eml_rewrite_gps.py`")
    lines.append("- Optional advanced 3-step lookahead ranking via `eml_rewrite_gps_lookahead.py`")
    lines.append("- Auto-rewrite mode to step through legal rewrites with GPS ranking")
    lines.append("- Optional experimental geometry layer via `eml_rewrite_gps_geometry.py`")
    lines.append("- Optional log-sign geometry layer via `eml_rewrite_gps_logsign_geometry.py`")
    lines.append("- Includes validated safe compact move-ranking mode (`safe_geometry`) using basin margin and distance-to-H")
    lines.append("- Displays morphology, forecast, H-vs-failed-H, steering recommendation, and candidate ranking")
    lines.append("- Exports JSON/Markdown/CSV outputs")
    lines.append("")
    lines.append("## Ranking modes")
    lines.append("- `current`")
    lines.append("- `lookahead3`")
    lines.append("- `graph`")
    lines.append("- `safe_geometry`")
    lines.append("- `combined`")
    lines.append("")
    lines.append(f"Safe geometry explanation: {SAFE_GEOMETRY_EXPLANATION}")
    lines.append(
        "Validation note: Validated in move-ranking lens-family safety validation: lens_00014225, top1 true_H 0.8838, "
        "MRR 0.9307, AUC 0.8992, external01 0.8711, external02 0.8696, post-child-removal drop 0.0, "
        "lookahead-removal drop 0.0."
    )
    lines.append("")
    lines.append("## Auto-rewrite controls")
    lines.append("- Run auto-rewrite")
    lines.append("- max steps")
    lines.append("- ranking mode")
    lines.append("- operator filter: `none|ExpMinusLog|ExpPlusLog|XMinusLog`")
    lines.append("- stop condition: `terminal|hard_visible|no_improvement|h_region`")
    lines.append("")
    lines.append("## Input examples")
    lines.append("- Expression:")
    lines.append("  - `P[E^x7-Log[E^x3-Log[x8]],E^E^x2/x4-Log[P[x1,P[x5,x6]]]]`")
    lines.append("- Candidates:")
    lines.append("  - one expression per line")
    lines.append("- Chain prefix:")
    lines.append("  - one expression per line, optionally using `=>`")
    lines.append("")
    lines.append("## Caveats")
    lines.append("- Empirical diagnostic tool, not a theorem prover.")
    lines.append("- Outputs reflect tested corpus + calibrated V4/Pareto stack.")
    lines.append("- No Lean core or theorem-stack claims are made.")
    lines.append("")
    lines.append("## Output files")
    lines.append(f"- `{out_json}`")
    if not enable_lookahead:
        lines.append(f"- `{UI_MD}`")
    lines.append(f"- `{out_csv}`")
    out_readme.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


st.set_page_config(page_title="EML Rewrite GPS", layout="wide")
st.title("EML Rewrite GPS")
st.caption("Experimental morphology diagnostic and steering assistant for EML rewrite states.")
st.info(
    "This is an empirical diagnostic tool, not a theorem prover. Outputs are based on the tested "
    "EML rewrite corpus, calibrated V4 grammar features, and Pareto controller selection. "
    "No Lean core or theorem-stack claims are made."
)

with st.sidebar:
    st.header("Controls")
    risk_profile = st.selectbox("Risk profile", RISK_PROFILES, index=1)
    enable_advanced_lookahead = st.checkbox("Enable advanced lookahead ranking", value=False)
    enable_geometry_layer = st.checkbox("Enable experimental geometry layer", value=False)
    enable_logsign_geometry_layer = st.checkbox("Enable log-sign geometry layer", value=False)
    ranking_mode_label = st.selectbox(
        "Ranking mode",
        ["current GPS score", "3-step lookahead", "graph-context", "safe geometry", "combined"],
        index=4,
    )
    ranking_mode_map = {
        "current GPS score": "current",
        "3-step lookahead": "lookahead3",
        "graph-context": "graph",
        "safe geometry": "safe_geometry",
        "combined": "combined",
    }
    output_mode = st.radio(
        "Output mode",
        [
            "analyze expression only",
            "analyze expression + candidate rewrites",
            "analyze chain prefix",
        ],
    )
    st.caption("Visibility tiers (info): hard>=0.80, likely>=0.75, soft>=0.70, emerging>=0.60, ambiguous<0.60")
    auto_max_steps = st.number_input("Auto max steps", min_value=1, max_value=50, value=10, step=1)
    auto_stop_when = st.selectbox("Auto stop condition", ["terminal", "hard_visible", "no_improvement", "h_region"], index=0)
    auto_strict_operator = st.selectbox("Operator filter", ["none", "ExpMinusLog", "ExpPlusLog", "XMinusLog"], index=0)
    run_clicked = st.button("Run GPS Analysis", type="primary")
    run_auto_clicked = st.button("Run auto-rewrite")
    clear_clicked = st.button("Clear")

if clear_clicked:
    for k in ["gps_result", "gps_auto_result", "expr_text", "cand_text", "chain_text"]:
        if k in st.session_state:
            del st.session_state[k]
    st.rerun()

expr_default = "P[E^x7-Log[E^x3-Log[x8]],E^E^x2/x4-Log[P[x1,P[x5,x6]]]]"
expr_text = st.text_area(
    "Expression / current rewrite state",
    value=st.session_state.get("expr_text", expr_default),
    height=120,
)
cand_text = st.text_area(
    "Candidate next rewrites (optional, one per line)",
    value=st.session_state.get("cand_text", ""),
    height=120,
)
chain_text = st.text_area(
    "Chain prefix (optional, one expression per line; `=>` supported)",
    value=st.session_state.get("chain_text", ""),
    height=120,
)

if run_clicked:
    st.session_state["expr_text"] = expr_text
    st.session_state["cand_text"] = cand_text
    st.session_state["chain_text"] = chain_text

    candidates = parse_lines(cand_text)
    chain_prefix = parse_lines(chain_text)
    use_expr = expr_text.strip()
    if output_mode == "analyze expression only":
        candidates = []
        chain_prefix = []
    elif output_mode == "analyze expression + candidate rewrites":
        chain_prefix = []
    elif output_mode == "analyze chain prefix":
        # expression can still be used as fallback if chain prefix incomplete
        pass

    try:
        if enable_logsign_geometry_layer:
            result = run_gps_logsign_geometry_analysis(
                expression=use_expr,
                candidates=candidates,
                chain_prefix=chain_prefix,
                risk_profile=risk_profile,
                enable_lookahead=bool(enable_advanced_lookahead),
                ranking_mode=ranking_mode_map[ranking_mode_label],
                enable_logsign_geometry_layer=True,
            )
        elif enable_geometry_layer:
            result = run_gps_geometry_analysis(
                expression=use_expr,
                candidates=candidates,
                chain_prefix=chain_prefix,
                risk_profile=risk_profile,
                enable_lookahead=bool(enable_advanced_lookahead),
                ranking_mode=ranking_mode_map[ranking_mode_label],
                enable_geometry_layer=True,
            )
        elif enable_advanced_lookahead:
            result = run_gps_lookahead_analysis(
                expression=use_expr,
                candidates=candidates,
                chain_prefix=chain_prefix,
                risk_profile=risk_profile,
                enable_lookahead=True,
                use_graph_context=True,
                ranking_mode=ranking_mode_map[ranking_mode_label],
            )
        else:
            result = run_gps_analysis(
                expression=use_expr,
                candidates=candidates,
                chain_prefix=chain_prefix,
                risk_profile=risk_profile,
                enable_lookahead=False,
                ranking_mode=ranking_mode_map[ranking_mode_label],
            )
        st.session_state["gps_result"] = result

        if enable_logsign_geometry_layer:
            save_logsign_outputs(result)
            LOOK_UI_OUT_DIR.mkdir(parents=True, exist_ok=True)
            LOOK_UI_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
            write_csv(LOOK_UI_CSV, result.get("candidate_next_move_ranking", []))
            write_ui_readme(enable_lookahead=True)
        elif enable_geometry_layer:
            LOOK_UI_OUT_DIR.mkdir(parents=True, exist_ok=True)
            LOOK_UI_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
            write_csv(LOOK_UI_CSV, result.get("candidate_next_move_ranking", []))
            write_ui_readme(enable_lookahead=True)
        elif enable_advanced_lookahead:
            LOOK_UI_OUT_DIR.mkdir(parents=True, exist_ok=True)
            LOOK_UI_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
            write_csv(LOOK_UI_CSV, result.get("candidate_next_move_ranking", []))
            write_ui_readme(enable_lookahead=True)
        else:
            UI_OUT_DIR.mkdir(parents=True, exist_ok=True)
            UI_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
            UI_MD.write_text(result.get("markdown_report", ""), encoding="utf-8")
            write_csv(UI_CSV, result.get("candidate_next_move_ranking", []))
            write_ui_readme(enable_lookahead=False)
    except Exception as exc:
        st.error(f"GPS analysis failed: {exc}")

if run_auto_clicked:
    st.session_state["expr_text"] = expr_text
    st.session_state["cand_text"] = cand_text
    st.session_state["chain_text"] = chain_text
    use_expr = expr_text.strip()
    if not use_expr:
        st.error("Auto-rewrite requires a non-empty expression.")
    else:
        try:
            auto_result = run_gps_auto_rewrite(
                expression=use_expr,
                risk_profile=risk_profile,
                ranking_mode=ranking_mode_map[ranking_mode_label],
                max_steps=int(auto_max_steps),
                stop_when=str(auto_stop_when),
                strict_operator=str(auto_strict_operator),
            )
            st.session_state["gps_auto_result"] = auto_result
            save_auto_rewrite_outputs(auto_result, AUTO_UI_OUT_DIR)
        except Exception as exc:
            st.error(f"Auto-rewrite failed: {exc}")

res = st.session_state.get("gps_result")
if res:
    basin = res["basin_forecast"]
    hvf = res["h_vs_failed_h_analysis"]
    rec = res["steering_recommendation"]

    st.subheader("Results dashboard")
    c1, c2, c3 = st.columns(3)
    c4, c5, c6 = st.columns(3)
    with c1:
        card("Predicted proxy basin identity", basin["predicted_proxy_basin_identity"], "#222")
    with c2:
        card("Confidence", f"{float(basin['confidence']):.4f}", color_for_tier(basin["visibility_tier"]))
    with c3:
        card("Visibility tier", basin["visibility_tier"], color_for_tier(basin["visibility_tier"]))
    with c4:
        card("true_H likelihood", f"{float(hvf['true_H_likelihood']):.4f}", color_for_risk(1.0 - float(hvf["true_H_likelihood"])))
    with c5:
        card("Other_failed_H risk", f"{float(hvf['Other_failed_H_risk']):.4f}", color_for_risk(float(hvf["Other_failed_H_risk"])))
    with c6:
        card("Recommended policy", rec["recommended_policy"], "#1e3d8f")

    with st.expander("Detected morphology", expanded=False):
        ms = res["morphology_summary"]
        st.write("Core motifs")
        st.dataframe(pd.DataFrame({"core_motif": ms["detected_core_motifs"] or ["none"]}), use_container_width=True)
        st.write("Provisional motifs")
        st.dataframe(pd.DataFrame({"provisional_motif": ms["detected_provisional_motifs"] or ["none"]}), use_container_width=True)
        st.write("H completion indicators")
        st.dataframe(pd.DataFrame({"indicator": ms["h_completion_indicators"] or ["none"]}), use_container_width=True)
        st.write("H failure / obstruction indicators")
        st.dataframe(pd.DataFrame({"indicator": ms["h_failure_obstruction_indicators"] or ["none"]}), use_container_width=True)
        st.write("Bridge/corridor motifs")
        st.dataframe(pd.DataFrame({"motif": ms["bridge_corridor_motifs"] or ["none"]}), use_container_width=True)
        st.write("Compression features")
        st.dataframe(pd.DataFrame([ms["compression_features"]]), use_container_width=True)

    with st.expander("H completion vs failed-H risk", expanded=True):
        st.write("Top H completion indicators")
        st.dataframe(pd.DataFrame({"indicator": hvf["top_completion_indicators"] or ["none"]}), use_container_width=True)
        st.write("Top H failure / obstruction indicators")
        st.dataframe(pd.DataFrame({"indicator": hvf["top_failure_obstruction_indicators"] or ["none"]}), use_container_width=True)
        st.write("Plain-English explanation")
        st.markdown(f"- {hvf['plain_english_explanation']}")
        st.markdown(f"- Calibrated threshold framing: failed-H threshold reference = `{0.15:.2f}`")

    st.subheader("Steering recommendation")
    st.markdown(f"- Selected risk profile: `{rec['risk_profile']}`")
    st.markdown(f"- Recommended Pareto policy: `{rec['recommended_policy']}`")
    st.markdown(f"- Reason: {rec['reason']}")
    st.markdown(f"- Expected tradeoff: {rec['expected_tradeoff']}")
    st.markdown(f"- Caveat: {rec['caveat']}")
    if rec["risk_profile"] == "balanced":
        st.caption(
            "For balanced steering, the selector recommends a policy that balances true_H completion against Other_failed_H avoidance."
        )

    if res.get("lookahead_enabled"):
        st.info("Advanced lookahead ranking is enabled. This move-level ranking is experimental.")
        st.caption(
            "External fork validation showed: current GPS top-1 true_H = 0.516, 3-step lookahead = 0.854, "
            "graph-context = 0.854 on 6,202 external fork states and 68,975 candidate moves."
        )
    top_mode = ""
    top_row = {}
    ranking_preview = res.get("candidate_next_move_ranking", [])
    if ranking_preview:
        top_row = ranking_preview[0] if isinstance(ranking_preview[0], dict) else {}
        top_mode = str(top_row.get("ranking_mode_used", "")).strip().lower()
    if top_mode in {"safe_geometry", "combined"}:
        st.info(SAFE_GEOMETRY_EXPLANATION)
        st.caption(
            "Validated in move-ranking lens-family safety validation: lens_00014225, top1 true_H 0.8838, MRR 0.9307, "
            "AUC 0.8992, external01 0.8711, external02 0.8696, post-child-removal drop 0.0, lookahead-removal drop 0.0."
        )
    if res.get("geometry_layer_enabled"):
        st.info("Experimental morphology-space geometry layer is enabled (provisional G2).")
        g = res.get("morphology_space_geometry", {})
        st.subheader("Morphology-space geometry")
        gc1, gc2, gc3 = st.columns(3)
        with gc1:
            card("distance to H", f"{to_float(g.get('distance_to_H_region', 0.0)):.4f}", "#1e3d8f")
        with gc2:
            card("distance to failed-H", f"{to_float(g.get('distance_to_failed_H_region', 0.0)):.4f}", "#b23b3b")
        with gc3:
            card("geometry confidence", f"{to_float(g.get('geometry_confidence', 0.0)):.4f}", "#2e7d32")
        gc4, gc5, gc6 = st.columns(3)
        with gc4:
            card("H-direction projection", f"{to_float(g.get('H_direction_projection', 0.0)):.4f}", "#1e3d8f")
        with gc5:
            card("failed-H direction projection", f"{to_float(g.get('failed_H_direction_projection', 0.0)):.4f}", "#b23b3b")
        with gc6:
            flag = bool(g.get("G2_monotonic_H_distance_reduction", False))
            card("G2 monotonic distance reduction", "yes" if flag else "no", "#2e7d32" if flag else "#b23b3b")
        st.caption(res.get("geometry_layer_note", "Geometry layer is experimental and based on provisional G2 law candidate, not theorem-level proof."))
    if res.get("logsign_geometry_layer_enabled"):
        st.info("Lightweight log-sign geometry layer is enabled.")
        lg = res.get("logsign_geometry", {})
        st.subheader("Log-sign geometry")
        l1, l2, l3 = st.columns(3)
        with l1:
            card("SignedLogImbalance", f"{to_float(lg.get('SignedLogImbalance', 0.0)):.4f}", "#1e3d8f")
        with l2:
            card("ExpNegativeLogMix", f"{to_float(lg.get('ExpNegativeLogMix', 0.0)):.4f}", "#1e3d8f")
        with l3:
            card("TotalLogCount", f"{to_float(lg.get('TotalLogCount', 0.0)):.4f}", "#1e3d8f")
        l4, l5, l6 = st.columns(3)
        with l4:
            card("ExpCount", f"{to_float(lg.get('ExpCount', 0.0)):.4f}", "#1e3d8f")
        with l5:
            card("RepeatedNegativeLog", f"{to_float(lg.get('RepeatedNegativeLog', 0.0)):.4f}", "#1e3d8f")
        with l6:
            card("NegativeLogCount", f"{to_float(lg.get('NegativeLogCount', 0.0)):.4f}", "#1e3d8f")
        l7, l8, l9 = st.columns(3)
        with l7:
            card("PositiveLogCount", f"{to_float(lg.get('PositiveLogCount', 0.0)):.4f}", "#1e3d8f")
        with l8:
            card("Nearest operator-sector centroid", str(lg.get("nearest_operator_sector_centroid", "n/a")), "#2e7d32")
        with l9:
            card("Log-sign geometry confidence", f"{to_float(lg.get('logsign_geometry_confidence', 0.0)):.4f}", "#2e7d32")
        l10, l11, l12 = st.columns(3)
        with l10:
            card("distance to ExpMinusLog sector", f"{to_float(lg.get('distance_to_ExpMinusLog_sector', 0.0)):.4f}", "#1e3d8f")
        with l11:
            card("distance to ExpPlusLog sector", f"{to_float(lg.get('distance_to_ExpPlusLog_sector', 0.0)):.4f}", "#1e3d8f")
        with l12:
            card("distance to XMinusLog sector", f"{to_float(lg.get('distance_to_XMinusLog_sector', 0.0)):.4f}", "#1e3d8f")
        st.markdown(f"- {res.get('logsign_geometry_explanation', 'This diagnostic uses the original seven-feature Exp/Log/sign geometry that strongly separated operator sectors in PCA space.')}")
        st.caption(res.get("logsign_geometry_caveat", "This is an empirical operator-sector geometry diagnostic, not theorem-level classification."))

    ranking = pd.DataFrame(res.get("candidate_next_move_ranking", []))
    if not ranking.empty:
        layered_keys = [
            "explanation_scope",
            "local_move_effect",
            "short_horizon_trajectory_effect",
            "terminal_forecast",
            "explanation_caveat",
        ]
        # Backup synthesis only for legacy outputs that do not include layered fields.
        for i in ranking.index:
            row = ranking.loc[i]
            missing = False
            for k in layered_keys:
                if k not in ranking.columns:
                    missing = True
                    break
                if str(row.get(k, "")).strip() == "":
                    missing = True
                    break
            if missing:
                layered = layered_explanation_from_row(row)
                for k, v in layered.items():
                    ranking.loc[i, k] = v
        st.subheader("Candidate next-move ranking")
        if res.get("has_primary_score_ties", False):
            st.warning("Several candidates are tied on primary morphology score; final ordering uses structural tie-breaks.")
        if "lookahead_rank" in ranking.columns:
            ranking = ranking.sort_values(["lookahead_rank", "lookahead_final_score"], ascending=[True, False]).reset_index(drop=True)
        elif "rank" in ranking.columns:
            ranking = ranking.sort_values(["rank", "policy_score"], ascending=[True, False]).reset_index(drop=True)
        else:
            ranking = ranking.sort_values("policy_score", ascending=False).reset_index(drop=True)
            ranking["rank"] = ranking.index + 1
        top_rank = int(ranking.iloc[0]["rank"])
        st.success(f"Top recommended move: rank {top_rank}")
        st.caption(f"Explanation scope: `{str(ranking.iloc[0].get('explanation_scope', 'trajectory'))}`")
        show_cols = [
            "rank",
            "candidate_expr",
            "policy_score",
            "primary_score",
            "tie_break_score",
            "final_score",
            "h_completion_score",
            "h_failure_obstruction_score",
            "predicted_basin",
            "true_H_likelihood",
            "Other_failed_H_risk",
            "visibility_tier",
            "expression_length",
            "node_count",
            "max_depth",
            "p_node_count",
            "exp_count",
            "log_count",
            "branch_count",
            "branch_imbalance",
            "denominator_log_obstruction_count",
            "nested_p_ladder_count",
            "unresolved_log_anchored_branch_count",
            "exp_log_tower_count_debug",
            "compression_ratio_vs_current",
            "edit_distance_vs_current",
            "new_subtree_hash_count",
            "retained_subtree_hash_count",
            "delta_policy_score_vs_current",
            "delta_completion_vs_current",
            "delta_failure_vs_current",
            "delta_true_H_likelihood_vs_current",
            "delta_failed_H_risk_vs_current",
            "delta_visibility_tier_rank_vs_current",
            "exact_tie_group_id",
            "tie_break_reason",
            "genuinely_tied_after_tiebreak",
            "final_rank_after_tiebreak",
            "explanation_scope",
            "local_move_effect",
            "short_horizon_trajectory_effect",
            "terminal_forecast",
            "explanation_caveat",
            "recommended_next_move",
            "current_gps_score",
            "no_lookahead_move_score",
            "lookahead_3_step_score",
            "lookahead_3_score",
            "graph_context_score",
            "basin_margin_delta",
            "distance_to_h_candidate",
            "safe_geometry_score",
            "safe_geometry_explanation",
            "lookahead_final_score",
            "final_ranking_score",
            "ranking_mode_used",
            "expected_true_H_effect",
            "expected_failed_H_effect",
            "expected true_H effect",
            "expected failed_H effect",
            "lookahead_explanation",
            "lookahead explanation",
            "h3_best_true_h_proxy",
            "h3_min_failed_h_risk_proxy",
            "h3_completion_trajectory",
            "h3_failure_trajectory",
            "lookahead_best_expression_h3",
            "distance_to_H_region",
            "distance_to_failed_H_region",
            "distance_to_R_region",
            "H_direction_projection",
            "failed_H_direction_projection",
            "candidate_delta_distance_to_H",
            "candidate_delta_distance_to_failed_H",
            "3_step_distance_to_H_trend",
            "G2_monotonic_H_distance_reduction",
            "geometry_confidence",
            "geometry_score",
            "geometry_explanation",
            "SignedLogImbalance",
            "ExpNegativeLogMix",
            "TotalLogCount",
            "ExpCount",
            "RepeatedNegativeLog",
            "NegativeLogCount",
            "PositiveLogCount",
            "predicted_operator_sector_geometry_tendency",
            "nearest_operator_sector_centroid",
            "distance_to_ExpMinusLog_sector",
            "distance_to_ExpPlusLog_sector",
            "distance_to_XMinusLog_sector",
            "logsign_geometry_confidence",
        ]
        for c in [
            "policy_score",
            "h_completion_score",
            "h_failure_obstruction_score",
            "true_H_likelihood",
            "Other_failed_H_risk",
            "delta_policy_score_vs_current",
            "delta_completion_vs_current",
            "delta_failure_vs_current",
            "delta_true_H_likelihood_vs_current",
            "delta_failed_H_risk_vs_current",
            "compression_ratio_vs_current",
            "primary_score",
            "tie_break_score",
            "final_score",
            "current_gps_score",
            "no_lookahead_move_score",
            "lookahead_3_step_score",
            "lookahead_3_score",
            "graph_context_score",
            "basin_margin_delta",
            "distance_to_h_candidate",
            "safe_geometry_score",
            "lookahead_final_score",
            "final_ranking_score",
            "expected_true_H_effect",
            "expected_failed_H_effect",
            "h3_best_true_h_proxy",
            "h3_min_failed_h_risk_proxy",
            "h3_completion_trajectory",
            "h3_failure_trajectory",
            "distance_to_H_region",
            "distance_to_failed_H_region",
            "distance_to_R_region",
            "H_direction_projection",
            "failed_H_direction_projection",
            "candidate_delta_distance_to_H",
            "candidate_delta_distance_to_failed_H",
            "3_step_distance_to_H_trend",
            "geometry_confidence",
            "geometry_score",
            "SignedLogImbalance",
            "ExpNegativeLogMix",
            "TotalLogCount",
            "ExpCount",
            "RepeatedNegativeLog",
            "NegativeLogCount",
            "PositiveLogCount",
            "distance_to_ExpMinusLog_sector",
            "distance_to_ExpPlusLog_sector",
            "distance_to_XMinusLog_sector",
            "logsign_geometry_confidence",
        ]:
            if c in ranking.columns:
                ranking[c] = ranking[c].map(lambda v: (round(to_float(v), 6) if not (isinstance(v, float) and math.isnan(v)) else v))
        show_cols = [c for c in show_cols if c in ranking.columns]
        st.dataframe(ranking[show_cols], use_container_width=True)

    if res.get("lookahead_recommendation"):
        lr = res["lookahead_recommendation"]
        if ranking is not None and not ranking.empty:
            top_layered = layered_explanation_from_row(ranking.iloc[0])
            for k, v in top_layered.items():
                lr.setdefault(k, v)
        st.subheader("Lookahead recommendation")
        st.markdown(f"- Recommended candidate: `{lr.get('recommended_candidate_expr', '')}`")
        st.caption(f"Explanation scope: `{lr.get('explanation_scope', 'trajectory')}`")
        st.markdown(
            "- This recommendation uses externally validated 3-step lookahead ranking. "
            "It evaluates candidate moves by their short-horizon reachable morphology rather than only the immediate next state."
        )
        st.markdown(f"- Local move effect: {lr.get('local_move_effect', '')}")
        st.markdown(f"- Short-horizon trajectory effect: {lr.get('short_horizon_trajectory_effect', '')}")
        st.markdown(f"- Terminal forecast: {lr.get('terminal_forecast', '')}")
        st.markdown(f"- Caveat: {lr.get('explanation_caveat', '')}")
        st.markdown(f"- Safe framing: {lr.get('safe_framing', '')}")

    show_debug = st.checkbox("Show candidate feature debug table", value=False)
    if show_debug:
        debug_rows = res.get("candidate_feature_debug_table", [])
        if debug_rows:
            st.subheader("Candidate feature debug table")
            dbg = pd.DataFrame(debug_rows)
            for c in [
                "node_count",
                "max_depth",
                "p_node_count",
                "exp_count",
                "log_count",
                "exp_log_tower_count",
                "denominator_log_structures",
                "nested_p_ladders",
                "branch_symmetry",
                "branch_imbalance",
                "h_completion_score",
                "h_failure_score",
                "true_H_likelihood",
                "Other_failed_H_risk",
                "policy_score",
                "primary_score",
                "tie_break_score",
                "final_score",
                "expression_length",
                "compression_ratio_vs_current",
                "edit_distance_vs_current",
                "new_subtree_hash_count",
                "retained_subtree_hash_count",
                "exact_tie_group_id",
                "tie_break_reason",
                "genuinely_tied_after_tiebreak",
                "final_rank_after_tiebreak",
            ]:
                if c in dbg.columns:
                    dbg[c] = dbg[c].map(lambda v: round(to_float(v), 6))
            st.dataframe(dbg, use_container_width=True)
        else:
            st.caption("No candidate debug rows available.")

    unavailable = res.get("unavailable_candidates", [])
    if unavailable:
        st.subheader("Unavailable candidates")
        st.caption("Filtered out from ranking because expression content is missing/unavailable.")
        st.dataframe(pd.DataFrame({"candidate_expr": unavailable}), use_container_width=True)

    why1 = res.get("why_rank_1", {})
    if why1:
        st.subheader("Why rank 1?")
        improved = why1.get("improved_motifs", [])
        reduced = why1.get("decreased_obstruction_indicators", [])
        st.markdown(f"- Improved motifs: {', '.join(improved) if improved else 'none'}")
        st.markdown(f"- Decreased obstruction indicators: {', '.join(reduced) if reduced else 'none'}")
        st.markdown(f"- failed-H risk improved: `{bool(why1.get('failed_H_risk_improved', False))}`")
        st.markdown(f"- visibility tier improved: `{bool(why1.get('visibility_tier_improved', False))}`")
        strongest_imp = why1.get("strongest_improvement", {})
        strongest_risk = why1.get("strongest_remaining_risk", {})
        if strongest_imp:
            st.markdown(
                f"- strongest improvement: `{strongest_imp.get('metric', '')}` = `{to_float(strongest_imp.get('value', 0.0)):.6f}`"
            )
        if strongest_risk:
            st.markdown(
                f"- strongest remaining risk: `{strongest_risk.get('metric', '')}` = `{to_float(strongest_risk.get('value', 0.0)):.6f}`"
            )
        if why1.get("profile_preference_reason"):
            st.markdown(f"- profile preference: {why1.get('profile_preference_reason')}")
        if why1.get("top_tie_break_reason"):
            st.markdown(f"- top tie-break: {why1.get('top_tie_break_reason')}")
            st.markdown("  - Rank 1 chosen over tied candidates due to stronger structural tie-breaks (e.g., lower branch imbalance / fewer unresolved ladders / shorter depth when relevant).")
        if bool(why1.get("genuinely_tied_after_tiebreak", False)):
            st.markdown("- These candidates are genuinely tied under current morphology features.")
        st.markdown(f"- {why1.get('summary', '')}")

    st.subheader("Export")
    json_bytes = json.dumps(res, indent=2).encode("utf-8")
    md_bytes = res.get("markdown_report", "").encode("utf-8")
    csv_df = pd.DataFrame(res.get("candidate_next_move_ranking", []))
    csv_bytes = csv_df.to_csv(index=False).encode("utf-8")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button("Download JSON", data=json_bytes, file_name="gps_ui_last_output.json", mime="application/json")
    with d2:
        st.download_button("Download Markdown report", data=md_bytes, file_name="gps_ui_last_output.md", mime="text/markdown")
    with d3:
        st.download_button("Download candidate ranking CSV", data=csv_bytes, file_name="gps_ui_candidate_rankings.csv", mime="text/csv")

auto_res = st.session_state.get("gps_auto_result")
if auto_res:
    st.subheader("Auto-rewrite trace")
    st.markdown(f"- ranking mode: `{auto_res.get('ranking_mode', '')}`")
    st.markdown(f"- stop condition: `{auto_res.get('stop_when', '')}`")
    st.markdown(f"- strict operator: `{auto_res.get('strict_operator', 'none')}`")
    st.markdown(f"- steps executed: `{auto_res.get('steps_executed', 0)}`")
    st.markdown(f"- final expression: `{auto_res.get('final_expression', '')}`")
    st.markdown(f"- stop reason: `{auto_res.get('stop_reason', '')}`")

    trace = pd.DataFrame(auto_res.get("steps", []))
    if not trace.empty:
        for c in ["basin_margin_delta", "distance_to_h_candidate", "safe_geometry_score"]:
            if c in trace.columns:
                trace[c] = trace[c].map(lambda v: round(to_float(v), 6))
        show_cols = [
            "step_number",
            "current_expression",
            "selected_candidate",
            "selected_rewrite_rule_operator",
            "selected_rewrite_rule_label",
            "strict_operator",
            "candidates_before_operator_filter",
            "candidates_after_operator_filter",
            "operator_filter_applied",
            "operator_filter_stop_reason",
            "basin_margin_delta",
            "distance_to_h_candidate",
            "safe_geometry_score",
            "ranking_mode_used",
            "reason_selected",
            "alternate_candidates_and_scores",
            "stop_reason",
        ]
        show_cols = [c for c in show_cols if c in trace.columns]
        st.dataframe(trace[show_cols], use_container_width=True)

    ar_json = json.dumps(auto_res, indent=2).encode("utf-8")
    ar_csv = pd.DataFrame(auto_res.get("steps", [])).to_csv(index=False).encode("utf-8")
    ar_md = str(auto_res.get("auto_rewrite_report_md", "")).encode("utf-8")
    a1, a2, a3 = st.columns(3)
    with a1:
        st.download_button("Download auto-rewrite JSON", data=ar_json, file_name="auto_rewrite_trace.json", mime="application/json")
    with a2:
        st.download_button("Download auto-rewrite CSV", data=ar_csv, file_name="auto_rewrite_trace.csv", mime="text/csv")
    with a3:
        st.download_button("Download auto-rewrite report", data=ar_md, file_name="auto_rewrite_report.md", mime="text/markdown")
