"""Streamlit dashboard — single-pane view of the full chain (section 9, §8).

Reads the artifacts produced by `python run_demo.py` from outputs/reports and
outputs/logs and presents detection, SOAR response, adversarial robustness, the
RL experiment and the Red-Team scenario priority.

Run:
    streamlit run dashboard/app.py

Everything shown is from the isolated synthetic lab; SOAR responses are simulated.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "outputs" / "reports"
LOGS = ROOT / "outputs" / "logs"
FIGURES = ROOT / "outputs" / "figures"


def _load(name):
    p = REPORTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


st.set_page_config(page_title="AI Red Team & Blue Team", layout="wide")
st.title("AI Red Team & Blue Team — lab dashboard")
st.caption("Isolated synthetic lab · SOAR responses are simulated · no real target.")

summary = _load("pipeline_summary.json")
if summary is None:
    st.warning("No results yet. Run `python run_demo.py` first.")
    st.stop()

tab_det, tab_soar, tab_adv, tab_rl, tab_red = st.tabs(
    ["Detection (C)", "SOAR (D)", "Adversarial (E)", "RL (7.6)", "Red Team (A)"])

# ---- Detection -------------------------------------------------------------
with tab_det:
    st.subheader("Module C — detection comparison")
    det = summary["module_c_detection"]
    rows = [det["supervised"]["logreg"], det["supervised"]["random_forest"],
            det["unsupervised"]["isolation_forest"], det["unsupervised"]["kmeans"],
            det["neural_network"]["mlp"]]
    st.dataframe(pd.DataFrame([{k: r[k] for k in
                 ("model", "precision", "recall", "f1", "false_negative_rate")} for r in rows]),
                 width='stretch')
    loso = det.get("leave_one_scenario_out")
    if loso:
        st.subheader("R2 — scénario Red jamais vu à l'entraînement")
        st.caption("Chaque scénario est retiré de l'entraînement puis testé en entier. "
                   "« vu » = même scénario avec le découpage aléatoire.")
        st.dataframe(pd.DataFrame([{
            "scénario retiré": sc,
            "n": r["n_unseen_attacks"],
            "RF rappel vu": r["random_forest"].get("recall_seen_random_split"),
            "RF rappel jamais vu": r["random_forest"]["recall_unseen"],
            "LR rappel jamais vu": r["logreg"]["recall_unseen"],
            "RF FPR bénin": r["random_forest"]["fpr_benign"],
        } for sc, r in loso.items()]), width='stretch')
    insp = det.get("unsupervised_inspection")
    if insp:
        with st.expander("C3 — inspection des sorties non supervisées (signal, pas verdict)"):
            st.caption("K-Means est semi-supervisé : ses clusters sont nommés à partir des "
                       "étiquettes d'entraînement. Isolation Forest est non supervisé.")
            st.write("Part d'attaques réelles parmi les flux les plus anormaux :",
                     insp["isolation_forest_attack_share"])
            st.dataframe(pd.DataFrame(insp["isolation_forest_top_anomalies"]), width='stretch')
            st.dataframe(pd.DataFrame([{"cluster": c, "nommé": v["labelled_as"], "n": v["n"],
                                        **v["by_attack_cat"]}
                                       for c, v in insp["kmeans_cluster_composition"].items()]
                                      ).fillna(0), width='stretch')
    cols = st.columns(3)
    for col, img in zip(cols, ["cm_rf.png", "cm_mlp.png", "cm_logreg.png"]):
        if (FIGURES / img).exists():
            col.image(str(FIGURES / img))

# ---- SOAR ------------------------------------------------------------------
with tab_soar:
    st.subheader("Module D — SOAR (simulated responses)")
    d = summary["module_d_soar"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Alerts handled", d["total_alerts"])
    c2.metric("High priority", d["by_priority"].get("high", 0))
    c3.metric("Simulate only", str(d["simulate_only"]))
    st.write("Playbooks:", d["by_playbook"])
    audit = LOGS / "soar_audit_log.jsonl"
    if audit.exists():
        recs = [json.loads(l) for l in audit.read_text(encoding="utf-8").splitlines()[:50]]
        cols = ["ts", "flow_id", "flow_ts", "event", "prediction.priority", "playbook",
                "human_decision"]
        df_audit = pd.json_normalize(recs)
        st.dataframe(df_audit[[c for c in cols if c in df_audit.columns]], width='stretch')

# ---- Adversarial -----------------------------------------------------------
with tab_adv:
    st.subheader("Module E — adversarial robustness (attack-class recall)")
    e = summary["module_e_adversarial"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Undefended under attack", e["undefended_attack_recall_under_attack"])
    c2.metric("Defended under attack", e["defended_attack_recall_under_attack"])
    c3.metric("Recall recovered", f"+{e['recall_recovered']}")
    st.caption(f"Undefended recall drop under attack: {e['undefended_recall_drop']}")
    if e.get("table"):
        st.markdown("**E4 — rappel, FNR et F1, avant/après défense, propre et sous attaque**")
        st.dataframe(pd.DataFrame(e["table"]), width='stretch')
    if e.get("input_validation"):
        st.markdown("**E5(b) — validation des entrées à l'inférence** "
                    "(modèle non défendu, mesurée séparément de l'entraînement adversarial)")
        st.dataframe(pd.DataFrame(e["input_validation"]), width='stretch')
    p = e.get("plausibility")
    if p:
        st.markdown("**E3 — plausibilité des flux adversariaux (unités réelles)**")
        st.dataframe(pd.DataFrame({"flux adversariaux": p["adversarial"],
                                   "attaques propres (référence)": p["reference_clean_attacks"]}),
                     width='stretch')
        st.caption(f"Rappel sous attaque tel que fabriqué : {p['recall_under_attack_as_crafted']} "
                   f"→ après réalisation en vrais flux : {p['recall_under_attack_after_realisation']}")

# ---- RL --------------------------------------------------------------------
with tab_rl:
    st.subheader("Mini RL — triage policy (avg reward / alert)")
    st.bar_chart(pd.Series(summary["rl_experiment"]))

# ---- Red Team --------------------------------------------------------------
with tab_red:
    st.subheader("Module A — AI assistant vs rule, and scenario priority")
    a = summary["module_a_redteam"]
    st.write({"AI assistant macro-F1": a["ai_assistant"]["macro_f1"],
              "rule baseline macro-F1": a["rule_baseline"]["macro_f1"]})
    st.dataframe(pd.DataFrame(summary["module_a_scenario_priority"]),
                 width='stretch')
