"""Clinical-assistant UI. Calls the FastAPI service over HTTP; never loads the model."""

from __future__ import annotations

import streamlit as st

from noshow.ui import client
from noshow.ui.view import (
    BLUE,
    INCREASES,
    RED,
    drivers_frame,
    risk_text,
    validate_history,
)

BANNER = (
    "**Decision support only, not diagnosis.** The score is a prompt for staff judgement. "
    "It must not be used to deny, delay or penalise care."
)
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DEFAULTS = {
    "age": 24,
    "lead_time_days": 21,
    "gender": "F",
    "neighbourhood": "JARDIM CAMBURI",
    "sms_received": True,
    "prior_appointments": 3,
    "prior_no_shows": 2,
    "appointment_weekday": "Monday",
    "scholarship": False,
    "hypertension": False,
    "diabetes": False,
    "alcoholism": False,
    "has_handicap": False,
}
PRESETS = {
    "Example: higher risk": DEFAULTS,
    "Example: lower risk": {
        **DEFAULTS,
        "age": 71,
        "lead_time_days": 0,
        "sms_received": False,
        "prior_appointments": 5,
        "prior_no_shows": 0,
        "appointment_weekday": "Wednesday",
    },
}
FLAGS = ["scholarship", "hypertension", "diabetes", "alcoholism", "has_handicap", "sms_received"]


def _apply(values: dict) -> None:
    st.session_state.update(values)


def _risk_tab() -> None:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    cols = st.columns(len(PRESETS))
    for col, (name, values) in zip(cols, PRESETS.items(), strict=True):
        col.button(name, on_click=_apply, args=(values,), width="stretch")

    with st.form("scenario"):
        a, b, c = st.columns(3)
        age = a.number_input("Age (years)", 0, 115, key="age")
        lead = b.number_input(
            "Lead time (days, scheduling to appointment)", 0, 365, key="lead_time_days"
        )
        gender = c.selectbox("Gender (as recorded)", ["F", "M"], key="gender")
        a, b, c = st.columns(3)
        hood = a.text_input("Neighbourhood", max_chars=100, key="neighbourhood")
        weekday = b.selectbox("Appointment weekday", WEEKDAYS, key="appointment_weekday")
        n_drivers = c.slider("Drivers to show", 1, 10, 5)
        a, b = st.columns(2)
        prior = a.number_input("Prior appointments", 0, 1000, key="prior_appointments")
        prior_ns = b.number_input("Of those, prior no-shows", 0, 1000, key="prior_no_shows")
        st.caption(
            "Prior counts must use only appointments dated strictly before this appointment's "
            "scheduled date. The UI and API cannot check this. No names or IDs are accepted."
        )
        flag_cols = st.columns(len(FLAGS))
        flag_vals = {
            f: col.checkbox(f.replace("_", " "), key=f)
            for f, col in zip(FLAGS, flag_cols, strict=True)
        }
        submitted = st.form_submit_button("Score appointment", type="primary")

    if not submitted:
        return
    problem = validate_history(int(prior), int(prior_ns))
    if problem:
        st.error(problem)
        return
    payload = {
        "age": int(age),
        "lead_time_days": int(lead),
        "gender": gender,
        "neighbourhood": hood.strip(),
        "appointment_weekday": weekday,
        "prior_appointments": int(prior),
        "prior_no_shows": int(prior_ns),
        **{f: int(v) for f, v in flag_vals.items()},
    }
    try:
        res = client.explain(payload, n=n_drivers)
    except client.ApiError as exc:
        st.error(str(exc))
        return

    st.subheader("Risk")
    prob = min(max(res["probability"], 0.0), 1.0)
    st.progress(prob, text=risk_text(prob, res["flagged"]))
    if res["flagged"]:
        st.warning("Flagged: consider a supportive action such as an extra reminder or a call.")
    else:
        st.success("Not flagged. This does not mean the patient will attend.")
    st.caption(res["threshold_note"])
    st.subheader("Top drivers")
    st.bar_chart(drivers_frame(res["drivers"]), horizontal=True, color=[RED, BLUE], stack=True)
    st.caption(f"Red = {INCREASES}, blue = decreases risk. {res['unit_note']}")
    st.caption(f"Model version {res['model_version']}")


def _guidance_tab() -> None:
    from noshow.rag import service
    from noshow.rag.guardrails import SIGNPOST
    from noshow.rag.sources import CORPUS_NOTE

    st.caption(CORPUS_NOTE)
    st.caption(
        "Ask about patient engagement, shared decision making or medicines adherence. "
        "It will not diagnose, give doses, or advise on a specific person's treatment. " + SIGNPOST
    )
    with st.form("guidance"):
        question = st.text_area("Question", max_chars=500, key="rag_question")
        asked = st.form_submit_button("Search guidance")
    if not asked:
        return
    try:
        res = service.answer_question(question)
    except Exception as exc:  # index or embedder problems must not crash the page
        st.error(f"Guidance search is unavailable: {exc.__class__.__name__}: {exc}")
        return
    if res.status == "answered":
        st.markdown(res.text)
        st.markdown("**Sources**")
        for c in res.citations:
            st.markdown(f"- [{c.title}]({c.url})")
    elif res.status == "refused":
        st.warning(res.text)
    elif res.status == "not_found":
        st.info(res.text)
    else:
        st.error(res.text)


def main() -> None:
    """Render the page."""
    st.set_page_config(page_title="No-show risk assistant", layout="wide")
    st.warning(BANNER, icon="⚠️")
    st.title("No-show risk assistant")
    risk, guidance = st.tabs(["Risk", "Guidance"])
    with risk:
        _risk_tab()
    with guidance:
        _guidance_tab()


main()
