"""
PropTax AI — Personal Property Tax Agent Chatbot (Streamlit + LangGraph)

Deployable directly on Streamlit Community Cloud using st.secrets or local .env.
Run locally: uv run streamlit run app.py
"""

import uuid
import streamlit as st
from langgraph.types import Command

from ppt_graph import tax_graph
from ppt_llm import detect_available_providers


st.set_page_config(
    page_title="PropTax AI — Personal Property Tax Agent",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Helpers & Cached Resources
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def get_graph_diagram_png() -> bytes | None:
    """Render the compiled LangGraph workflow diagram once and cache it."""
    try:
        return tax_graph.get_graph().draw_mermaid_png()
    except Exception:
        return None


def get_graph_mermaid_text() -> str:
    try:
        return tax_graph.get_graph().draw_mermaid()
    except Exception:
        return ""


def init_session_state():
    if "threads" not in st.session_state:
        st.session_state.threads = ["ppt-case-1"]
    if "active_thread" not in st.session_state:
        st.session_state.active_thread = "ppt-case-1"
    if "turn_artifacts" not in st.session_state:
        # Maps thread_id -> list of rich per-turn metadata dicts for UI cards
        st.session_state.turn_artifacts = {}
    if "pending_interrupt" not in st.session_state:
        # Maps thread_id -> interrupt payload dict if paused
        st.session_state.pending_interrupt = {}
    if "queued_prompt" not in st.session_state:
        st.session_state.queued_prompt = None


def build_run_config(thread_id: str, provider: str, api_key: str, auto_limit: float) -> dict:
    return {
        "configurable": {
            "thread_id": thread_id,
            "provider": provider,
            "api_key": api_key,
            "auto_limit": auto_limit,
        }
    }


def load_thread_history(thread_id: str) -> list[dict]:
    """Read persisted conversation history from the LangGraph SQLite checkpointer."""
    try:
        snapshot = tax_graph.get_state({"configurable": {"thread_id": thread_id}})
        if snapshot and snapshot.values:
            return snapshot.values.get("conversation_history", [])
    except Exception:
        pass
    return []


def sync_interrupt_from_checkpoint(thread_id: str):
    """If a saved thread is paused at an interrupt(), restore its pending review card."""
    if thread_id in st.session_state.pending_interrupt:
        return
    try:
        snapshot = tax_graph.get_state({"configurable": {"thread_id": thread_id}})
        if snapshot and snapshot.tasks:
            for task in snapshot.tasks:
                if getattr(task, "interrupts", None):
                    st.session_state.pending_interrupt[thread_id] = task.interrupts[0].value
                    break
    except Exception:
        pass


def record_turn_artifact(thread_id: str, result: dict):
    """Save structured execution details from the latest graph run for UI rendering."""
    artifacts = st.session_state.turn_artifacts.setdefault(thread_id, [])
    artifacts.append(
        {
            "intent": result.get("intent", "unknown"),
            "outcome_status": result.get("outcome_status", ""),
            "valuation": result.get("valuation_result", {}),
            "parallel_findings": result.get("parallel_findings", []),
            "review_score": result.get("review_score", 0),
            "revision_count": result.get("revision_count", 0),
            "trace": result.get("trace", []),
        }
    )


def render_execution_details(artifact: dict):
    """Render parallel checks, tax valuation metrics, and execution trace."""
    intent = artifact.get("intent", "")
    val = artifact.get("valuation") or {}
    findings = artifact.get("parallel_findings") or []
    trace = artifact.get("trace") or []

    label = f"LangGraph Execution Trace — Intent: `{intent}`"
    if val:
        label += f" | Est. Tax: `${val.get('estimated_tax', 0):,.2f}`"
    if artifact.get("review_score"):
        label += f" | QA Score: `{artifact['review_score']}/10` (Drafts: {artifact.get('revision_count', 1)})"

    with st.expander(label, expanded=False):
        if val:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Original Cost", f"${val.get('original_cost', 0):,.2f}")
            c2.metric("Assessed Value", f"${val.get('assessed_value', 0):,.2f}", f"{val.get('percent_good', 0)*100:.0f}% good")
            c3.metric("Exemption", f"${val.get('exempt_amount', 0):,.2f}")
            c4.metric("Est. Property Tax", f"${val.get('estimated_tax', 0):,.2f}")

        if findings:
            st.markdown("**Parallel Audit Branches (Executed Concurrently)**")
            cols = st.columns(len(findings))
            for idx, item in enumerate(findings):
                with cols[idx]:
                    st.info(f"**{item.get('branch', 'Check')}**\n\n`{item.get('flag', '')}`\n\n{item.get('summary', '')}")

        if trace:
            st.markdown("**Node-by-Node Trace**")
            for step in trace:
                icon = "✅" if step.get("status") == "done" else "⏸️"
                st.markdown(f"- {icon} **`{step.get('node')}`**: {step.get('detail')}")


# ---------------------------------------------------------------------------
# App Initialization & Sidebar
# ---------------------------------------------------------------------------

init_session_state()

SAMPLE_CASES = {
    "💻 Small Business IT (Auto-Approved)": (
        "We are a small design studio in Austin, Texas. We bought $9,500 of office computers and monitors "
        "in 2024. Please calculate our 2026 business personal property tax."
    ),
    "🏭 Heavy Machinery (Human Approval)": (
        "Our manufacturing plant in Dallas, Texas acquired a $185,000 CNC machining center in 2024. "
        "Estimate our 2026 personal property tax and compliance obligations."
    ),
    "🚗 Sold Vehicle Appeal (Parallel + Review)": (
        "I want to appeal my 2026 personal property tax bill in Fairfax County, Virginia. "
        "I sold my 2021 Ford F-150 (original cost $42,000) in October 2025 before the January 1 lien date, "
        "but the county still billed me."
    ),
    "🏥 Nonprofit Exemption (Florida $25K)": (
        "Our 501(c)(3) nonprofit health clinic in Orlando, Florida has $22,000 in medical diagnostic equipment "
        "purchased in 2023. Do we qualify for a personal property tax exemption?"
    ),
    "❓ General Q&A (Fast Path)": (
        "What is the January 1 lien date in personal property taxation, and how do depreciation schedules work?"
    ),
}

with st.sidebar:
    st.title("🏛️ PropTax AI")
    st.caption("Personal Property Tax Agent powered by **LangGraph**")

    available_providers = detect_available_providers()
    provider_options = ["Auto", "Groq", "DeepSeek"]
    selected_provider = st.selectbox("LLM Provider", provider_options, index=0)

    if available_providers:
        st.success(f"Configured keys: {', '.join(available_providers)}")
    else:
        st.warning("No API key found in secrets or `.env`. Enter one below to run.")

    custom_api_key = st.text_input(
        "Optional API Key Override",
        type="password",
        placeholder="Uses secrets.toml / .env if blank",
        help="Optional: enter a Groq or DeepSeek key if not set in Streamlit secrets.",
    )

    auto_limit = st.slider(
        "Human Approval Tax Threshold ($)",
        min_value=500,
        max_value=10000,
        value=2500,
        step=250,
        help="Assessments with estimated tax at or above this limit pause for Senior Assessor approval.",
    )

    st.divider()
    st.subheader("📁 Case Threads (SQLite)")

    col_new, col_info = st.columns([1, 1])
    with col_new:
        if st.button("➕ New Case", use_container_width=True):
            new_id = f"ppt-case-{len(st.session_state.threads) + 1}-{uuid.uuid4().hex[:4]}"
            st.session_state.threads.append(new_id)
            st.session_state.active_thread = new_id
            st.rerun()

    selected_thread = st.selectbox(
        "Active Thread",
        st.session_state.threads,
        index=st.session_state.threads.index(st.session_state.active_thread),
    )
    if selected_thread != st.session_state.active_thread:
        st.session_state.active_thread = selected_thread
        st.rerun()

    st.divider()
    st.subheader("⚡ Try Sample Tax Scenarios")
    for label, prompt_text in SAMPLE_CASES.items():
        if st.button(label, use_container_width=True):
            st.session_state.queued_prompt = prompt_text
            st.rerun()


# ---------------------------------------------------------------------------
# Main Layout
# ---------------------------------------------------------------------------

st.header("Personal Property Tax (PPT) AI Agent")
st.caption(
    "LangGraph multi-agent workflow: **AI Intent Routing** • **3-Way Parallel Audit** • "
    "**Deterministic Depreciation Engine** • **Self-Critique Rewrite Loop** • "
    "**Human-in-the-Loop Assessor Gate** • **SQLite Checkpointing**"
)

tab_chat, tab_graph = st.tabs(["💬 Tax Agent Chatbot", "🕸️ LangGraph Workflow Architecture"])

with tab_graph:
    col_img, col_desc = st.columns([1.15, 1])
    with col_img:
        png_bytes = get_graph_diagram_png()
        if png_bytes:
            st.image(png_bytes, caption="Live Compiled LangGraph Topology", use_container_width=True)
        else:
            st.code(get_graph_mermaid_text(), language="mermaid")
    with col_desc:
        st.subheader("How Every LangGraph Feature Works Here")
        st.markdown(
            """
            | Mission 6 Feature | Implementation in PropTax AI |
            |---|---|
            | **Nodes & Edges** | 11 specialized tax nodes connected via deterministic & conditional edges |
            | **State & Reducers** | `conversation_history` persists across turns; `parallel_findings`, `revision_count`, & `trace` reset cleanly per turn |
            | **AI Conditional Routing** | `intake_and_triage` routes general Q&A to `quick_tax_advisor` (fast path) vs full audit for assessments, exemptions & appeals |
            | **Parallel Execution** | `parallel_dispatch` fans out concurrently to Situs/Lien Check, Valuation/Depreciation Engine, and Exemption/Compliance Audit |
            | **Cycles & Loops** | `review_draft` scores the determination (1–10) and loops back to `synthesize_and_draft` (up to 2 rewrites) if score < 8 |
            | **Checkpointing** | `SqliteSaver` persists case threads and paused approval states across Streamlit reruns |
            | **Human Approval** | `policy_gate` escalates high-tax, appeal, or major exemption cases to `interrupt()`, resuming via `Command(resume=...)` |
            """
        )

with tab_chat:
    thread_id = st.session_state.active_thread
    sync_interrupt_from_checkpoint(thread_id)
    history = load_thread_history(thread_id)
    artifacts = st.session_state.turn_artifacts.get(thread_id, [])

    if not history and thread_id not in st.session_state.pending_interrupt:
        st.info(
            "👋 Welcome! Ask any **Personal Property Tax** question, submit an asset for valuation & rendition, "
            "request an exemption review, or appeal a tax bill. You can also click a sample scenario in the sidebar."
        )

    # Render chat history paired with per-turn LangGraph execution cards
    assistant_idx = 0
    for msg in history:
        role = msg.get("role", "user")
        with st.chat_message(role):
            st.markdown(msg.get("content", ""))
            if role == "assistant" and assistant_idx < len(artifacts):
                render_execution_details(artifacts[assistant_idx])
                assistant_idx += 1

    # Render Human-in-the-Loop Assessor Approval Panel if graph is paused on interrupt()
    if thread_id in st.session_state.pending_interrupt:
        req = st.session_state.pending_interrupt[thread_id]
        val = req.get("valuation", {})
        with st.container(border=True):
            st.warning("⏸️ **Senior Tax Assessor Approval Required (LangGraph `interrupt()`)**")
            st.markdown(f"**Escalation Reason:** {req.get('reason')}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Intent", str(req.get("intent", "")).upper())
            m2.metric("Taxable Value", f"${val.get('taxable_value', 0):,.2f}")
            m3.metric("Estimated Tax", f"${val.get('estimated_tax', 0):,.2f}")
            m4.metric("Draft QA Score", f"{req.get('review_score', 0)}/10")

            with st.expander("Preview Draft Determination Pending Sign-Off", expanded=True):
                st.markdown(req.get("draft_response", ""))

            assessor_note = st.text_input(
                "Assessor Note / Adjustment Comment (optional)",
                key=f"note_{thread_id}",
                placeholder="e.g., Verified bill of sale; waive 2026 assessment.",
            )

            b1, b2, b3 = st.columns(3)
            decision_clicked = None
            if b1.button("✅ Approve Determination", type="primary", use_container_width=True):
                decision_clicked = "approve"
            if b2.button("📝 Approve with Note", use_container_width=True):
                decision_clicked = "adjust"
            if b3.button("❌ Reject / Request Docs", use_container_width=True):
                decision_clicked = "reject"

            if decision_clicked:
                config = build_run_config(thread_id, selected_provider, custom_api_key, auto_limit)
                with st.spinner("Resuming LangGraph workflow from checkpoint..."):
                    try:
                        resumed = tax_graph.invoke(
                            Command(resume={"decision": decision_clicked, "note": assessor_note}),
                            config,
                        )
                        st.session_state.pending_interrupt.pop(thread_id, None)
                        record_turn_artifact(thread_id, resumed)
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Error resuming workflow: {exc}")

    # Chat Input (disabled while waiting on human approval for this thread)
    is_paused = thread_id in st.session_state.pending_interrupt
    user_prompt = st.chat_input(
        "Waiting for Senior Assessor approval above..." if is_paused else "Describe your personal property tax case or question...",
        disabled=is_paused,
    )

    if not user_prompt and st.session_state.queued_prompt and not is_paused:
        user_prompt = st.session_state.queued_prompt
        st.session_state.queued_prompt = None

    if user_prompt:
        with st.chat_message("user"):
            st.markdown(user_prompt)

        config = build_run_config(thread_id, selected_provider, custom_api_key, auto_limit)
        with st.chat_message("assistant"):
            with st.spinner("Running LangGraph Personal Property Tax agents (triage → parallel checks → review)..."):
                try:
                    result = tax_graph.invoke({"user_query": user_prompt}, config)
                    if "__interrupt__" in result:
                        st.session_state.pending_interrupt[thread_id] = result["__interrupt__"][0].value
                    else:
                        record_turn_artifact(thread_id, result)
                    st.rerun()
                except Exception as exc:
                    st.error(
                        f"Could not run the tax agent: {exc}\n\n"
                        "Check that `GROQ_API_KEY` or `DEEPSEEK_API_KEY` is configured in Streamlit Secrets or `.env`."
                    )
