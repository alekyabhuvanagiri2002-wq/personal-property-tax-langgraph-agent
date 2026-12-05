"""
Personal Property Tax AI Agent - LangGraph Workflow

Combines all Mission 6 LangGraph patterns into a domain-specific Taxation Agent:
1. Nodes & Edges: Modular tax workflow nodes
2. State & Reducers: Persistent multi-turn history + per-turn resettable trace/findings
3. AI Conditional Routing: Classifies intent (assessment, exemption, appeal, general_qa)
4. Parallel Execution: 3 concurrent checks (Situs/Ownership, Valuation/Depreciation, Compliance/Exemptions)
5. Cycles & Self-Review: LLM critic scores draft determination and loops back for rewrites
6. Checkpointing: SqliteSaver persists multi-turn threads and paused approvals across reruns
7. Human-in-the-Loop: Policy gate pauses high-impact assessments/appeals via interrupt() & Command(resume=...)
"""

import operator
import os
import sqlite3
from datetime import datetime
from typing import Annotated, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from ppt_calculator import calculate_personal_property_tax
from ppt_llm import get_llm

PASS_SCORE = 8
MAX_REVISIONS = 2
DEFAULT_AUTO_LIMIT = 2500.0


# ---------------------------------------------------------------------------
# Custom Reducers (accumulate within a turn or across turns cleanly)
# ---------------------------------------------------------------------------

def merge_list_with_reset(current: list | None, update: list | dict | None) -> list:
    if isinstance(update, dict) and update.get("__reset__"):
        return list(update.get("items", []))
    if update is None:
        return list(current or [])
    return list(current or []) + list(update)


def reset_or_add_int(current: int | None, update: int | dict | None) -> int:
    if isinstance(update, dict) and update.get("__reset__"):
        return int(update.get("value", 0))
    if update is None:
        return int(current or 0)
    return int(current or 0) + int(update)


# ---------------------------------------------------------------------------
# Graph State
# ---------------------------------------------------------------------------

class TaxAgentState(TypedDict):
    user_query: str
    conversation_history: Annotated[list[dict], operator.add]

    # Extracted case fields (preserved across follow-up turns)
    intent: str
    jurisdiction: str
    asset_category: str
    asset_description: str
    original_cost: float
    acquisition_year: int
    tax_year: int
    disposed_or_sold: bool
    entity_type: str
    claimed_issue: str

    # Per-turn workflow artifacts (reset on each new user turn)
    valuation_result: dict
    parallel_findings: Annotated[list[dict], merge_list_with_reset]
    draft_response: str
    review_score: int
    review_feedback: str
    revision_count: Annotated[int, reset_or_add_int]

    # Human-in-the-loop approval state
    needs_human_review: bool
    human_review_reason: str
    human_decision: str
    assessor_note: str

    # Final output & execution trace
    final_response: str
    outcome_status: str
    trace: Annotated[list[dict], merge_list_with_reset]


# ---------------------------------------------------------------------------
# Pydantic Schemas for Structured LLM Calls
# ---------------------------------------------------------------------------

class TaxCaseExtraction(BaseModel):
    intent: Literal["assessment", "exemption", "appeal", "general_qa"] = Field(
        description=(
            "Classify the request: 'assessment' for calculating/filing personal property tax on assets; "
            "'exemption' for requesting or checking eligibility for an exemption/abatement; "
            "'appeal' for disputing a tax bill, overvaluation, or taxing a sold/disposed asset; "
            "'general_qa' for general conceptual questions about personal property tax rules, deadlines, or schedules."
        )
    )
    jurisdiction: str = Field(
        description="State, county, or city mentioned (or carried over from prior context), e.g., 'Austin, Texas', 'Fairfax County, Virginia', or 'Standard US'."
    )
    asset_category: Literal[
        "computers_it",
        "vehicles",
        "machinery_equipment",
        "office_furniture",
        "boats_aircraft",
        "household_personal",
    ] = Field(description="Best matching tangible personal property asset class.")
    asset_description: str = Field(description="Short description of the personal property asset(s).")
    original_cost: float = Field(description="Total original acquisition cost or claimed value in USD. Use 0 if not applicable (e.g. general_qa).")
    acquisition_year: int = Field(description="Year the asset was acquired (e.g. 2023). Default to 2024 if unspecified.")
    tax_year: int = Field(description="Tax assessment year being discussed (e.g. 2026). Default to current year if unspecified.")
    disposed_or_sold: bool = Field(description="True if the taxpayer states the asset was sold, scrapped, or moved out before the Jan 1 lien date.")
    entity_type: Literal["individual", "business", "nonprofit", "agricultural", "veteran_senior"] = Field(
        description="Taxpayer entity type."
    )
    claimed_issue: str = Field(description="One-sentence summary of the specific tax question, filing need, or dispute.")


class DeterminationReview(BaseModel):
    score: int = Field(description="Quality score from 1 to 10 based on accuracy, clarity, and completeness.")
    feedback: str = Field(description="One concise actionable improvement if score < 8, else brief approval note.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _llm_from_config(config: RunnableConfig, temperature: float = 0.0, max_tokens: int = 650):
    cfg = (config or {}).get("configurable", {})
    return get_llm(
        provider_override=cfg.get("provider"),
        api_key_override=cfg.get("api_key"),
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _auto_limit_from_config(config: RunnableConfig) -> float:
    cfg = (config or {}).get("configurable", {})
    try:
        return float(cfg.get("auto_limit", DEFAULT_AUTO_LIMIT))
    except (TypeError, ValueError):
        return DEFAULT_AUTO_LIMIT


def _format_history(history: list[dict], limit: int = 6) -> str:
    if not history:
        return "None (first turn)."
    recent = history[-limit:]
    lines = []
    for msg in recent:
        role = msg.get("role", "user").upper()
        content = msg.get("content", "")
        lines.append(f"{role}: {content[:400]}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------------------------

def intake_and_triage(state: TaxAgentState, config: RunnableConfig) -> dict:
    """Extract structured Personal Property Tax case fields and route intent."""
    llm = _llm_from_config(config, temperature=0.0, max_tokens=500)
    extractor = llm.with_structured_output(TaxCaseExtraction)

    current_year = datetime.now().year
    prior_context = (
        f"Prior extracted state (carry forward unless the user changes it):\n"
        f"- jurisdiction: {state.get('jurisdiction') or 'unspecified'}\n"
        f"- asset_category: {state.get('asset_category') or 'machinery_equipment'}\n"
        f"- asset_description: {state.get('asset_description') or 'unspecified'}\n"
        f"- original_cost: {state.get('original_cost', 0)}\n"
        f"- acquisition_year: {state.get('acquisition_year', current_year - 1)}\n"
        f"- tax_year: {state.get('tax_year', current_year)}\n"
        f"- disposed_or_sold: {state.get('disposed_or_sold', False)}\n"
        f"- entity_type: {state.get('entity_type') or 'business'}\n"
    )

    prompt = (
        "You are a Personal Property Tax (PPT) Intake & Triage Specialist.\n"
        f"Current year is {current_year}.\n\n"
        f"Recent conversation:\n{_format_history(state.get('conversation_history', []))}\n\n"
        f"{prior_context}\n\n"
        f"Latest user message:\n{state['user_query']}\n\n"
        "Classify the intent and extract accurate case parameters. "
        "If the user is asking a follow-up 'what if' about the previous asset, keep intent as assessment/exemption/appeal "
        "and update only the changed parameters."
    )

    result = extractor.invoke(prompt)

    return {
        "intent": result.intent,
        "jurisdiction": result.jurisdiction,
        "asset_category": result.asset_category,
        "asset_description": result.asset_description,
        "original_cost": float(result.original_cost),
        "acquisition_year": int(result.acquisition_year),
        "tax_year": int(result.tax_year),
        "disposed_or_sold": bool(result.disposed_or_sold),
        "entity_type": result.entity_type,
        "claimed_issue": result.claimed_issue,
        "conversation_history": [{"role": "user", "content": state["user_query"]}],
        "valuation_result": {},
        "parallel_findings": {"__reset__": True, "items": []},
        "draft_response": "",
        "review_score": 0,
        "review_feedback": "",
        "revision_count": {"__reset__": True, "value": 0},
        "needs_human_review": False,
        "human_review_reason": "",
        "human_decision": "",
        "assessor_note": "",
        "final_response": "",
        "outcome_status": "",
        "trace": {
            "__reset__": True,
            "items": [
                {
                    "node": "intake_and_triage",
                    "status": "done",
                    "detail": (
                        f"Intent: `{result.intent}` | Asset: {result.asset_description} "
                        f"(${result.original_cost:,.0f}) | Jurisdiction: {result.jurisdiction}"
                    ),
                }
            ],
        },
    }


def quick_tax_advisor(state: TaxAgentState, config: RunnableConfig) -> dict:
    """Fast-path node for general Personal Property Tax Q&A."""
    llm = _llm_from_config(config, temperature=0.2, max_tokens=600)
    prompt = (
        "You are an expert Personal Property Tax (PPT) Advisor.\n"
        "Answer the user's question clearly and concisely with practical U.S. personal property tax context "
        "(lien dates, rendition filings, depreciation schedules, exemptions, situs).\n\n"
        f"Conversation context:\n{_format_history(state.get('conversation_history', []))}\n\n"
        f"Question: {state['user_query']}"
    )
    reply = llm.invoke(prompt)
    answer = reply.content.strip()

    return {
        "final_response": answer,
        "outcome_status": "Advisory Q&A Answered (Fast Path)",
        "conversation_history": [{"role": "assistant", "content": answer}],
        "trace": [
            {
                "node": "quick_tax_advisor",
                "status": "done",
                "detail": "Routed directly to fast-path advisory response (skipped heavy audit pipeline).",
            }
        ],
    }


def parallel_dispatch(state: TaxAgentState) -> dict:
    """Dispatcher node that fans out into 3 concurrent verification branches."""
    return {
        "trace": [
            {
                "node": "parallel_dispatch",
                "status": "done",
                "detail": "Fanning out to 3 parallel branches: Situs, Valuation, and Compliance.",
            }
        ]
    }


def check_situs_and_ownership(state: TaxAgentState, config: RunnableConfig) -> dict:
    """Parallel Branch 1: Verify tax situs, Jan 1 lien date ownership, and disposal proration."""
    llm = _llm_from_config(config, temperature=0.0, max_tokens=250)
    prompt = (
        "You are a Tax Situs & Lien Date Examiner. In 2-3 crisp bullet points, evaluate situs and ownership:\n"
        f"- Jurisdiction: {state['jurisdiction']}\n"
        f"- Tax Year: {state['tax_year']}\n"
        f"- Acquisition Year: {state['acquisition_year']}\n"
        f"- Disposed/Sold before lien date: {state['disposed_or_sold']}\n"
        f"- Asset: {state['asset_description']} ({state['asset_category']})\n"
        f"- Issue: {state['claimed_issue']}\n"
        "Focus on January 1 lien date status, rendition filing obligations, and disposal documentation needed."
    )
    reply = llm.invoke(prompt)
    finding = {
        "branch": "Situs & Lien Date Check",
        "summary": reply.content.strip(),
        "flag": "Removal/Proration Eligible" if state["disposed_or_sold"] else "Taxable Situs Confirmed",
    }
    return {
        "parallel_findings": [finding],
        "trace": [
            {
                "node": "check_situs_and_ownership",
                "status": "done",
                "detail": finding["flag"],
            }
        ],
    }


def compute_valuation_and_depreciation(state: TaxAgentState, config: RunnableConfig) -> dict:
    """Parallel Branch 2: Deterministic depreciation engine + LLM valuation explanation."""
    calc = calculate_personal_property_tax(
        asset_category=state["asset_category"],
        original_cost=state["original_cost"],
        acquisition_year=state["acquisition_year"],
        tax_year=state["tax_year"],
        jurisdiction_text=state["jurisdiction"],
        entity_type=state["entity_type"],
        disposed_or_sold=state["disposed_or_sold"],
        intent=state["intent"],
    )

    llm = _llm_from_config(config, temperature=0.0, max_tokens=220)
    prompt = (
        "You are a Personal Property Appraiser. Summarize these calculated figures in 2 concise sentences:\n"
        f"- Schedule: {calc['schedule_name']}\n"
        f"- Original Cost: ${calc['original_cost']:,.2f} (Age: {calc['asset_age_years']} yrs, Percent Good: {calc['percent_good']*100:.0f}%)\n"
        f"- Depreciated Assessed Value: ${calc['assessed_value']:,.2f}\n"
        f"- Exemption Applied: ${calc['exempt_amount']:,.2f} ({calc['exemption_reason']})\n"
        f"- Taxable Value: ${calc['taxable_value']:,.2f}\n"
        f"- Estimated Tax ({calc['effective_tax_rate_pct']}%): ${calc['estimated_tax']:,.2f}"
    )
    reply = llm.invoke(prompt)

    finding = {
        "branch": "Valuation & Depreciation Engine",
        "summary": reply.content.strip(),
        "flag": f"Est. Tax ${calc['estimated_tax']:,.2f} | Taxable ${calc['taxable_value']:,.2f}",
    }
    return {
        "valuation_result": calc,
        "parallel_findings": [finding],
        "trace": [
            {
                "node": "compute_valuation_and_depreciation",
                "status": "done",
                "detail": finding["flag"],
            }
        ],
    }


def audit_exemptions_and_compliance(state: TaxAgentState, config: RunnableConfig) -> dict:
    """Parallel Branch 3: Audit statutory exemptions, de minimis thresholds, and penalty risk."""
    llm = _llm_from_config(config, temperature=0.0, max_tokens=250)
    prompt = (
        "You are a Personal Property Tax Compliance & Exemption Auditor. In 2-3 crisp bullet points, assess:\n"
        f"- Intent: {state['intent']}\n"
        f"- Entity Type: {state['entity_type']}\n"
        f"- Asset Category: {state['asset_category']}\n"
        f"- Jurisdiction: {state['jurisdiction']}\n"
        f"- Original Cost: ${state['original_cost']:,.2f}\n"
        f"- Issue: {state['claimed_issue']}\n"
        "Identify applicable exemptions (household, de minimis, 501(c)(3) nonprofit, veteran/senior, ag) "
        "and common rendition/appeal documentation or late-filing penalty risks (e.g., 10% failure-to-render)."
    )
    reply = llm.invoke(prompt)
    finding = {
        "branch": "Exemption & Compliance Audit",
        "summary": reply.content.strip(),
        "flag": f"Entity: {state['entity_type']} | Intent: {state['intent']}",
    }
    return {
        "parallel_findings": [finding],
        "trace": [
            {
                "node": "audit_exemptions_and_compliance",
                "status": "done",
                "detail": finding["flag"],
            }
        ],
    }


def synthesize_and_draft(state: TaxAgentState, config: RunnableConfig) -> dict:
    """Fan-in node: Synthesize parallel findings + valuation into a taxpayer determination."""
    llm = _llm_from_config(config, temperature=0.1, max_tokens=700)
    calc = state.get("valuation_result", {})
    findings_text = "\n\n".join(
        f"### {f['branch']} ({f['flag']})\n{f['summary']}"
        for f in state.get("parallel_findings", [])
    )

    feedback_block = ""
    if state.get("review_feedback") and state.get("revision_count", 0) > 0:
        feedback_block = (
            f"\n\nIMPORTANT — PREVIOUS DRAFT REVIEW FEEDBACK (address this specifically):\n"
            f"{state['review_feedback']}"
        )

    prompt = (
        "You are a Senior Personal Property Tax Agent drafting an official, clear, taxpayer-friendly determination.\n"
        "Use ONLY the exact calculated numbers below (do not invent different tax amounts).\n\n"
        f"Intent: {state['intent'].upper()}\n"
        f"Jurisdiction: {state['jurisdiction']}\n"
        f"Asset: {state['asset_description']} ({state['asset_category']})\n"
        f"Tax Year: {state['tax_year']} | Entity: {state['entity_type']}\n\n"
        "CALCULATED TAX SCHEDULE:\n"
        f"- Schedule: {calc.get('schedule_name', 'N/A')}\n"
        f"- Original Cost: ${calc.get('original_cost', 0):,.2f}\n"
        f"- Percent Good: {calc.get('percent_good', 0)*100:.0f}%\n"
        f"- Assessed Value: ${calc.get('assessed_value', 0):,.2f}\n"
        f"- Exemption Applied: ${calc.get('exempt_amount', 0):,.2f} ({calc.get('exemption_reason', 'None')})\n"
        f"- Taxable Value: ${calc.get('taxable_value', 0):,.2f}\n"
        f"- Estimated Tax ({calc.get('effective_tax_rate_pct', 0)}%): ${calc.get('estimated_tax', 0):,.2f}\n"
        f"- Potential Tax Reduction/Savings: ${calc.get('potential_savings', 0):,.2f}\n\n"
        f"PARALLEL AUDIT FINDINGS:\n{findings_text}\n"
        f"{feedback_block}\n\n"
        "Structure your response with:\n"
        "1. **Executive Determination** (clear bottom-line answer)\n"
        "2. **Valuation & Tax Breakdown** (concise numbers)\n"
        "3. **Compliance & Next Steps** (actionable filing/appeal/exemption steps and required documents)"
    )

    reply = llm.invoke(prompt)
    draft = reply.content.strip()
    attempt_num = state.get("revision_count", 0) + 1

    return {
        "draft_response": draft,
        "revision_count": 1,
        "trace": [
            {
                "node": "synthesize_and_draft",
                "status": "done",
                "detail": f"Drafted determination v{attempt_num}.",
            }
        ],
    }


def review_draft(state: TaxAgentState, config: RunnableConfig) -> dict:
    """Quality-assurance node that scores the draft determination and checks math consistency."""
    llm = _llm_from_config(config, temperature=0.0, max_tokens=250)
    reviewer = llm.with_structured_output(DeterminationReview)
    calc = state.get("valuation_result", {})

    prompt = (
        "Review this Personal Property Tax determination draft for accuracy, clarity, and completeness.\n"
        f"Verify it matches these exact calculated figures: "
        f"Assessed Value=${calc.get('assessed_value', 0):,.2f}, "
        f"Taxable Value=${calc.get('taxable_value', 0):,.2f}, "
        f"Estimated Tax=${calc.get('estimated_tax', 0):,.2f}.\n"
        "Score 8-10 if accurate, well-structured, and actionable. Score <8 if numbers conflict, "
        "next steps are vague, or statutory reasoning is missing.\n\n"
        f"DRAFT:\n{state['draft_response']}"
    )
    result = reviewer.invoke(prompt)

    return {
        "review_score": int(result.score),
        "review_feedback": result.feedback,
        "trace": [
            {
                "node": "review_draft",
                "status": "done",
                "detail": f"Quality Score: {result.score}/10 — {result.feedback}",
            }
        ],
    }


def policy_gate(state: TaxAgentState, config: RunnableConfig) -> dict:
    """Pure Python statutory/policy gate deciding whether a Human Senior Assessor must approve."""
    auto_limit = _auto_limit_from_config(config)
    calc = state.get("valuation_result", {})
    est_tax = float(calc.get("estimated_tax", 0.0))
    savings = float(calc.get("potential_savings", 0.0))
    cost = float(state.get("original_cost", 0.0))
    intent = state.get("intent", "assessment")

    reasons = []
    if est_tax >= auto_limit:
        reasons.append(f"Estimated tax (${est_tax:,.2f}) meets/exceeds ${auto_limit:,.2f} auto-approval limit")
    if cost >= 100000:
        reasons.append(f"High-value asset (${cost:,.0f} original cost >= $100,000)")
    if intent == "appeal" and (savings >= 500 or state.get("disposed_or_sold")):
        reasons.append(f"Tax appeal/removal review (potential adjustment ${savings:,.2f})")
    if intent == "exemption" and cost >= 15000:
        reasons.append(f"Statutory exemption verification for ${cost:,.0f} property")

    needs_human = len(reasons) > 0
    reason_text = "; ".join(reasons) if needs_human else f"Within automated approval threshold (< ${auto_limit:,.2f})"

    return {
        "needs_human_review": needs_human,
        "human_review_reason": reason_text,
        "trace": [
            {
                "node": "policy_gate",
                "status": "waiting" if needs_human else "done",
                "detail": ("Escalated to Senior Assessor: " if needs_human else "Auto-Cleared: ") + reason_text,
            }
        ],
    }


def human_assessor_approval(state: TaxAgentState) -> dict:
    """Pause execution via LangGraph interrupt() until the human assessor reviews and decides."""
    calc = state.get("valuation_result", {})
    resume_payload = interrupt(
        {
            "reason": state["human_review_reason"],
            "intent": state["intent"],
            "jurisdiction": state["jurisdiction"],
            "asset_description": state["asset_description"],
            "valuation": calc,
            "draft_response": state["draft_response"],
            "review_score": state["review_score"],
        }
    )

    if isinstance(resume_payload, dict):
        decision = resume_payload.get("decision", "approve")
        note = resume_payload.get("note", "").strip()
    else:
        decision = str(resume_payload)
        note = ""

    return {
        "human_decision": decision,
        "assessor_note": note,
        "trace": [
            {
                "node": "human_assessor_approval",
                "status": "done",
                "detail": f"Senior Assessor decision: `{decision}`" + (f" ({note})" if note else ""),
            }
        ],
    }


def finalize_determination(state: TaxAgentState) -> dict:
    """Attach final governance stamp and save assistant response to conversation history."""
    if not state.get("needs_human_review"):
        stamp = "Auto-Approved (Within Statutory Policy Threshold)"
        decision_banner = f"> **Status:** {stamp}"
    else:
        decision = state.get("human_decision", "approve")
        note = state.get("assessor_note", "")
        if decision == "approve":
            stamp = "Approved by Senior Tax Assessor"
        elif decision == "adjust":
            stamp = "Approved with Assessor Adjustment"
        else:
            stamp = "Rejected / Additional Documentation Required"
        decision_banner = f"> **Status:** {stamp}" + (f"\n> **Assessor Note:** {note}" if note else "")

    if state.get("human_decision") == "reject":
        final_text = (
            f"{decision_banner}\n\n"
            "This determination has been placed on hold by the Senior Tax Assessor pending additional supporting "
            "documentation (e.g., bill of sale, IRS Form 4562 / fixed asset ledger, or 501(c)(3) determination letter).\n\n"
            f"---\n### Preliminary Draft (Held)\n{state['draft_response']}"
        )
    else:
        final_text = f"{decision_banner}\n\n{state['draft_response']}"

    return {
        "final_response": final_text,
        "outcome_status": stamp,
        "conversation_history": [{"role": "assistant", "content": final_text}],
        "trace": [
            {
                "node": "finalize_determination",
                "status": "done",
                "detail": stamp,
            }
        ],
    }


# ---------------------------------------------------------------------------
# Conditional Edge Routers
# ---------------------------------------------------------------------------

def route_by_intent(state: TaxAgentState) -> str:
    if state.get("intent") == "general_qa":
        return "quick_tax_advisor"
    return "parallel_dispatch"


def check_draft_quality(state: TaxAgentState) -> str:
    if state.get("review_score", 0) >= PASS_SCORE:
        return "proceed"
    if state.get("revision_count", 0) >= MAX_REVISIONS:
        return "proceed"
    return "rewrite"


def route_approval(state: TaxAgentState) -> str:
    if state.get("needs_human_review"):
        return "ask_human"
    return "finalize"


# ---------------------------------------------------------------------------
# Build & Compile Graph
# ---------------------------------------------------------------------------

def _get_checkpointer():
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ppt_tax_agent.sqlite")
    try:
        conn = sqlite3.connect(db_path, check_same_thread=False)
        return SqliteSaver(conn)
    except Exception:
        return MemorySaver()


def build_tax_graph():
    builder = StateGraph(TaxAgentState)

    builder.add_node("intake_and_triage", intake_and_triage)
    builder.add_node("quick_tax_advisor", quick_tax_advisor)
    builder.add_node("parallel_dispatch", parallel_dispatch)
    builder.add_node("check_situs_and_ownership", check_situs_and_ownership)
    builder.add_node("compute_valuation_and_depreciation", compute_valuation_and_depreciation)
    builder.add_node("audit_exemptions_and_compliance", audit_exemptions_and_compliance)
    builder.add_node("synthesize_and_draft", synthesize_and_draft)
    builder.add_node("review_draft", review_draft)
    builder.add_node("policy_gate", policy_gate)
    builder.add_node("human_assessor_approval", human_assessor_approval)
    builder.add_node("finalize_determination", finalize_determination)

    builder.add_edge(START, "intake_and_triage")
    builder.add_conditional_edges(
        "intake_and_triage",
        route_by_intent,
        {
            "quick_tax_advisor": "quick_tax_advisor",
            "parallel_dispatch": "parallel_dispatch",
        },
    )
    builder.add_edge("quick_tax_advisor", END)

    # 3-way parallel fan-out & fan-in
    builder.add_edge("parallel_dispatch", "check_situs_and_ownership")
    builder.add_edge("parallel_dispatch", "compute_valuation_and_depreciation")
    builder.add_edge("parallel_dispatch", "audit_exemptions_and_compliance")
    builder.add_edge("check_situs_and_ownership", "synthesize_and_draft")
    builder.add_edge("compute_valuation_and_depreciation", "synthesize_and_draft")
    builder.add_edge("audit_exemptions_and_compliance", "synthesize_and_draft")

    # Self-review rewrite cycle
    builder.add_edge("synthesize_and_draft", "review_draft")
    builder.add_conditional_edges(
        "review_draft",
        check_draft_quality,
        {
            "rewrite": "synthesize_and_draft",
            "proceed": "policy_gate",
        },
    )

    # Human-in-the-loop gate
    builder.add_conditional_edges(
        "policy_gate",
        route_approval,
        {
            "ask_human": "human_assessor_approval",
            "finalize": "finalize_determination",
        },
    )
    builder.add_edge("human_assessor_approval", "finalize_determination")
    builder.add_edge("finalize_determination", END)

    return builder.compile(checkpointer=_get_checkpointer())


tax_graph = build_tax_graph()
