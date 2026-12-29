"""Three abstracted research workflows built atop Hybrid RAG, LangGraph agent, and FAIR memory."""

from src.workflows.deep_dive import run_deep_dive_workflow
from src.workflows.incremental_triage import run_incremental_triage_workflow
from src.workflows.report_synthesis import run_report_synthesis_workflow

__all__ = [
    "run_deep_dive_workflow",
    "run_incremental_triage_workflow",
    "run_report_synthesis_workflow",
]
