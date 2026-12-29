"""Unified Typer CLI for indexing, querying, workflows, FAIR memory export, evals, and MCP serving."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from mcp_server.server import ResearchMCPService
from mcp_server.server import main as serve_mcp_main
from src.agent.graph import ResearchAgent
from src.agent.style_auditor import audit_and_polish_style
from src.config import get_settings
from src.llm.client import build_llm_provider
from src.workflows import (
    run_deep_dive_workflow,
    run_incremental_triage_workflow,
    run_report_synthesis_workflow,
)
from src.workflows.docx_export import export_markdown_to_docx

app = typer.Typer(
    name="agentic-research-rag",
    help="Project-scoped Hybrid RAG, dual-layer FAIR SQLite memory, FastMCP server, and closed-loop LangGraph agent.",
    no_args_is_help=True,
)
console = Console()


def _build_service(
    workspace: Path | None = None,
    index_dir: Path | None = None,
    memory_db: Path | None = None,
) -> ResearchMCPService:
    overrides: dict[str, object] = {}
    if workspace is not None:
        overrides["workspace_data_dir"] = str(workspace)
    if index_dir is not None:
        overrides["index_dir"] = str(index_dir)
    if memory_db is not None:
        overrides["memory_db_path"] = str(memory_db)
    settings = get_settings(**overrides)
    return ResearchMCPService(settings=settings)


@app.command()
def index(
    workspace: Path | None = typer.Option(None, "--workspace", help="Override WORKSPACE_DATA_DIR."),
    index_dir: Path | None = typer.Option(None, "--index-dir", help="Override INDEX_DIR."),
    rebuild: bool = typer.Option(False, "--rebuild", help="Force full re-index instead of incremental update."),
) -> None:
    """Incrementally index the configured workspace (private or public sandbox)."""
    svc = _build_service(workspace=workspace, index_dir=index_dir)
    summary = svc.ensure_indexed(force_rebuild=rebuild)

    console.print(
        f"[bold green]Indexed workspace[/bold green] ({summary['workspace_mode']}): "
        f"{summary['total_projects']} projects, {summary['total_documents']} docs, "
        f"{summary['total_chunks']} chunks "
        f"(+{summary['added_or_updated']} updated, {summary['skipped_unchanged']} skipped, "
        f"-{summary['removed_documents']} removed)."
    )
    ocr_docs = summary.get("ocr_required_documents", [])
    if ocr_docs:
        console.print(
            f"[bold yellow]OCR warning:[/bold yellow] {len(ocr_docs)} scanned/image-only PDF(s) "
            "require visual or OCR extraction."
        )
    table = Table(title="Indexed Projects")
    table.add_column("Project ID", style="cyan")
    table.add_column("Docs", justify="right")
    table.add_column("Chunks", justify="right")
    table.add_column("OCR Req", justify="right")
    table.add_column("Formats")
    for proj in summary["projects"]:
        table.add_row(
            proj["project_id"],
            str(proj["doc_count"]),
            str(proj["chunk_count"]),
            str(proj.get("ocr_required_count", 0)),
            ", ".join(proj["doc_types"]),
        )
    console.print(table)


@app.command()
def query(
    question: str = typer.Argument(..., help="Research question or keyword query."),
    project: str | None = typer.Option(None, "--project", help="Restrict search to a single project_id."),
    profile: str | None = typer.Option(None, "--profile", help="Research profile: scientific_sdl | ai_vc_diligence."),
    lang: str | None = typer.Option(None, "--lang", help="Output language for live LLM runs: en | zh."),
    mode: str = typer.Option("hybrid", "--mode", help="Retrieval mode: hybrid | bm25 | dense."),
    top_k: int = typer.Option(5, "--top-k", help="Number of chunks to retrieve."),
    agent: bool = typer.Option(False, "--agent/--retrieve-only", help="Run full closed-loop LangGraph agent."),
) -> None:
    """Search project documents via Hybrid RAG or run the closed-loop LangGraph agent."""
    svc = _build_service()
    svc.ensure_indexed()

    if not agent:
        hits = svc.search_project_rag(query=question, project_id=project, top_k=top_k, mode=mode)
        if not hits:
            console.print("[yellow]No matching chunks found.[/yellow]")
            raise typer.Exit(code=0)
        for i, h in enumerate(hits, start=1):
            console.print(
                f"[bold cyan]{i}. {h['citation_tag']}[/bold cyan] "
                f"(score={h['score']}, tier={h.get('source_tier')}, scope={h.get('entity_scope')})"
            )
            console.print(f"   {h['text'][:240].replace(chr(10), ' ')}...")
        return

    llm = build_llm_provider(svc.settings)
    runner = ResearchAgent(svc, llm, max_retries=svc.settings.max_critic_retries)
    state = runner.run(
        query=question,
        project_id=project,
        profile=profile or svc.settings.research_profile,
        output_language=lang or svc.settings.output_language,
        top_k=top_k,
    )
    verdict = state.get("critic_verdict", {})
    console.print(state.get("draft_report", ""))
    console.print("")
    console.print(f"[bold]Critic:[/bold] {verdict.get('summary', '')}")
    console.print(f"[bold]Episodic Run ID:[/bold] {state.get('episodic_run_id', '')}")


@app.command("run-workflow")
def run_workflow(
    workflow: str = typer.Argument(..., help="Workflow name: deep-dive | report | triage."),
    project: str | None = typer.Option(None, "--project", help="Target project_id."),
    profile: str | None = typer.Option(None, "--profile", help="Research profile: ai_vc_diligence | scientific_sdl."),
    subsector: str | None = typer.Option(None, "--subsector", help="Optional AI stack sub-sector override."),
    lang: str | None = typer.Option(None, "--lang", help="Output language for live LLM runs: en | zh."),
    topic: str | None = typer.Option(None, "--topic", help="Custom research topic or question."),
    batch_dir: Path | None = typer.Option(None, "--batch-dir", help="Incremental batch folder for triage."),
    output: Path | None = typer.Option(None, "--output", help="Output path (.md or .docx)."),
    fmt: str = typer.Option("auto", "--format", help="Output format: auto | md | docx."),
) -> None:
    """Run Workflow A (deep-dive), B (report), or C (triage)."""
    svc = _build_service()
    svc.ensure_indexed()
    llm = build_llm_provider(svc.settings)
    active_profile = profile or svc.settings.research_profile
    active_lang = lang or svc.settings.output_language

    wf_key = workflow.strip().lower()
    if wf_key == "deep-dive":
        result = run_deep_dive_workflow(
            svc,
            llm,
            project_id=project,
            topic=topic,
            max_retries=svc.settings.max_critic_retries,
            profile_name=active_profile,
            output_language=active_lang,
            subsector=subsector,
        )
    elif wf_key == "report":
        result = run_report_synthesis_workflow(
            svc,
            llm,
            project_id=project,
            topic=topic,
            max_retries=svc.settings.max_critic_retries,
            profile_name=active_profile,
            output_language=active_lang,
            subsector=subsector,
        )
    elif wf_key == "triage":
        result = run_incremental_triage_workflow(svc, batch_dir=batch_dir)
    else:
        console.print(f"[red]Unknown workflow '{workflow}'. Choose: deep-dive | report | triage.[/red]")
        raise typer.Exit(code=2)

    if output is not None:
        use_docx = fmt.lower() == "docx" or (fmt.lower() == "auto" and output.suffix.lower() == ".docx")
        if use_docx:
            export_markdown_to_docx(result.markdown, output)
            console.print(f"[green]Saved institutional Word report to {output}[/green]")
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(result.markdown, encoding="utf-8")
            console.print(f"[green]Saved workflow report to {output}[/green]")
    else:
        console.print(result.markdown)


@app.command("audit-style")
def audit_style_cmd(
    file_path: Path = typer.Argument(..., help="Markdown report file to audit."),
    output: Path | None = typer.Option(None, "--output", help="Optional path to write polished copy."),
) -> None:
    """Run institutional style, anti-AI-slop, non-advocacy, and information-conservation audit."""
    if not file_path.exists():
        console.print(f"[red]File not found: {file_path}[/red]")
        raise typer.Exit(code=1)
    raw = file_path.read_text(encoding="utf-8")
    polished, report = audit_and_polish_style(raw, apply_safe_fixes=True, non_advocacy=True)

    table = Table(title=f"Style Audit: {file_path.name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value")
    table.add_row("Prose Words", str(report.word_count))
    table.add_row("Total Issues", str(report.total_issues))
    table.add_row("Issues by Class", str(report.counts_by_class))
    table.add_row("Issues by Rule", str(report.counts_by_rule))
    table.add_row("Em-Dash / 1k words", str(report.em_dash_per_1k))
    table.add_row("Semicolon / 1k words", str(report.semicolon_per_1k))
    table.add_row("Parenthetical / 1k words", str(report.parenthetical_per_1k))
    table.add_row("Information Conservation", "PASSED" if report.conservation_passed else "FAILED")
    table.add_row("Non-Advocacy Check", "PASSED" if report.non_advocacy_passed else "VIOLATION")
    table.add_row("Applied Safe Fixes", str(len(report.applied_fixes)))
    console.print(table)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(polished, encoding="utf-8")
        console.print(f"[green]Wrote polished copy to {output}[/green]")


@app.command("export-memory")
def export_memory(
    output: Path = typer.Option(Path("outputs/fair_memory.json"), "--output", help="Output FAIR JSON path."),
    project: str | None = typer.Option(None, "--project", help="Optional project scope filter."),
) -> None:
    """Export SQLite semantic and episodic memory as FAIR JSON."""
    svc = _build_service()
    envelope = svc.memory_store.export_fair_json(output_path=output, project_id=project)
    console.print(
        f"[green]Exported FAIR memory JSON[/green] to {output} "
        f"(semantic={envelope.semantic_count}, conflicts={envelope.conflict_count}, "
        f"episodic={envelope.episodic_count})."
    )


@app.command("eval")
def run_eval_cmd(
    output_dir: Path = typer.Option(Path("eval/results"), "--output-dir", help="Output folder for eval artifacts."),
) -> None:
    """Run all 4 reproducible quantitative benchmark suites."""
    from eval.run_eval import run_all_benchmarks

    report = run_all_benchmarks(output_dir=output_dir)
    console.print(f"[bold green]Evaluation complete.[/bold green] Artifacts saved to {output_dir}")
    console.print(json.dumps(report.model_dump(exclude={"longitudinal": {"details"}}), indent=2))


@app.command("serve-mcp")
def serve_mcp() -> None:
    """Start the FastMCP stdio server."""
    serve_mcp_main()


if __name__ == "__main__":
    app()
