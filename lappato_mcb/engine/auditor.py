# ╔═════════════════════════════════════════════════════════════════════════════
# ║ SCRIPT    lappato_mcb/engine/auditor.py
# ║ FUNCTION  The audit cycle orchestrator (class LAPPATO_MCB): detection ->
# ║           query rendering -> concurrent, rate-limited keyword retrieval ->
# ║           expansion (semantic search, citation chasing) -> relevance gate,
# ║           deduplication and scoring -> optional reranking -> cards, log
# ║           and metrics. Runs once (sync or async) or as a daemon thread.
# ╚═════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import asyncio
import threading
import traceback
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any

from ..detection import STATUSES, Detection, detect
from ..foundation.concurrency import offload, run_sync
from ..foundation.errors import InvalidArgumentError
from ..foundation.settings import RerankerSettings, Settings, get_settings
from ..foundation.structured_logging import get_logger
from ..foundation.tracing import span
from ..retrieval.corpus import CorpusCache, CorpusGateway, Ranking
from ..retrieval.reranking import Reranker, apply_reranker, audit_metadata
from ..retrieval.scoring import ScoreWeights, query_coverage, score_hit
from ..retrieval.screening import is_retraction_related, mark_copy
from ..semantic import (
    EmbeddingReranker,
    SemanticScorer,
    active_scorer,
    gate_mode,
    needs_model,
    passes_gate,
)
from ..sources import FetchOutcome, FetchRequest, Gateway, OnlineGateway, fetch_in_order
from ..sources.base import RETRACTION_MARKERS
from ..sources.http import shared_client
from . import cards as render
from . import expansion as expand
from .artefacts import ArtefactWriter, RunArtefacts, iter_jsonl, last_recorded_cycle
from .harvest import HarvestState, paper_key
from .metrics import CycleMetrics, MetaLogWriter
from .queries import load_context, render_query

_LOG = get_logger("engine")
# Hit keys copied into a paper row only when the source set them.
_OPTIONAL_ROW_KEYS = (*RETRACTION_MARKERS, "kind", "engine", "relation", "seed", "source_score")

# ******************************************************************************
# ** CYCLE RESULT
# ******************************************************************************


@dataclass(frozen=True)
class CycleReport:
    """What one cycle produced.

    Attributes:
        cycle: Cycle number within this instance.
        run_tag: Run tag.
        offline: Whether the corpus replaced the network.
        detections: Outcome of every detector, in manifest order.
        cards: One card per active weakness.
        metrics: The meta-log row of the cycle.
        stopped: True when ``stop()`` interrupted the retrieval.
    """

    cycle: int
    run_tag: str
    offline: bool
    detections: list[Detection]
    cards: list[dict[str, Any]]
    metrics: dict[str, Any]
    stopped: bool = False

    @property
    def active_weaknesses(self) -> list[str]:
        """Ids of the active weaknesses: detected ones and structural reminders."""
        return [d.weakness for d in self.detections if d.active]

    @property
    def detected(self) -> list[str]:
        """Ids of the weaknesses whose evidence crossed a threshold (measured)."""
        return [d.weakness for d in self.detections if d.status == "detected"]

    @property
    def reminders(self) -> list[str]:
        """Ids of the structural weaknesses (always listed, never measured)."""
        return [d.weakness for d in self.detections if d.status == "reminder"]

    @property
    def status_counts(self) -> dict[str, int]:
        """Number of detectors per status (every key of ``STATUSES``)."""
        return {status: sum(d.status == status for d in self.detections) for status in STATUSES}

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable view."""
        return {
            "cycle": self.cycle, "run_tag": self.run_tag, "offline": self.offline,
            "stopped": self.stopped, "active_weaknesses": self.active_weaknesses,
            "detected": self.detected, "reminders": self.reminders,
            "status_counts": self.status_counts,
            "detections": [d.to_dict() for d in self.detections],
            "cards": self.cards, "metrics": self.metrics,
        }


@dataclass
class _WeaknessPlan:
    """Per-weakness working state inside one cycle."""

    weakness: dict
    detection: Detection
    queries: list[str]
    requests: list[FetchRequest]
    raw_hits: dict[str, int]
    papers: list[tuple[str, dict]] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    answered: int = 0
    order: int = 0
    previous_card: dict | None = None
    skipped: bool = False
    semantic_text: str = ""
    expansion: list[FetchRequest] = field(default_factory=list)
    expansion_answered: int = 0
    expansion_skipped: int = 0
    expansion_failed: int = 0
    expansion_done: list[str] = field(default_factory=list)
    expansion_seeds: list[str] = field(default_factory=list)

    @property
    def relevance_texts(self) -> list[str]:
        """Texts a paper is compared with: the weakness's queries and its semantic query."""
        return [*self.queries, self.semantic_text] if self.semantic_text else list(self.queries)

    @property
    def origin(self) -> str:
        """``detected``, ``composite`` or ``reminder``: why the papers were searched."""
        return "composite" if self.detection.composite else self.detection.status


# ******************************************************************************
# ** AUDITOR
# ******************************************************************************


class LAPPATO_MCB:
    """Audit an ML pipeline's evidence files and retrieve targeted literature.

    Every keyword argument left as None takes its value from the
    configuration (``foundation/defaults.toml`` and user overrides).

    Args:
        project_root: Folder containing ``checkpoints/`` (created if needed).
        manifest: Weakness entries; defaults to ``engine.default_domain``.
        run_tag: Prefix of the output files; required with a custom manifest.
        poll_interval: Seconds between daemon cycles.
        offline: Search the local corpus instead of the network.
        corpus_path: Corpus file (default ``checkpoints/corpus.jsonl``).
        fp_tau: Title-similarity threshold for deduplication.
        score_weights: Weights of the local relevance score.
        http_max_retries: Retries per failed request.
        reranker: Optional object satisfying :class:`Reranker`; without one,
            the installed embedding model reranks when ``[semantic] rerank``
            is true.
        reranker_weight: Blend weight of the reranker.
        reranker_floor: Additive mode: reranker scores below are ignored.
        blend_mode: ``"additive"`` or ``"rrf"``.
        stages: Stage switches, e.g. ``{"search": False}`` (see ``[stages]``).
        settings: Base settings instead of the process-wide ones.
        gateway: Custom source backend (tests, alternative transports).

    Raises:
        InvalidArgumentError: A custom manifest without ``run_tag``.
        ConfigurationError: An override is invalid (e.g. unknown blend mode).

    Example:
        >>> from lappato_mcb import LAPPATO_MCB, manifests
        >>> manifest, tag = manifests.get("timeseries")
        >>> report = LAPPATO_MCB(".", manifest=manifest, run_tag=tag, offline=True).run_once()
        >>> report.active_weaknesses  # doctest: +SKIP
    """

    def __init__(
        self,
        project_root: str | Path,
        manifest: Sequence[dict] | None = None,
        run_tag: str | None = None,
        poll_interval: float | None = None,
        *,
        offline: bool = False,
        corpus_path: str | Path | None = None,
        fp_tau: float | None = None,
        score_weights: ScoreWeights | None = None,
        http_max_retries: int | None = None,
        reranker: Reranker | None = None,
        reranker_weight: float | None = None,
        reranker_floor: float | None = None,
        blend_mode: str | None = None,
        stages: Mapping[str, bool] | None = None,
        settings: Settings | None = None,
        gateway: Gateway | None = None,
    ):
        self._settings = _instance_settings(
            settings or get_settings(),
            poll_interval=poll_interval, fp_tau=fp_tau, score_weights=score_weights,
            http_max_retries=http_max_retries, reranker_weight=reranker_weight,
            reranker_floor=reranker_floor, blend_mode=blend_mode, stages=stages,
        )
        s = self._settings
        self._manifest, self._run_tag = _resolve_manifest(manifest, run_tag, s)
        self._root = Path(project_root)
        self._artefacts = RunArtefacts.for_project(self._root, self._run_tag, s)
        self._checkpoints = self._artefacts.checkpoints
        self._offline = bool(offline)
        self._cache = CorpusCache(
            Path(corpus_path) if corpus_path else self._checkpoints / s.paths.corpus_filename,
            Ranking.from_settings(s.corpus, s.reranker.rrf_k),
        )
        self._gateway = gateway
        self._weights = ScoreWeights.from_settings(s)
        wants_model = (needs_model(s, offline=bool(offline))
                       or (reranker is None and s.semantic.rerank and s.stages.rerank))
        self._scorer: SemanticScorer | None = active_scorer(s) if wants_model else None
        self._gate = gate_mode(s, self._scorer)
        self._rerank_settings = s.reranker
        if reranker is None and self._scorer is not None and s.semantic.rerank:
            reranker = EmbeddingReranker(self._scorer)
            # rank fusion: the benchmark of docs/reranker_benchmark_phase05.md found the
            # additive blend discards a reranker on another scale
            self._rerank_settings = RerankerSettings("rrf", 1.0, 0.0, s.reranker.rrf_k)
        self._reranker = reranker
        self._reranker_audit = audit_metadata(reranker) if reranker is not None else {}

        self._writer = ArtefactWriter(self._artefacts)
        self._meta = MetaLogWriter(self._artefacts.meta_log, tuple(s.sources))
        self._state = HarvestState(s.dedup.jaccard_tau, s.screening.retracted)
        self._prior_keys = self._state.seed(iter_jsonl(self._artefacts.papers_jsonl))

        # cycle numbers continue those already recorded under this run tag, so
        # separate processes (CLI, MCP and GUI audits) do not all write cycle 1
        self._cycle_offset = last_recorded_cycle(self._artefacts)
        self._cycle_n = self._cycle_offset
        self._cycle_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # **************************************************************************
    # ** PUBLIC SURFACE
    # **************************************************************************

    @property
    def artefacts(self) -> RunArtefacts:
        """Paths of the files this instance writes."""
        return self._artefacts

    @property
    def settings(self) -> Settings:
        """Effective settings of this instance (base + constructor overrides)."""
        return self._settings

    @property
    def run_tag(self) -> str:
        """Prefix of the output files."""
        return self._run_tag

    def run_once(self) -> CycleReport:
        """Run one complete cycle on the current evidence and wait for it.

        Returns:
            The cycle report (also written to the files in ``artefacts``).
        """
        return run_sync(self.arun_once)

    async def arun_once(self) -> CycleReport:
        """Async :meth:`run_once`; network requests to different hosts overlap."""
        with self._cycle_lock:
            self._cycle_n += 1
            cycle = self._cycle_n
        if cycle == 1 and self._settings.stages.write_log:
            await offload(self._writer.append_log, self._banner())
        return await self._run_cycle(cycle)

    def start(self) -> None:
        """Start the daemon thread (no-op when already running)."""
        if self.is_running():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._daemon, name=f"lappato_mcb-{self._run_tag}", daemon=True)
        self._thread.start()

    def stop(self, *, timeout: float | None = None) -> None:
        """Stop the daemon; a cycle in progress stops before its next request.

        Args:
            timeout: Seconds to wait for the thread (default ``engine.stop_timeout_s``).
        """
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=self._settings.engine.stop_timeout_s if timeout is None else timeout)
        self._thread = None

    def is_running(self) -> bool:
        """True while the daemon thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    # **************************************************************************
    # ** DAEMON LOOP
    # ** One event loop per cycle; a failing cycle is logged and the loop goes on.
    # **************************************************************************

    def _daemon(self) -> None:
        stages = self._settings.stages
        try:
            if stages.write_log:
                self._writer.append_log(self._banner())
            while not self._stop.is_set():
                with self._cycle_lock:
                    self._cycle_n += 1
                    cycle = self._cycle_n
                try:
                    asyncio.run(self._run_cycle(cycle))
                except Exception:
                    _LOG.exception("cycle failed", extra={"event": "cycle_error", "run_tag": self._run_tag, "cycle": cycle})
                    if stages.write_log:
                        self._writer.append_log(render.note_markdown(
                            "⚠️  Cycle crashed", f"```\n{traceback.format_exc()}\n```"))
                self._stop.wait(self._settings.engine.poll_interval_s)
            if stages.write_log:
                self._writer.append_log(self._stop_banner())
        except Exception:  # last line of defence: the host pipeline must not die
            _LOG.exception("daemon failed", extra={"event": "daemon_error", "run_tag": self._run_tag})

    # **************************************************************************
    # ** ONE CYCLE
    # **************************************************************************

    async def _run_cycle(self, cycle: int) -> CycleReport:
        s = self._settings
        started = datetime.now()
        metrics = CycleMetrics(cycle=cycle, ts_started_iso=started.isoformat(timespec="seconds"))
        with span("engine.cycle", run_tag=self._run_tag, cycle=cycle, offline=self._offline) as trace:
            context, problems = load_context(self._checkpoints, self._run_tag, s.paths)
            for problem in problems:
                self._note("⚠️  Context file failed to parse",
                           f"```\n{problem}\n```\nQuery placeholders stay empty until the file is fixed.")
            detections = await offload(detect, self._manifest, self._checkpoints, s)
            self._note_rejected_evidence(detections)
            plans = self._plan(detections, context)
            metrics.n_active_weaknesses = len(plans)
            metrics.n_queries_executed = sum(len(p.queries) for p in plans) if s.stages.search else 0

            sections: dict[str, list[str]] = {"detected": [], "reminder": []}
            cards: list = []
            stopped = False
            async with aclosing(self._fetch_all([r for p in plans for r in p.requests])) as answers:
                for plan in plans:
                    async for request, outcome in _take(answers, len(plan.requests)):
                        self._absorb(plan, request, outcome, metrics, cycle)
                    stopped = stopped or plan.answered < len(plan.requests)
            if not stopped:
                self._plan_expansion(plans, metrics)
                async with aclosing(self._fetch_all([r for p in plans for r in p.expansion])) as answers:
                    for plan in plans:
                        async for request, outcome in _take(answers, len(plan.expansion)):
                            self._absorb(plan, request, outcome, metrics, cycle, expansion=True)
                        stopped = stopped or plan.expansion_answered < len(plan.expansion)
            for plan in plans:
                self._screen_late_copies(plan, metrics)
                card, lines = await self._finalise(plan, cycle)
                cards.append((plan.order, card))
                sections[plan.detection.status].extend(lines)
            cards = [card for _, card in sorted(cards, key=lambda oc: oc[0])]
            self._note_budget(metrics)

            row = metrics.finalise()
            await offload(self._persist_cycle, cycle, started, detections, sections, row)
            trace.update(n_active=len(plans), n_papers=metrics.n_papers_kept, stopped=stopped)
        return CycleReport(cycle, self._run_tag, self._offline, detections, cards, row, stopped)

    def _plan(self, detections: list[Detection], context: dict) -> list[_WeaknessPlan]:
        """Render queries and fetch requests of every active weakness.

        Weaknesses detected from evidence (composite rules included) are
        planned before structural reminders: a paper returned for both is
        kept once, so it goes to the measured weakness. Reminders are not
        searched under ``[engine] reminder_search = "never"``, nor under
        ``"once"`` after a complete search that returned at least one hit.
        """
        s = self._settings
        plans = []
        for order, (weakness, detection) in enumerate(zip(self._manifest, detections)):
            if not detection.active:
                continue
            previous = self._writer.last_cards.get(weakness["id"])
            skipped = detection.status == "reminder" and _skip_reminder(s.engine.reminder_search, previous)
            queries = [
                render_query(q, context, run_tag=self._run_tag, weakness=weakness, severity=detection.severity)
                for q in weakness.get("queries") or []
            ]
            sources = _sources_for(weakness, s)
            requests = [
                FetchRequest(src, q, s.sources[src].max_results)
                for q in queries for src in sources
            ] if s.stages.search and not skipped else []
            plans.append(_WeaknessPlan(weakness, detection, queries, requests,
                                       raw_hits={src: 0 for src in s.enabled_sources()},
                                       order=order, previous_card=previous, skipped=skipped,
                                       semantic_text=expand.semantic_query(weakness, queries)))
        plans.sort(key=lambda p: p.detection.status == "reminder")  # stable: manifest order kept
        return plans

    def _plan_expansion(self, plans: list[_WeaknessPlan], metrics: CycleMetrics) -> None:
        """Expansion requests of every weakness searched this cycle (``[expansion]``)."""
        e = self._settings.expansion
        if not (e.enabled and self._settings.stages.search):
            return
        for plan in plans:
            if not plan.requests or plan.skipped:
                continue
            if e.weaknesses == "detected" and plan.detection.status == "reminder":
                continue
            previous = (plan.previous_card or {}).get("expansion") or {}
            plan.expansion, plan.expansion_skipped, plan.expansion_seeds = expand.requests_for(
                plan.weakness, [p for _, p in plan.papers], self._settings,
                set(previous.get("completed") or []), previous.get("seeds") or [], plan.queries)
            metrics.n_expansion_requests += len(plan.expansion)

    async def _fetch_all(self, requests: list[FetchRequest]) -> AsyncIterator[tuple[FetchRequest, FetchOutcome]]:
        if not requests:
            return
        async for item in fetch_in_order(
            requests, self._backend(),
            concurrent=self._settings.engine.concurrent_sources,
            should_stop=self._stop.is_set,
        ):
            yield item

    def _backend(self) -> Gateway:
        if self._gateway is not None:
            return self._gateway
        if self._offline:
            exact = {n for n, src in self._settings.sources.items() if src.replay == "exact"}
            return CorpusGateway(self._cache, self._settings.corpus.search_k, exact_sources=exact,
                                 scorer=self._scorer if self._settings.corpus.ranking == "hybrid" else None)
        return OnlineGateway(self._settings)

    def _absorb(self, plan: _WeaknessPlan, request: FetchRequest, outcome: FetchOutcome,
                metrics: CycleMetrics, cycle: int, *, expansion: bool = False) -> None:
        """Count, gate, deduplicate and score the hits of one answered request.

        Keyword hits are compared with the query that found them; expansion
        hits (semantic search, citations) with every query of the weakness.
        The gate is lexical (share of query words in title and abstract, per
        source) or semantic (similarity with the active model).
        """
        s = self._settings
        if expansion:
            plan.expansion_answered += 1
            if outcome.error:
                plan.expansion_failed += 1
            else:
                plan.expansion_done.append(expand.request_key(request))
        else:
            plan.answered += 1
        plan.raw_hits[request.source] = plan.raw_hits.get(request.source, 0) + len(outcome.hits)
        metrics.add_source_hits(request.source, len(outcome.hits))
        metrics.add_credits(outcome.credits, outcome.credits_remaining)
        if outcome.error:
            metrics.add_source_error(request.source)
        texts = plan.queries if expansion and plan.queries else [request.query]
        floor = s.sources[request.source].coverage_floor(s.screening.min_query_coverage) \
            if request.source in s.sources else s.screening.min_query_coverage
        how = expand.found_by(s, request.source)
        for hit in outcome.hits:
            coverage, best = max(((query_coverage(t, hit, settings=s), t) for t in texts), key=lambda ct: ct[0])
            similarity = (self._scorer.similarity(plan.relevance_texts, hit)
                          if self._scorer is not None else None)
            relevant = passes_gate(self._gate, coverage, floor, similarity, s.semantic.min_similarity)
            # Retraction notices reach admit() even off-topic, so their twins are still screened.
            if not relevant and not is_retraction_related(hit):
                metrics.n_off_query_blocked += 1
                continue
            if not self._state.admit(request.source, hit, metrics):
                continue
            if not relevant:
                metrics.n_off_query_blocked += 1
                continue
            hit["lappato_score"] = max(score_hit(t, hit, self._weights, settings=s) for t in texts)
            hit["lappato_query_coverage"] = coverage
            hit["lappato_matched_query"] = best
            hit["lappato_found_by"] = how
            if similarity is not None:
                hit["lappato_semantic_similarity"] = similarity
            metrics.n_papers_kept += 1
            if expansion:
                metrics.n_expansion_kept += 1
            metrics.mark_first_paper()
            plan.papers.append((request.source, hit))
            plan.rows.append(self._paper_row(cycle, plan, request, hit))

    def _screen_late_copies(self, plan: _WeaknessPlan, metrics: CycleMetrics) -> None:
        """Drop or flag kept papers whose retracted twin arrived after them."""
        policy = self._settings.screening.retracted
        if policy == "keep" or not len(self._state.retracted_works) or not plan.papers:
            return
        papers, rows = [], []
        for (source, hit), row in zip(plan.papers, plan.rows):
            reason = self._state.retracted_copy(hit)
            if reason and policy == "drop":
                metrics.n_papers_kept -= 1
                metrics.n_retracted_blocked += 1
                continue
            if reason:
                mark_copy(hit, reason)
                row.update(retracted=True, retraction_source=hit["retraction_source"])
            papers.append((source, hit))
            rows.append(row)
        plan.papers, plan.rows = papers, rows

    async def _finalise(self, plan: _WeaknessPlan, cycle: int) -> tuple[dict, list[str]]:
        """Rerank, sort and turn one weakness into a card and a log section."""
        s = self._settings
        contributed = False
        if self._reranker is not None and s.stages.rerank and plan.papers:
            contributed = apply_reranker([p for _, p in plan.papers], self._reranker, self._rerank_settings)
        plan.papers.sort(key=lambda sp: float(sp[1].get("lappato_score", 0.0)), reverse=True)
        weakness_id = plan.weakness["id"]
        card = render.build_card(
            weakness=plan.weakness, detection=plan.detection, cycle=cycle, run_tag=self._run_tag,
            queries=plan.queries, raw_hits_by_source=plan.raw_hits, papers=plan.papers,
            previous_card=plan.previous_card,
            prior_keys=self._prior_keys.get(weakness_id, set()),
            paper_keys={paper_key(p) for _, p in plan.papers},
            top_n=s.engine.card_top_papers,
            harvest_complete=plan.answered == len(plan.requests),
            reranker=self._reranker_block(contributed),
            searched=bool(plan.requests),
        )
        card["relevance_gate"] = self._gate_block()
        if plan.expansion or plan.expansion_skipped or (plan.previous_card or {}).get("expansion"):
            previous = (plan.previous_card or {}).get("expansion", {}).get("completed") or []
            card["expansion"] = {
                "requests": len(plan.expansion),
                "answered": plan.expansion_answered,
                "failed": plan.expansion_failed,
                "skipped_as_done": plan.expansion_skipped,
                "seeds": plan.expansion_seeds or list((plan.previous_card or {}).get("expansion", {})
                                                      .get("seeds") or []),
                "completed": list(dict.fromkeys([*previous, *plan.expansion_done])),
                "papers_kept": {how: sum(p.get("lappato_found_by") == how for _, p in plan.papers)
                                for how in ("keyword", "semantic", "citation")},
                # found by meaning but below top_papers: the local score counts shared words
                "semantic_papers": [render.top_paper(src, p) for src, p in plan.papers[s.engine.card_top_papers:]
                                    if p.get("lappato_found_by") == "semantic"],
            }
        note = ""
        if plan.skipped and s.stages.search:
            note = render.skipped_search_note(s.engine.reminder_search, plan.previous_card)
            if plan.previous_card:
                # The latest card keeps the papers of the cycle that searched; this one points to it.
                card["literature_from_cycle"] = plan.previous_card.get("cycle")
                card["top_papers"] = list(plan.previous_card.get("top_papers") or [])
        else:
            await offload(self._store, plan.rows, card)
        lines = render.weakness_markdown(
            plan.weakness, plan.detection, plan.papers,
            top_n=s.engine.log_top_papers, abstract_chars=s.engine.log_abstract_chars,
            searched=s.stages.search, search_note=note,
        )
        return card, lines

    # **************************************************************************
    # ** OUTPUT HELPERS
    # **************************************************************************

    def _paper_row(self, cycle: int, plan: _WeaknessPlan, request: FetchRequest, hit: dict) -> dict:
        return {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "cycle": cycle,
            "run_tag": self._run_tag,
            "weakness": plan.weakness["id"],
            "origin": plan.origin,
            "source": request.source,
            "query": request.query,
            "found_by": hit.get("lappato_found_by", "keyword"),
            "query_coverage": hit.get("lappato_query_coverage", 1.0),
            **({"semantic_similarity": hit["lappato_semantic_similarity"]}
               if "lappato_semantic_similarity" in hit else {}),
            **{k: hit.get(k, d) for k, d in (("id", ""), ("doi", ""), ("title", ""), ("abstract", ""),
                                              ("year", ""), ("url", ""), ("venue", ""),
                                              ("cited_by_count", 0))},
            **{k: hit[k] for k in _OPTIONAL_ROW_KEYS if hit.get(k)},
        }

    def _store(self, rows: list[dict], card: dict) -> None:
        """Write one weakness's papers, corpus rows and card (worker thread)."""
        stages = self._settings.stages
        if stages.write_papers:
            self._writer.append_papers(rows)
        if stages.record_corpus and not self._offline:
            self._cache.record_many(rows)
        self._writer.record_card(card, persist=stages.write_cards)

    def _persist_cycle(self, cycle: int, started: datetime, detections: list[Detection],
                       sections: dict[str, list[str]], row: dict) -> None:
        stages = self._settings.stages
        if stages.write_log:
            evidence = sorted({w["evidence"] for w in self._manifest if w.get("evidence")})
            visible = [(name, (self._checkpoints / name).exists()) for name in evidence]
            self._writer.append_log(render.cycle_markdown(cycle, started, visible, detections, sections))
        if stages.write_meta_log:
            self._meta.append(row)

    def _gate_block(self) -> dict[str, Any]:
        s = self._settings
        block: dict[str, Any] = {"mode": self._gate}
        if self._gate != "semantic":
            block["min_query_coverage"] = s.screening.min_query_coverage
        if self._gate != "lexical":
            block["min_similarity"] = s.semantic.min_similarity
        if self._scorer is not None:
            block["model"] = self._scorer.model
        return block

    def _note_budget(self, metrics: CycleMetrics) -> None:
        """Warn once per cycle when a service reports less than a tenth of its daily credits left."""
        if self._offline or self._gateway is not None or metrics.credits_remaining is None:
            return
        for host, u in shared_client(self._settings.http).usage().items():
            if u.get("remaining") is not None and u.get("limit") and u["remaining"] < 0.1 * u["limit"]:
                hours = f"; it refills in {u['reset_s'] / 3600:.1f} h" if u.get("reset_s") else ""
                self._note(
                    "⚠️  Credit budget nearly used up",
                    f"`{host}` reports {u['remaining']} of {u['limit']} credits left today{hours}. "
                    "Requests it refuses (HTTP 429) return no papers. Without an API key the budget "
                    "is shared by every client behind the same IP address; a free OpenAlex key has "
                    "its own: set `[sources.OpenAlex] api_key` (or LAPPATO_MCB__SOURCES__OPENALEX__API_KEY).")

    def _reranker_block(self, contributed: bool) -> dict[str, Any] | None:
        if self._reranker is None:
            return None
        r = self._rerank_settings
        return {
            "configured": True,
            "contributed": bool(contributed),
            "blend_mode": r.blend_mode,
            "weight": r.weight,
            "floor": r.floor if r.blend_mode == "additive" else None,
            **self._reranker_audit,
        }

    def _note_rejected_evidence(self, detections: list[Detection]) -> None:
        """One log note per evidence file that detection refused to read."""
        by_file: dict[str, tuple[list[str], list[str]]] = {}
        for d in detections:
            if d.input_problems and d.evidence:
                problems, weaknesses = by_file.setdefault(d.evidence, (d.input_problems, []))
                weaknesses.append(d.weakness)
        for name, (problems, weaknesses) in by_file.items():
            self._note(
                "⚠️  Evidence file rejected",
                f"`{name}` was not read by any detector:\n"
                + "".join(f"- {p}\n" for p in problems)
                + f"\nWeaknesses kept inactive: {', '.join(weaknesses)}. "
                + "`lappato-mcb validate-evidence` shows the expected columns.",
            )

    def _note(self, heading: str, body: str) -> None:
        _LOG.warning(heading, extra={"event": "note", "run_tag": self._run_tag, "detail": body})
        if self._settings.stages.write_log:
            self._writer.append_log(render.note_markdown(heading, body))

    def _banner(self) -> str:
        s = self._settings
        mode = "OFFLINE (replay-from-corpus)" if self._offline else f"ONLINE ({' + '.join(s.enabled_sources())})"
        return render.start_banner(self._run_tag, s.engine.poll_interval_s, len(self._manifest), mode)

    def _stop_banner(self) -> str:
        stats = self._state.titles.stats
        per_source = "  ·  ".join(
            f"unique {src} ids: {len(self._state.seen_ids.get(src, set()))}"
            for src in self._settings.enabled_sources()
        )
        return (
            f"\n---\n_LAPPATO_MCB stopped {datetime.now():%Y-%m-%d %H:%M:%S}_  ·  "
            f"cycles run: {self._cycle_n - self._cycle_offset}  ·  {per_source}  ·  "
            f"trigram dedup: {stats['duplicates_blocked']} blocked / {stats['unique_kept']} kept "
            f"(rate {stats['dedup_rate'] * 100:.1f}%, τ={stats['tau']:.2f})\n"
        )


# ******************************************************************************
# ** CONSTRUCTION HELPERS
# ******************************************************************************


def _instance_settings(base: Settings, **kw: Any) -> Settings:
    """Fold constructor keyword arguments into a settings copy."""
    overrides: dict[str, Any] = {}

    def put(section: str, key: str, value: Any) -> None:
        if value is not None:
            overrides.setdefault(section, {})[key] = value

    put("engine", "poll_interval_s", None if kw["poll_interval"] is None else float(kw["poll_interval"]))
    put("dedup", "jaccard_tau", None if kw["fp_tau"] is None else float(kw["fp_tau"]))
    put("http", "max_retries", None if kw["http_max_retries"] is None else max(0, int(kw["http_max_retries"])))
    put("reranker", "weight", None if kw["reranker_weight"] is None else float(kw["reranker_weight"]))
    put("reranker", "floor", None if kw["reranker_floor"] is None else float(kw["reranker_floor"]))
    put("reranker", "blend_mode", kw["blend_mode"])
    if kw["score_weights"] is not None:
        overrides["scoring"] = {f.name: getattr(kw["score_weights"], f.name) for f in fields(ScoreWeights)}
    if kw["stages"]:
        overrides["stages"] = dict(kw["stages"])
    return base.with_overrides(overrides) if overrides else base


def _resolve_manifest(manifest: Sequence[dict] | None, run_tag: str | None,
                      settings: Settings) -> tuple[list[dict], str]:
    if manifest is None:
        from ..manifests import get as get_manifest

        default_manifest, default_tag = get_manifest(settings.engine.default_domain)
        return list(default_manifest), run_tag or default_tag
    if not run_tag:
        raise InvalidArgumentError(
            "run_tag is required with a custom manifest",
            hint="Use manifests.get(domain), which returns (manifest, run_tag).",
        )
    return list(manifest), run_tag


def _skip_reminder(policy: str, previous: dict | None) -> bool:
    """Whether a structural reminder is left unsearched this cycle (``[engine] reminder_search``)."""
    if policy == "always":
        return False
    if policy == "never":
        return True
    if not previous or previous.get("status") != "reminder" or not previous.get("harvest_complete"):
        return False
    # A search that failed or found nothing is tried again; cards older than 2.3.0 lack "searched".
    return bool(previous.get("searched", True)) and int(previous.get("n_raw_hits") or 0) > 0


def _sources_for(weakness: dict, settings: Settings) -> list[str]:
    """Sources a weakness asks for (enabled ones only), in configuration order."""
    requested = set(weakness.get("sources") or settings.general_sources())
    return [name for name in settings.enabled_sources() if name in requested]


async def _take(stream: AsyncIterator, n: int) -> AsyncIterator:
    """Yield at most ``n`` items of ``stream`` (fewer if it ends early)."""
    for _ in range(n):
        try:
            yield await anext(stream)
        except StopAsyncIteration:
            return


__all__ = ["CycleReport", "LAPPATO_MCB"]
