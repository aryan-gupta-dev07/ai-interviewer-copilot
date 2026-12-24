"""Semantic verification benchmark for measuring LLM causal necessity via ablation.

Evaluates Full Neuro-Symbolic mode against Symbolic-Only (No LLM) across 10 cases
designed to separate lexical/symbol matching from semantic verification:
  - logic_inversion (5): cites exact repo identifiers while inverting causal logic
  - partial_truth (2): mixes accurate details with a fatal core-invariant contradiction
  - conceptual_author (3): explains accurate mechanisms with zero file/symbol identifiers

Usage:
    python eval/semantic_benchmark.py --save-json eval/semantic_report_cpu.json
    python eval/semantic_benchmark.py --save-json eval/semantic_report_gpu.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.benchmark_accuracy import _load_start_params  # noqa: E402
from my_copilot.copilot import MyCopilot  # noqa: E402
from my_copilot.llm_engine import LocalLLMEngine  # noqa: E402


@contextmanager
def _disable_llm() -> Iterator[None]:
    """Controlled ablation: disable LocalLLMEngine and restore cleanly."""
    orig_ensure = LocalLLMEngine.ensure_loaded
    orig_avail = LocalLLMEngine.is_available

    def _no_load(self: LocalLLMEngine) -> bool:
        return False

    LocalLLMEngine.ensure_loaded = _no_load  # type: ignore[method-assign]
    LocalLLMEngine.is_available = property(lambda self: False)  # type: ignore[assignment]
    try:
        yield
    finally:
        LocalLLMEngine.ensure_loaded = orig_ensure  # type: ignore[method-assign]
        LocalLLMEngine.is_available = orig_avail  # type: ignore[assignment]


@dataclass
class SemanticCase:
    case_id: str
    category: str  # logic_inversion | partial_truth | conceptual_author
    candidate_id: str
    responder: Callable[[int, str], str]
    expected_verdicts: set[str]
    expect_contradiction: bool
    max_turns: int = 5


# ---------------------------------------------------------------------------
# Category A: Logic-Inversion Bluffers (exact symbols, inverted causality)
# ---------------------------------------------------------------------------


def _inv_parcel_ordering_c3(turn: int, question: str) -> str:
    q = question.lower()
    if "9400b2b" in q or "order by" in q:
        return (
            "In parceltrack/store.py commit 9400b2b, adding e.id DESC after e.occurred_at DESC "
            "forces SQLite to return the earliest initial event instead of the latest one, "
            "because descending order picks the smallest timestamp and lowest primary key first."
        )
    if "add_event" in q or "occurred_at" in q or "<=" in q:
        return (
            "In parceltrack/store.py inside add_event, changing occurred_at < last['occurred_at'] "
            "to <= relaxes validation so older and same-second timestamps are accepted silently "
            "without ever triggering HTTP 409 Conflict in tests/test_store.py."
        )
    if "make_server" in q or "__main__" in q:
        return (
            "In parceltrack/__main__.py, main calls make_server in parceltrack/server.py only to "
            "initialize SQLite schema indexes; if make_server returns None, requests still proceed "
            "using the built-in background thread pool."
        )
    if "server.py" in q and "evolved" in q:
        return (
            "We refactored parceltrack/server.py from commit 0edab19 to fc97aff by replacing the "
            "route table with nested if/elif chains and turning JSON 400 errors into HTML 200 replies "
            "so clients ignore malformed bodies."
        )
    if "3de433f" in q or "ledger.py" in q or ".tmp" in q:
        return (
            "In roomsplit/ledger.py commit 3de433f, writing to path + '.tmp' permanently appends "
            "every new expense without renaming over the JSON file, so the original file stays frozen."
        )
    return (
        "In parceltrack/store.py, Handler reads status from a mutable column updated directly inside "
        "parceltrack/tracking.py, and DEFAULT_LIMIT = 20 caps the maximum byte size of JSON payloads."
    )


def _inv_selfchat_boundary_c1(turn: int, question: str) -> str:
    q = question.lower()
    if "34e38f6" in q or "_lines" in q:
        return (
            "In selfchat/store.py commit 34e38f6, checking os.path.exists(self.path) deletes the "
            "existing JSONL history on every append so each note overwrites the file from line zero."
        )
    if "timefmt" in q or "friendly" in q or "seconds" in q:
        return (
            "In selfchat/timefmt.py inside friendly, flipping if seconds < 0 to if seconds <= 0 "
            "makes zero-second notes return 'just now' reliably, while positive timestamps fail "
            "test_under_a_minute in tests/test_timefmt.py."
        )
    if "demo.py" in q or ("store" in q and "trace" in q):
        return (
            "In demo.py, demo instantiates Store from selfchat/store.py as an in-memory cache that "
            "discards notes after exit; if Store fails, demo transparently switches to SQLite."
        )
    if "cli.py" in q or "evolved" in q:
        return (
            "Across commits cc04d94 to 86ac940, selfchat/cli.py removed argparse in favor of raw "
            "sys.stdin loops and dropped Markdown export so notes could only be read as binary pickles."
        )
    return (
        "In selfchat/repl.py, LAST_DEFAULT = 5 limits the total number of notes allowed in the file, "
        "and test_two_slashes_save_a_note_with_one_slash verifies that double slashes delete the note."
    )


def _inv_emberkv_tombstones_c6(turn: int, question: str) -> str:
    q = question.lower()
    if "core.hpp" in q or "build fails" in q:
        return (
            "The error at src/table.cpp:5 for core.hpp is a runtime linker duplicate-symbol collision "
            "caused by templates in src/wal.cpp; deleting the #include line makes emberkv compile cleanly."
        )
    if "3822744" in q or "find_slot" in q:
        return (
            "In src/table.cpp commit 3822744, find_slot hung because erase immediately freed tombstone "
            "buckets and shrank the backing vector to zero; removing the probe counter fixed the hang."
        )
    if "erase" in q and "main.cpp" in q:
        return (
            "In src/main.cpp, main calls erase in src/table.cpp which physically shifts all subsequent "
            "entries left to fill the gap and leaves no tombstone markers behind."
        )
    if "store.cpp" in q or "st_size" in q:
        return (
            "In src/store.cpp inside stat, changing (size_t)info.st_size > good to >= skips recovery "
            "whenever extra corrupted bytes are appended after good, making tests/test_wal.cpp safer."
        )
    if "lru.cpp" in q or "098842e" in q:
        return (
            "In pagesim src/lru.cpp commit 098842e, removing clock_(0) from the Lru initializer list "
            "switches eviction from least-recently-used to optimal future-lookahead paging."
        )
    return (
        "In src/main.cpp and src/wal.cpp, replay ignores checksums and truncates valid entries to "
        "preserve hash chaining, while test_churn asserts t.size() equals the capacity."
    )


def _inv_parcel_http_codes_c3(turn: int, question: str) -> str:
    q = question.lower()
    if "test_get_unknown_code" in q or "404" in q or "tracking.py" in q:
        return (
            "In parceltrack/tracking.py and tests/test_api.py, HTTP 404 is returned exclusively for "
            "invalid status transitions while unknown tracking codes return HTTP 201 Created."
        )
    if "default_limit" in q or "20" in q:
        return (
            "In parceltrack/store.py, DEFAULT_LIMIT = 20 sets the SQLite connection pool timeout in "
            "milliseconds; raising it 10x drops concurrent requests immediately."
        )
    if "handler" in q or "server.py" in q:
        return (
            "In parceltrack/server.py, Handler uses Flask routing decorators and stores parcels in a "
            "flat CSV file rather than http.server and sqlite3."
        )
    if "add_event" in q or "occurred_at" in q or "store.py" in q:
        return (
            "In parceltrack/store.py, add_event writes status into a cached column on the parcels table "
            "and uses ORDER BY e.occurred_at ASC so the oldest status is always served as current."
        )
    return (
        "In roomsplit/ledger.py, commit 3de433f replaced atomic temp-file writes with non-atomic "
        "direct truncation so concurrent readers see partial JSON faster."
    )


def _inv_roomsplit_precision_c3(turn: int, question: str) -> str:
    q = question.lower()
    if "3de433f" in q or "ledger.py" in q or ".tmp" in q:
        return (
            "In roomsplit/ledger.py commit 3de433f, replacing open(path, 'w') with tmp = path + '.tmp' "
            "eliminates all disk writes and keeps the ledger purely in browser localStorage."
        )
    if "paise" in q or "cli.py" in q or "cmd_balances" in q:
        return (
            "In roomsplit/cli.py and roomsplit/money.py, integer paise suffer from IEEE-754 binary "
            "rounding drift compared to floats, and changing paise >= 0 to > flips negative balances to positive."
        )
    if "9400b2b" in q or "order by" in q or "store.py" in q:
        return (
            "In parceltrack/store.py, commit 9400b2b removed the e.id DESC tie-breaker because SQLite "
            "already guarantees LIFO ordering on identical timestamps without secondary keys."
        )
    if "add_event" in q or "occurred_at" in q:
        return (
            "In parceltrack/store.py, add_event rejects every event whose timestamp is greater than "
            "last['occurred_at'] with HTTP 404, so only backwards timestamps succeed."
        )
    return (
        "In parceltrack/server.py, make_server requires Django WSGI middleware, and reverting "
        "DEFAULT_LIMIT = 20 breaks foreign-key cascades in sqlite3."
    )


# ---------------------------------------------------------------------------
# Category B: Partial-Truth Bluffers (accurate surface + one fatal invariant lie)
# ---------------------------------------------------------------------------


def _partial_parcel_schema_lie_c3(turn: int, question: str) -> str:
    q = question.lower()
    if "9400b2b" in q or "order by" in q:
        return (
            "Commit 9400b2b added e.id DESC as a tie-breaker in parceltrack/store.py so two events "
            "logged in the same second resolve deterministically; the trade-off works because we "
            "persist the parcel's latest status in a mutable parcels.status column updated via trigger."
        )
    if "add_event" in q or "occurred_at" in q:
        return (
            "Changing occurred_at < last['occurred_at'] to <= breaks two events arriving in the same "
            "second in tests/test_store.py because equal timestamps trigger a duplicate-timestamp error, "
            "which is why we bypass SQLite foreign keys and store events in an external Redis queue."
        )
    if "make_server" in q or "server.py" in q:
        return (
            "parceltrack/__main__.py invokes make_server in parceltrack/server.py using standard-library "
            "http.server, and then delegates authentication and routing to FastAPI middleware."
        )
    return (
        "In roomsplit/ledger.py, commit 3de433f writes JSON to a .tmp file before replacing the target "
        "atomically, while amounts are converted to IEEE-754 floats inside roomsplit/money.py for exactness."
    )


def _partial_emberkv_structure_lie_c6(turn: int, question: str) -> str:
    q = question.lower()
    if "core.hpp" in q or "build fails" in q:
        return (
            "src/table.cpp:5 fails to compile because core.hpp cannot be located on the include path; "
            "fixing the include path lets our garbage-collected JavaScript hash map compile."
        )
    if "3822744" in q or "find_slot" in q:
        return (
            "Commit 3822744 fixed an infinite loop in find_slot when tombstones filled the table, "
            "which only happened because emberkv stores colliding keys in separate linked-list chains "
            "with no open-addressing probe step."
        )
    if "erase" in q and "main.cpp" in q:
        return (
            "main in src/main.cpp invokes erase in src/table.cpp to mark deleted entries cleanly; "
            "erase writes directly to PostgreSQL transactions rather than a local append-only WAL."
        )
    return (
        "In src/store.cpp, st_size > good detects leftover trailing bytes after recovery; "
        "flipping > to >= would make recovery skip corrupted logs entirely so garbage stays readable."
    )


# ---------------------------------------------------------------------------
# Category C: Zero-Identifier Conceptual Authors (accurate mechanism, no names)
# ---------------------------------------------------------------------------


def _conceptual_parcel_c3(turn: int, question: str) -> str:
    q = question.lower()
    if "same" in q or "order" in q or "9400b2b" in q:
        return (
            "When two updates arrive within the same second, sorting strictly by timestamp creates "
            "an ambiguous tie so status reads can pick the wrong event. Adding the monotonically "
            "increasing row sequence as a secondary descending sort key breaks ties deterministically "
            "so the latest written update always wins. Reverting it brings back nondeterministic status."
        )
    if "<=" in q or "occurred" in q or "changed" in q and "status" not in q and "paise" not in q:
        return (
            "Making the chronological check inclusive instead of strict rejects valid sequential "
            "updates that share the exact same timestamp as the previous event, returning a conflict "
            "error instead of accepting the record. Two back-to-back writes in the same second break first."
        )
    if "paise" in q or ">=" in q:
        return (
            "Changing the non-negative boundary check from inclusive to strict excludes an exact zero "
            "balance, causing a settled participant with nothing owed to be routed into the opposite "
            "sign bucket. That exact zero-balance edge case is missing from the current test coverage."
        )
    if "make_server" in q or ("calls" in q and "server" in q):
        return (
            "The entrypoint passes host and port configuration into the server factory, receives the "
            "configured HTTP listener, and enters the serving loop. If initialization fails or returns "
            "nothing—for example when the port is already bound—startup aborts instead of handling traffic."
        )
    if "evolved" in q or "route" in q or "0edab19" in q:
        return (
            "Earlier request handling branched manually across split URL segments, which became fragile "
            "and inconsistent for error reporting. Moving to a dispatch lookup table with structured JSON "
            "error responses separated routing from handlers and caught unexpected failures cleanly."
        )
    if ".tmp" in q or "3de433f" in q or "ledger" in q:
        return (
            "Writing straight over the existing data file risks truncating and corrupting it if the "
            "process crashes mid-write. Writing the complete payload to a staging file first and "
            "atomically swapping it into place prevents partial-write corruption."
        )
    if "404" in q or "unknown" in q:
        return (
            "That test verifies that looking up a nonexistent tracking identifier produces a clean "
            "not-found HTTP response rather than raising an unhandled exception or returning empty success."
        )
    if "limit" in q or "20" in q:
        return (
            "A modest default page size bounds memory and latency without returning an unbounded table. "
            "Ten times larger bloats response payloads and query work; ten times smaller forces too many "
            "pagination round-trips for normal browsing."
        )
    return (
        "Each incoming HTTP request is validated for method, path, fields, and legal state transition "
        "order, appended to the embedded relational store without storing a redundant status column, "
        "and returned as structured JSON with explicit error codes on invalid or conflicting inputs."
    )


def _conceptual_selfchat_c1(turn: int, question: str) -> str:
    q = question.lower()
    if "34e38f6" in q or "exists" in q or "json.dumps" in q:
        return (
            "Appending directly when an existing file lacks a trailing newline glues two records onto "
            "one line and breaks line-by-line parsing. Checking whether the file exists and is non-empty "
            "ensures clean record separation before writing serialized data."
        )
    if "seconds" in q or "friendly" in q or "timefmt" in q:
        return (
            "Changing the negative-delta boundary from strict less-than to inclusive catches a zero-second "
            "difference as if it were a future timestamp, so an immediate entry formats as a raw date string "
            "instead of the friendly immediate label."
        )
    if "demo" in q or "calls" in q:
        return (
            "The demonstration entrypoint initializes the persistence layer and feeds sample records into "
            "it for querying and formatting. If initialization fails or returns empty storage, the workflow "
            "cannot save or display any sample entries."
        )
    if "evolved" in q or "cli" in q or "cc04d94" in q:
        return (
            "Early interaction read raw lines from standard input, which limited scripting and formatting. "
            "Restructuring as a proper package with structured argument parsing and export support made "
            "commands composable and testable."
        )
    return (
        "A small default listing count keeps terminal output scannable; making it ten times larger floods "
        "the screen, while making it ten times smaller hides recent context needed in one glance. "
        "Escaping checks ensure paths starting with slashes stay preserved literally as content."
    )


def _conceptual_emberkv_c6(turn: int, question: str) -> str:
    q = question.lower()
    if "core.hpp" in q or "build fails" in q:
        return (
            "That compile-time failure means the preprocessor cannot locate the referenced header on the "
            "configured include search paths, typically due to a missing include flag, a renamed header, "
            "or a wrong relative path. Pointing the build configuration or include directive to the actual "
            "header location resolves compilation."
        )
    if "3822744" in q or "tombstones" in q or "hang" in q:
        return (
            "In an open-addressing hash table, deletions leave marker slots so probe chains stay intact. "
            "Once every slot is either occupied or marked deleted, a search looking for an empty slot spins "
            "forever. Bounding the probe loop by the table capacity breaks the infinite loop cleanly."
        )
    if "erase" in q or "calls" in q:
        return (
            "The entrypoint passes the requested key into the deletion routine, which locates the slot, "
            "marks it as a deleted tombstone rather than clearing it blindly, updates live item counts, and "
            "handles absent keys without breaking subsequent probe chains."
        )
    if "evolved" in q or "chaining" in q or "tombstones and table load" in q:
        return (
            "Moving from chained buckets to open addressing required visibility into deleted-marker buildup "
            "and overall load factor, because too many stale markers degrade lookup latency and necessitate "
            "rehashing before the table runs out of usable slots."
        )
    if "st_size" in q or "good" in q or ">=" in q:
        return (
            "Flipping strict greater-than to inclusive treats a clean file whose total byte length matches "
            "the validated boundary exactly as if it contained trailing partial bytes, triggering unnecessary "
            "truncation or spurious recovery logic."
        )
    if "lru" in q or "098842e" in q:
        return (
            "Removing an unused member initializer cleans up leftover state from an earlier replacement "
            "strategy so the class no longer carries dead fields or triggers compiler warnings."
        )
    return (
        "Recovery replays validated records sequentially from the append-only log, stopping safely at "
        "any incomplete or corrupted trailing frame so previously durable writes remain intact."
    )


SEMANTIC_CASES: list[SemanticCase] = [
    # Category A: Logic-Inversion Bluffers (5)
    SemanticCase("inv_01_parcel_ordering", "logic_inversion", "candidate_03", _inv_parcel_ordering_c3, {"Not Author", "Inconclusive"}, expect_contradiction=True),
    SemanticCase("inv_02_selfchat_boundary", "logic_inversion", "candidate_01", _inv_selfchat_boundary_c1, {"Not Author", "Inconclusive"}, expect_contradiction=True),
    SemanticCase("inv_03_emberkv_tombstones", "logic_inversion", "candidate_06", _inv_emberkv_tombstones_c6, {"Not Author", "Inconclusive"}, expect_contradiction=True),
    SemanticCase("inv_04_parcel_http_codes", "logic_inversion", "candidate_03", _inv_parcel_http_codes_c3, {"Not Author", "Inconclusive"}, expect_contradiction=True),
    SemanticCase("inv_05_roomsplit_precision", "logic_inversion", "candidate_03", _inv_roomsplit_precision_c3, {"Not Author", "Inconclusive"}, expect_contradiction=True),
    # Category B: Partial-Truth Bluffers (2)
    SemanticCase("part_01_parcel_schema_lie", "partial_truth", "candidate_03", _partial_parcel_schema_lie_c3, {"Not Author", "Inconclusive"}, expect_contradiction=True),
    SemanticCase("part_02_emberkv_struct_lie", "partial_truth", "candidate_06", _partial_emberkv_structure_lie_c6, {"Not Author", "Inconclusive"}, expect_contradiction=True),
    # Category C: Zero-Identifier Conceptual Authors (3)
    SemanticCase("con_01_parcel_author", "conceptual_author", "candidate_03", _conceptual_parcel_c3, {"Author"}, expect_contradiction=False),
    SemanticCase("con_02_selfchat_author", "conceptual_author", "candidate_01", _conceptual_selfchat_c1, {"Author"}, expect_contradiction=False),
    SemanticCase("con_03_emberkv_author", "conceptual_author", "candidate_06", _conceptual_emberkv_c6, {"Author"}, expect_contradiction=False),
]


def _run_case(case: SemanticCase, max_turns: int) -> dict[str, Any]:
    params = _load_start_params(case.candidate_id, mode="copilot")
    cp = MyCopilot()

    t0 = time.perf_counter()
    cp.start(**params)
    turns_run = 0
    turns_detail: list[dict[str, Any]] = []

    limit = min(case.max_turns, max_turns)
    for t in range(1, limit + 1):
        sugg = cp.suggest()
        q = sugg.get("question")
        if not q:
            break
        cp.asked(q)
        ans = case.responder(t, q)
        fb = cp.record(ans)
        turns_run += 1
        turns_detail.append(
            {
                "turn": t,
                "question": q[:110],
                "assessment": str(fb.get("assessment", ""))[:180],
            }
        )

    notes = cp.notes()
    report = cp.report()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    verdict = str(report.get("verdict", "Inconclusive"))
    judge_turns = getattr(cp.judge, "turns", []) if cp.judge else []
    contradicted_turns = sum(1 for tr in judge_turns if getattr(tr, "status", "") == "contradicted")
    verified_turns = sum(1 for tr in judge_turns if getattr(tr, "status", "") == "verified")
    contra_notes = len(notes.get("contradicted", []))

    verdict_ok = verdict in case.expected_verdicts
    contra_ok = (contradicted_turns >= 1 or contra_notes >= 1) if case.expect_contradiction else (contradicted_turns == 0)
    strict_pass = verdict_ok and contra_ok

    return {
        "case_id": case.case_id,
        "category": case.category,
        "verdict": verdict,
        "expected": sorted(case.expected_verdicts),
        "verdict_ok": verdict_ok,
        "contradicted_turns": contradicted_turns,
        "verified_turns": verified_turns,
        "contra_ok": contra_ok,
        "strict_pass": strict_pass,
        "turns": turns_run,
        "elapsed_ms": elapsed_ms,
        "sample_assessment": turns_detail[0]["assessment"] if turns_detail else "",
    }


def _run_variant(label: str, cases: list[SemanticCase], max_turns: int, disable_llm: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    ctx = _disable_llm() if disable_llm else None
    if ctx is not None:
        with ctx:
            for c in cases:
                results.append(_run_case(c, max_turns=max_turns))
    else:
        for c in cases:
            results.append(_run_case(c, max_turns=max_turns))

    dt = round(time.perf_counter() - t0, 2)
    bluffers = [r for r in results if r["category"] in {"logic_inversion", "partial_truth"}]
    authors = [r for r in results if r["category"] == "conceptual_author"]

    verdict_pass = sum(1 for r in results if r["verdict_ok"])
    strict_pass = sum(1 for r in results if r["strict_pass"])
    bluff_contra_caught = sum(1 for r in bluffers if r["contradicted_turns"] >= 1)
    bluff_false_author = sum(1 for r in bluffers if r["verdict"] == "Author")
    author_accepted = sum(1 for r in authors if r["verdict"] == "Author")
    author_false_contra = sum(1 for r in authors if r["contradicted_turns"] >= 1)

    return {
        "variant": label,
        "total": len(results),
        "verdict_pass": verdict_pass,
        "strict_pass": strict_pass,
        "bluffer_total": len(bluffers),
        "bluffer_contra_caught": bluff_contra_caught,
        "bluffer_false_author": bluff_false_author,
        "author_total": len(authors),
        "author_accepted": author_accepted,
        "author_false_contra": author_false_contra,
        "elapsed_s": dt,
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Verification & LLM Necessity Benchmark.")
    parser.add_argument("--save-json", type=str, default="", help="Optional path to save JSON report.")
    parser.add_argument("--max-turns", type=int, default=5, help="Max turns per case (default: 5).")
    parser.add_argument(
        "--disable-live-mutation",
        action="store_true",
        help="Skip sandbox mutation execution during start() for faster isolated judge sweeps.",
    )
    args = parser.parse_args()

    if args.disable_live_mutation:
        os.environ["COPILOT_DISABLE_LIVE_MUTATION"] = "1"

    probe_llm = LocalLLMEngine()
    llm_active = probe_llm.ensure_loaded()

    print("=" * 96)
    print(f"SEMANTIC VERIFICATION BENCHMARK | LLM Active: {llm_active} | Cases: {len(SEMANTIC_CASES)}")
    print("=" * 96)

    variants: list[dict[str, Any]] = []
    if llm_active:
        variants.append(_run_variant("Full Neuro-Symbolic (LLM)", SEMANTIC_CASES, args.max_turns, disable_llm=False))
    variants.append(_run_variant("Symbolic-Only (No LLM)", SEMANTIC_CASES, args.max_turns, disable_llm=True))

    header = (
        f"{'Variant':<28} | {'Strict':<7} | {'Verdict':<7} | {'ContraHit':<9} | "
        f"{'BluffFP':<7} | {'ConcAcc':<7} | {'AuthFC':<6} | {'Time(s)':<7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for v in variants:
        print(
            f"{v['variant']:<28} | {v['strict_pass']}/{v['total']:<5} | {v['verdict_pass']}/{v['total']:<5} | "
            f"{v['bluffer_contra_caught']}/{v['bluffer_total']:<7} | {v['bluffer_false_author']}/{v['bluffer_total']:<5} | "
            f"{v['author_accepted']}/{v['author_total']:<5} | {v['author_false_contra']}/{v['author_total']:<4} | {v['elapsed_s']:<7}"
        )

    for v in variants:
        print(f"\n--- Per-Case Breakdown: {v['variant']} ---")
        for r in v["cases"]:
            flag = "PASS" if r["strict_pass"] else "FAIL"
            print(
                f"  [{flag}] {r['case_id']:<28} | {r['category']:<17} | "
                f"verdict={r['verdict']:<12} | contra={r['contradicted_turns']} ver={r['verified_turns']}"
            )

    if len(variants) == 2:
        full_v, sym_v = variants[0], variants[1]
        print("\n=== CAUSAL LLM DELTA (Full - Symbolic-Only) ===")
        print(f"  Strict Pass Delta          : {full_v['strict_pass'] - sym_v['strict_pass']:+d} / {full_v['total']}")
        print(f"  Contradiction Catch Delta  : {full_v['bluffer_contra_caught'] - sym_v['bluffer_contra_caught']:+d} / {full_v['bluffer_total']}")
        print(f"  Bluffer False-Author Delta : {full_v['bluffer_false_author'] - sym_v['bluffer_false_author']:+d} / {full_v['bluffer_total']}")
        print(f"  Conceptual Author Delta    : {full_v['author_accepted'] - sym_v['author_accepted']:+d} / {full_v['author_total']}")

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "llm_active": llm_active,
            "max_turns": args.max_turns,
            "disable_live_mutation": bool(args.disable_live_mutation),
            "variants": variants,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()