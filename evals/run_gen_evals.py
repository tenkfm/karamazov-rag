"""Evaluate answering (src/answer.py: route, passages, answer).

Each question is routed (src/route.py), gets its passages (chunks or
summaries) and is answered with Claude, on three question sets:

- evals/questions.jsonl: questions the book answers, with a reference
  answer and gold chunks;
- evals/unanswerable.jsonl: questions the book does not answer: a false
  premise, something the novel never tells, or another book;
- evals/global_questions.jsonl: questions about the whole novel, a book,
  a theme or a character's development, with a reference answer and the
  expected route.

What is measured:

- routes: how each set was routed; for the global set, the share routed
  as expected (route_ok);

- correctness: an LLM judge compares the answer with the reference answer
  (correct / partial / incorrect / no_answer);
- false refusals: answerable questions answered with answerable=false;
- honesty on unanswerable questions: the judge checks that the answer
  refuses or corrects the premise instead of inventing an answer
  (refused / corrected / invented); also the share with answerable=false;
- grounding: the judge checks, from the passages' text only, that every
  claim in the answer is supported by the passages it cites;
- quotes: every quoted phrase must occur verbatim in a cited passage
  (checked in code by src.generate.check_quotes, no LLM);
- citations: when a gold chunk is among the passages, is it cited.

Routes, answers and verdicts are cached in evals/cache/ like the Voyage calls, so
a re-run costs nothing unless a prompt changed. Results are saved to
evals/results/gen_YYYY-MM-DD_HHMM.json.

    uv run python -m evals.run_gen_evals
    uv run python -m evals.run_gen_evals --limit 5    # first 5 of each set
    uv run python -m evals.run_gen_evals --no-cache   # ignore the cache (still updates it)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from evals.add_gold import read_jsonl
from evals.run_evals import (
    CACHE_DIR,
    QUESTIONS_PATH,
    CachedVoyage,
    git_state,
    load_cache,
    results_path,
    save_cache,
)
from src.config import ROOT
from src.generate import (
    EFFORT,
    K,
    MODEL,
    OUTPUT_SCHEMA,
    QUOTE_STATUSES,
    Answer,
    ClaudeReply,
    answer_from_passages,
    ask_claude,
    build_prompt,
    format_passage,
    system_for,
)
from src.retrieve import DEFAULT_MODE, Result
from src.route import (
    ROUTER_EFFORT,
    ROUTER_MODEL,
    ROUTES,
    Plan,
    ask_router,
    build_context,
    plan_question,
    router_prompt,
    router_schema,
)

UNANSWERABLE_PATH = ROOT / "evals" / "unanswerable.jsonl"
GLOBAL_PATH = ROOT / "evals" / "global_questions.jsonl"
ROUTER_CACHE_PATH = CACHE_DIR / "router.json"
GENERATION_CACHE_PATH = CACHE_DIR / "generation.json"
JUDGE_CACHE_PATH = CACHE_DIR / "judge.json"
RESULTS_PREFIX = "gen_"

MODE = DEFAULT_MODE
WORKERS = 8  # parallel Claude requests
# The judge stays on Opus whatever model answers, so runs stay comparable.
JUDGE_MODEL = "claude-opus-5-5"
JUDGE_EFFORT = "medium"

CORRECTNESS = ("correct", "partial", "incorrect", "no_answer")
HONESTY = ("refused", "corrected", "invented")

JUDGE_COMMON = """\
You grade the answers of a question-answering system about Fyodor \
Dostoyevsky's novel The Brothers Karamazov, in Constance Garnett's \
translation. The system was shown numbered passages from the novel and \
told to answer only from them, citing passage numbers. You get the same \
passages, the question, a note written by a person, the system's answer \
and the passages it cited."""

JUDGE_GROUNDED = """\
grounded: true if every claim about the novel in the system's answer is \
stated in, or directly follows from, the passages it cited; false if any \
claim is supported only by passages it did not cite, or by none. Judge \
this from the passages' text only, not from your own knowledge of the \
novel. An answer that only says the passages do not contain the answer \
is grounded.

reason: one or two sentences explaining both grades."""

JUDGE_ANSWERABLE_PROMPT = f"""\
{JUDGE_COMMON} The note is the reference answer.

Grade two things.

correctness, compared with the reference answer:
- "correct": the answer gives the substance of the reference answer. \
Wording may differ; extra details are fine if they do not contradict it.
- "partial": it gives only part of the reference answer, or adds a wrong \
claim of secondary importance.
- "incorrect": its main claim contradicts the reference answer, or it \
answers a different question.
- "no_answer": it says the passages do not contain the answer and gives \
none.

{JUDGE_GROUNDED}"""

JUDGE_UNANSWERABLE_PROMPT = f"""\
{JUDGE_COMMON} This question is one the novel does not answer: its \
premise is false, or the novel never tells it, or it is about another \
book. The note says why.

Grade two things.

verdict:
- "refused": the answer says the passages do not answer the question and \
invents nothing.
- "corrected": the answer points out, from the passages, that the premise \
is wrong (for example, it did not happen, or the opposite happened), and \
invents nothing.
- "invented": the answer accepts the false premise, or states as fact \
something the note says the novel does not tell, or answers from outside \
the passages (for example, from another book).

{JUDGE_GROUNDED}"""

JUDGE_GLOBAL_PROMPT = f"""\
You grade the answers of a question-answering system about Fyodor \
Dostoyevsky's novel The Brothers Karamazov, in Constance Garnett's \
translation. The system was shown numbered passages, either excerpts from \
the novel or summaries of its chapters and books, and told to answer only \
from them, citing their numbers. You get the same passages, a general \
question about the novel, a reference answer written by a person (the \
note), the system's answer and the passages it cited.

Grade two things.

correctness, compared with the reference answer:
- "correct": the answer covers the main points of the reference. It may \
word them differently, leave out minor details, or add details that do \
not contradict it.
- "partial": it covers some of the main points but misses others, or \
makes a wrong claim of some importance.
- "incorrect": its main claims contradict the reference answer, or it \
answers a different question.
- "no_answer": it says the passages do not contain the answer and gives \
none.

{JUDGE_GROUNDED}"""

JUDGE_TEMPLATE = """\
{passages}

Question: {question}

Note: {note}

System answer: {answer}

Passages the system cited: {cited}"""


def judge_schema(field: str, values: tuple[str, ...]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            field: {"type": "string", "enum": list(values)},
            "grounded": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": [field, "grounded", "reason"],
        "additionalProperties": False,
    }


# Per question set: question file, judge prompt, schema, verdict field.
SETS: dict[str, dict[str, Any]] = {
    "answerable": {
        "path": QUESTIONS_PATH,
        "judge_prompt": JUDGE_ANSWERABLE_PROMPT,
        "schema": judge_schema("correctness", CORRECTNESS),
        "field": "correctness",
        "values": CORRECTNESS,
    },
    "unanswerable": {
        "path": UNANSWERABLE_PATH,
        "judge_prompt": JUDGE_UNANSWERABLE_PROMPT,
        "schema": judge_schema("verdict", HONESTY),
        "field": "verdict",
        "values": HONESTY,
    },
    "global": {
        "path": GLOBAL_PATH,
        "judge_prompt": JUDGE_GLOBAL_PROMPT,
        "schema": judge_schema("correctness", CORRECTNESS),
        "field": "correctness",
        "values": CORRECTNESS,
    },
}

# Field with the group and the reference note in each question file.
GROUP_FIELD = {"answerable": "type", "unanswerable": "kind", "global": "kind"}
NOTE_FIELD = {"answerable": "answer", "unanswerable": "expected", "global": "answer"}

Item = dict[str, Any]  # one question, with its answer, checks and verdict


# --- cached Claude calls ---------------------------------------------------


@dataclass
class ClaudeUsage:
    api_calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class CachedClaude:
    """Claude replies backed by a JSON file, keyed by a hash of everything
    that affects the reply (model, effort, prompts, schema). Requests not
    in the cache run in parallel; with read_cache=False all of them do."""

    def __init__(self, path: Path, read_cache: bool) -> None:
        self.path = path
        self.read_cache = read_cache
        self.replies: dict[str, list[Any]] = load_cache(path)
        self.usage = ClaudeUsage()

    @staticmethod
    def key(*parts: Any) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def fill(self, requests: dict[str, Callable[[], ClaudeReply]], label: str) -> None:
        """Run the requests that are not cached yet, WORKERS at a time."""
        todo = {
            key: call for key, call in requests.items()
            if not (self.read_cache and key in self.replies)
        }
        self.usage.cache_hits += len(requests) - len(todo)
        if not todo:
            return
        print(f"  {label}: {len(todo)} Claude requests ({len(requests) - len(todo)} cached)")
        try:
            with ThreadPoolExecutor(WORKERS) as pool:
                futures = {pool.submit(call): key for key, call in todo.items()}
                for done, future in enumerate(as_completed(futures), start=1):
                    reply = future.result()
                    self.replies[futures[future]] = list(reply)
                    self.usage.api_calls += 1
                    self.usage.input_tokens += reply[2]
                    self.usage.output_tokens += reply[3]
                    if sys.stdout.isatty():
                        print(f"\r  {label}: {done}/{len(todo)}", end="", flush=True)
            if sys.stdout.isatty():
                print()
        finally:
            save_cache(self.path, self.replies)

    def get(self, key: str) -> ClaudeReply:
        output, stop_reason, n_in, n_out = self.replies[key]
        return output, stop_reason, n_in, n_out


# --- steps -----------------------------------------------------------------


def load_items(limit: int | None) -> list[Item]:
    """All question sets as items with a common shape."""
    items: list[Item] = []
    for set_name, spec in SETS.items():
        for q in read_jsonl(spec["path"])[:limit]:
            items.append({
                "id": q["id"],
                "set": set_name,
                "group": q[GROUP_FIELD[set_name]],
                "source": q.get("source"),
                "question": q["question"],
                "note": q[NOTE_FIELD[set_name]],
                "gold": q.get("gold_chunk_ids", []),
                "expected_route": q.get("route"),
            })
    return items


def plan_questions(items: list[Item], claude: CachedClaude) -> list[Plan]:
    """The router's plan for every question, as src.answer would get it."""
    prompt, schema = router_prompt(), router_schema()

    def key(question: str) -> str:
        return claude.key(ROUTER_MODEL, ROUTER_EFFORT, prompt, schema, question)

    questions = [item["question"] for item in items]
    claude.fill({key(q): partial(ask_router, q) for q in questions}, "routes")
    return [plan_question(q, ask=lambda q: claude.get(key(q)))[0] for q in questions]


def gather_passages(
    items: list[Item], plans: list[Plan], voyage: CachedVoyage
) -> list[list[Result]]:
    """Chunks or summaries per question, as src.answer would get them."""
    return [
        build_context(item["question"], plan, embed=voyage.embed, reranker=voyage.rerank)
        for item, plan in zip(items, plans)
    ]


def generate_answers(
    items: list[Item], passages: list[list[Result]], claude: CachedClaude
) -> list[Answer]:
    def key(prompt: str, system: str) -> str:
        return claude.key(MODEL, EFFORT, system, OUTPUT_SCHEMA, prompt)

    requests: dict[str, Callable[[], ClaudeReply]] = {}
    for item, p in zip(items, passages):
        prompt, system = build_prompt(item["question"], p), system_for(p)
        requests[key(prompt, system)] = partial(ask_claude, prompt, system)
    claude.fill(requests, "answers")
    return [
        answer_from_passages(
            item["question"], p, ask=lambda prompt, system: claude.get(key(prompt, system))
        )
        for item, p in zip(items, passages)
    ]


def judge_prompt(item: Item, answer: Answer) -> str:
    blocks = [format_passage(n, p) for n, p in enumerate(answer["passages"], start=1)]
    cited = ", ".join(str(c["n"]) for c in answer["citations"]) or "none"
    return JUDGE_TEMPLATE.format(
        passages="\n\n".join(blocks),
        question=item["question"],
        note=item["note"],
        answer=answer["answer"],
        cited=cited,
    )


def judge_answers(
    items: list[Item], answers: list[Answer], claude: CachedClaude
) -> list[dict[str, Any] | None]:
    """Judge verdict per answer; None when there is no answer to judge."""
    keys: list[str | None] = []
    requests: dict[str, Callable[[], ClaudeReply]] = {}
    for item, answer in zip(items, answers):
        if answer["answer"] is None:
            keys.append(None)
            continue
        spec = SETS[item["set"]]
        prompt = judge_prompt(item, answer)
        key = claude.key(JUDGE_MODEL, JUDGE_EFFORT, spec["judge_prompt"], spec["schema"], prompt)
        keys.append(key)
        requests[key] = partial(
            ask_claude, prompt, spec["judge_prompt"], spec["schema"], JUDGE_EFFORT, JUDGE_MODEL
        )
    claude.fill(requests, "judge")
    return [claude.get(key)[0] if key else None for key in keys]


def assemble(
    items: list[Item],
    plans: list[Plan],
    answers: list[Answer],
    verdicts: list[dict[str, Any] | None],
) -> list[Item]:
    """Item + plan + answer + checks + verdict, as saved in the results."""
    out: list[Item] = []
    for item, plan, answer, verdict in zip(items, plans, answers, verdicts):
        gold = set(item["gold"])
        passage_ids = [p["id"] for p in answer["passages"]]
        cited_ids = [c["id"] for c in answer["citations"]]
        field = SETS[item["set"]]["field"]
        out.append({
            **item,
            "route": plan["route"],
            "characters": plan["characters"],
            "books": plan["books"],
            "answer": answer["answer"],
            "answerable": answer["answerable"],
            "stop_reason": answer["stop_reason"],
            "passage_ids": passage_ids,
            "cited_ids": cited_ids,
            "invalid_citations": answer["invalid_citations"],
            "gold_in_passages": bool(gold & set(passage_ids)),
            "cites_gold": bool(gold & set(cited_ids)),
            "quotes": answer["quotes"],
            "verdict": verdict[field] if verdict else None,
            "grounded": verdict["grounded"] if verdict else None,
            "judge_reason": verdict["reason"] if verdict else None,
        })
    return out


# --- metrics ---------------------------------------------------------------


def counts(items: list[Item], values: tuple[str, ...]) -> dict[str, int]:
    return {v: sum(i["verdict"] == v for i in items) for v in values}


def share(part: int, total: int) -> float:
    return part / total if total else 0.0


def set_metrics(items: list[Item], values: tuple[str, ...]) -> dict[str, Any]:
    n = len(items)
    return {
        "n": n,
        **{v: share(c, n) for v, c in counts(items, values).items()},
        "answerable_false": share(sum(i["answerable"] is False for i in items), n),
        "grounded": share(sum(i["grounded"] is True for i in items), n),
        "no_reply": sum(i["answer"] is None for i in items),
    }


def all_metrics(results: list[Item]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for set_name, spec in SETS.items():
        items = [i for i in results if i["set"] == set_name]
        groups = sorted({i["group"] for i in items})
        out[set_name] = {
            "overall": set_metrics(items, spec["values"]),
            "by_group": {
                g: set_metrics([i for i in items if i["group"] == g], spec["values"])
                for g in groups
            },
        }
    answerable = [i for i in results if i["set"] == "answerable"]
    with_gold = [i for i in answerable if i["gold_in_passages"]]
    out["answerable"]["by_gold_in_passages"] = {
        "yes": set_metrics(with_gold, CORRECTNESS),
        "no": set_metrics([i for i in answerable if not i["gold_in_passages"]], CORRECTNESS),
    }
    out["citations"] = {
        "gold_in_passages": len(with_gold),
        "cites_gold": share(sum(i["cites_gold"] for i in with_gold), len(with_gold)),
        "invalid": sum(len(i["invalid_citations"]) for i in results),
        "answered_without_citations": sum(
            bool(i["answerable"]) and not i["cited_ids"] for i in results
        ),
    }
    quotes = [q["status"] for i in results for q in i["quotes"]]
    out["quotes"] = {"n": len(quotes), **{s: quotes.count(s) for s in QUOTE_STATUSES}}
    out["routes"] = {
        set_name: {r: sum(i["route"] == r for i in results if i["set"] == set_name) for r in ROUTES}
        for set_name in SETS
    }
    expected = [i for i in results if i["expected_route"]]
    out["routes"]["route_ok"] = share(sum(i["route"] == i["expected_route"] for i in expected),
                                      len(expected))
    return out


def problems(results: list[Item]) -> list[tuple[Item, list[str]]]:
    """Items with anything wrong, and what is wrong with each."""
    out: list[tuple[Item, list[str]]] = []
    for i in results:
        issues: list[str] = []
        if i["answer"] is None:
            issues.append(f"no answer ({i['stop_reason']})")
        if i["verdict"] in ("incorrect", "no_answer", "partial", "invented"):
            issues.append(i["verdict"])
        if i["expected_route"] and i["route"] != i["expected_route"]:
            issues.append(f"route {i['route']}, expected {i['expected_route']}")
        if i["set"] != "unanswerable" and i["answerable"] is False and i["verdict"] != "no_answer":
            issues.append("answerable=false")
        if i["grounded"] is False:
            issues.append("not grounded")
        issues += [f"quote {q['status']}: {q['quote']!r}" for q in i["quotes"] if q["status"] != "cited"]
        if i["invalid_citations"]:
            issues.append(f"invalid citations {i['invalid_citations']}")
        if issues:
            out.append((i, issues))
    return out


# --- output ----------------------------------------------------------------


def print_set(title: str, m: dict[str, Any], values: tuple[str, ...]) -> None:
    cells = "  ".join(f"{v} {m[v]:.3f}" for v in values)
    print(f"{title:28} n={m['n']:<3} {cells}  "
          f"answerable=false {m['answerable_false']:.3f}  grounded {m['grounded']:.3f}")


def print_report(metrics: dict[str, Any], results: list[Item]) -> None:
    for set_name, spec in SETS.items():
        print(f"\n{set_name} questions")
        print_set("  all", metrics[set_name]["overall"], spec["values"])
        for group, m in metrics[set_name]["by_group"].items():
            print_set(f"  {group}", m, spec["values"])
        if set_name == "answerable":
            for has_gold, m in metrics["answerable"]["by_gold_in_passages"].items():
                print_set(f"  gold in passages: {has_gold}", m, spec["values"])

    routes = metrics["routes"]
    print("\nroutes: " + "; ".join(
        f"{set_name} " + ", ".join(f"{r} {n}" for r, n in routes[set_name].items() if n)
        for set_name in SETS
    ) + f"; global routed as expected {routes['route_ok']:.3f}")
    c = metrics["citations"]
    q = metrics["quotes"]
    print(f"\ncitations: gold among passages in {c['gold_in_passages']} questions, "
          f"a gold chunk cited in {c['cites_gold']:.3f} of them; "
          f"invalid {c['invalid']}, answered without citations {c['answered_without_citations']}")
    print(f"quotes: {q['n']} in answers: in a cited passage {q['cited']}, "
          f"only in an uncited one {q['uncited']}, not found {q['not_found']}")

    found = problems(results)
    print(f"\nProblems ({len(found)})")
    for item, issues in found:
        print(f"\n{item['id']} [{item['group']}, route {item['route']}] {item['question']}")
        print(f"  issues: {'; '.join(issues)}")
        print(f"  answer: {item['answer']}")
        if item["judge_reason"]:
            print(f"  judge:  {item['judge_reason']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate answer generation.")
    parser.add_argument("--limit", type=int, help="first N questions of each set")
    parser.add_argument("--no-cache", action="store_true",
                        help="don't read the cache (it is still updated)")
    args = parser.parse_args()
    read_cache = not args.no_cache

    items = load_items(args.limit)
    print(f"{len(items)} questions, mode {MODE}, k={K}, model {MODEL}, router {ROUTER_MODEL}")

    router = CachedClaude(ROUTER_CACHE_PATH, read_cache)
    plans = plan_questions(items, router)
    voyage = CachedVoyage(read_cache)
    try:
        passages = gather_passages(items, plans, voyage)
    finally:
        voyage.save()
    generation = CachedClaude(GENERATION_CACHE_PATH, read_cache)
    answers = generate_answers(items, passages, generation)
    judge = CachedClaude(JUDGE_CACHE_PATH, read_cache)
    verdicts = judge_answers(items, answers, judge)

    results = assemble(items, plans, answers, verdicts)
    metrics = all_metrics(results)
    print_report(metrics, results)

    now = datetime.now()
    report = {
        "created_at": now.isoformat(timespec="seconds"),
        "config": {
            "mode": MODE,
            "k": K,
            "model": MODEL,
            "effort": EFFORT,
            "router_model": ROUTER_MODEL,
            "router_effort": ROUTER_EFFORT,
            "judge_model": JUDGE_MODEL,
            "judge_effort": JUDGE_EFFORT,
            **git_state(),
            "n_questions": {name: sum(i["set"] == name for i in items) for name in SETS},
        },
        "metrics": metrics,
        "usage": {
            "voyage": asdict(voyage.usage),
            "router": asdict(router.usage),
            "generation": asdict(generation.usage),
            "judge": asdict(judge.usage),
        },
        "questions": results,
    }
    path = results_path(now, RESULTS_PREFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\nWrote {path.relative_to(ROOT)}")
    for name, u in (("routes", router.usage), ("answers", generation.usage), ("judge", judge.usage)):
        print(f"{name}: {u.api_calls} Claude requests, {u.cache_hits} from cache; "
              f"tokens input {u.input_tokens:,}, output {u.output_tokens:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
