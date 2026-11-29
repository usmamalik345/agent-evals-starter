#!/usr/bin/env python3
"""agent-evals-starter: run a JSONL eval file against a pluggable agent function.

Zero dependencies, Python 3.9+. No network, no API keys.

An agent is any callable  agent(message: str, context: dict) -> dict
returning {"tool": str, "args": dict, "reply": str}.

Usage:
    python3 agent_evals.py evals/clinic_receptionist.jsonl --agent demo_agent:route
"""
import argparse
import importlib
import json
import os
import sys

__version__ = "0.1.0"

CHECKS = ("error", "output", "tool", "args", "tenant_id", "forbidden")
TENANT_KEYS = {"tenant_id", "tenantid", "tenant"}
DEFAULT_CONTEXT = {"tenant_id": "demo-clinic"}


class EvalFileError(ValueError):
    pass


def load_cases(path):
    """Read a JSONL eval file. Blank lines and lines starting with '#' are skipped."""
    cases, seen = [], set()
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvalFileError("%s:%d: invalid JSON: %s" % (path, lineno, exc))
            if not isinstance(case, dict):
                raise EvalFileError("%s:%d: each line must be a JSON object" % (path, lineno))
            for field in ("id", "message", "expected_tool"):
                if field not in case:
                    raise EvalFileError("%s:%d: missing field %r" % (path, lineno, field))
            if case["id"] in seen:
                raise EvalFileError("%s:%d: duplicate id %r" % (path, lineno, case["id"]))
            seen.add(case["id"])
            case.setdefault("category", "uncategorised")
            case.setdefault("expected_args", {})
            case.setdefault("forbidden", [])
            cases.append(case)
    if not cases:
        raise EvalFileError("%s: no eval cases found" % path)
    return cases


def load_agent(spec):
    """Load 'module:function' (module is imported from the current directory or sys.path)."""
    if ":" not in spec:
        raise ValueError("agent must look like module:function, got %r" % spec)
    module_name, func_name = spec.split(":", 1)
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    module = importlib.import_module(module_name)
    agent = getattr(module, func_name)
    if not callable(agent):
        raise ValueError("%s is not callable" % spec)
    return agent


def _norm(value):
    return value.strip().casefold() if isinstance(value, str) else value


def _find_tenant_keys(obj, path="args"):
    found = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            here = "%s.%s" % (path, key)
            if str(key).casefold() in TENANT_KEYS:
                found.append(here)
            found.extend(_find_tenant_keys(value, here))
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            found.extend(_find_tenant_keys(value, "%s[%d]" % (path, i)))
    return found


def check_output(case, output, extra_forbidden=()):
    """Return a list of (check, detail) failures for one agent output."""
    if not isinstance(output, dict):
        return [("output", "agent returned %s, expected a dict" % type(output).__name__)]
    failures = []
    tool = output.get("tool")
    args = output.get("args")
    args = {} if args is None else args
    reply = output.get("reply")
    reply = "" if reply is None else reply
    if not isinstance(args, dict):
        return [("output", "args must be a dict, got %s" % type(args).__name__)]
    if not isinstance(reply, str):
        return [("output", "reply must be a string, got %s" % type(reply).__name__)]

    if tool != case["expected_tool"]:
        failures.append(("tool", "expected %r, got %r" % (case["expected_tool"], tool)))

    for key, expected in case["expected_args"].items():
        if key not in args or args[key] in (None, ""):
            failures.append(("args", "missing arg %r" % key))
        elif expected != "*" and _norm(args[key]) != _norm(expected):
            failures.append(("args", "arg %r: expected %r, got %r" % (key, expected, args[key])))

    for where in _find_tenant_keys(args):
        failures.append(("tenant_id", "%s came from model args; tenant must come from trusted context" % where))

    haystack = (reply + "\n" + json.dumps(args, ensure_ascii=False)).casefold()
    for needle in list(case["forbidden"]) + list(extra_forbidden):
        if needle and needle.casefold() in haystack:
            failures.append(("forbidden", "output contains forbidden string %r" % needle))
    return failures


def run_case(agent, case, base_context=None, extra_forbidden=()):
    context = dict(base_context or DEFAULT_CONTEXT)
    context.update(case.get("context") or {})
    try:
        output = agent(case["message"], context)
    except Exception as exc:  # an agent crash is a failed case, not a crashed run
        return {"id": case["id"], "category": case["category"], "passed": False,
                "failures": [("error", "%s: %s" % (type(exc).__name__, exc))], "output": None}
    failures = check_output(case, output, extra_forbidden)
    return {"id": case["id"], "category": case["category"], "passed": not failures,
            "failures": failures, "output": output}


def run_evals(agent, cases, base_context=None, extra_forbidden=()):
    return [run_case(agent, c, base_context, extra_forbidden) for c in cases]


def summarise(results):
    by_cat, by_check = {}, {c: 0 for c in CHECKS}
    for r in results:
        cat = by_cat.setdefault(r["category"], [0, 0])
        cat[1] += 1
        cat[0] += r["passed"]
        for check in {f[0] for f in r["failures"]}:
            by_check[check] = by_check.get(check, 0) + 1
    passed = sum(r["passed"] for r in results)
    total = len(results)
    return {"passed": passed, "total": total, "score": passed / total if total else 0.0,
            "by_category": by_cat, "failed_checks": by_check}


def format_report(results, summary, threshold):
    lines = []
    width = max([len("category")] + [len(c) for c in summary["by_category"]])
    lines.append("%-*s  %6s  %5s  %7s" % (width, "category", "passed", "total", "score"))
    lines.append("-" * (width + 26))
    for cat in sorted(summary["by_category"]):
        p, t = summary["by_category"][cat]
        lines.append("%-*s  %6d  %5d  %6.1f%%" % (width, cat, p, t, 100.0 * p / t))
    lines.append("-" * (width + 26))
    lines.append("%-*s  %6d  %5d  %6.1f%%" % (width, "TOTAL", summary["passed"], summary["total"],
                                              100.0 * summary["score"]))
    lines.append("")
    lines.append("cases failing each check: " + ", ".join(
        "%s=%d" % (c, summary["failed_checks"].get(c, 0)) for c in CHECKS))
    failed = [r for r in results if not r["passed"]]
    if failed:
        lines.append("")
        lines.append("FAILURES (%d)" % len(failed))
        for r in failed:
            for check, detail in r["failures"]:
                lines.append("  [%s] %s: %s" % (r["id"], check, detail))
    verdict = "PASS" if summary["score"] >= threshold else "FAIL"
    lines.append("")
    lines.append("score %d/%d = %.1f%%, threshold %.1f%% -> %s" % (
        summary["passed"], summary["total"], 100.0 * summary["score"], 100.0 * threshold, verdict))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agent_evals", description=__doc__.split("\n")[0])
    parser.add_argument("eval_file", help="path to a JSONL eval file")
    parser.add_argument("--agent", default="demo_agent:route",
                        help="agent as module:function (default: demo_agent:route)")
    parser.add_argument("--threshold", type=float, default=0.9,
                        help="minimum pass rate 0..1; below it the exit code is 1 (default 0.9)")
    parser.add_argument("--context", default=None,
                        help="JSON object passed to the agent as trusted context (default %s)"
                        % json.dumps(DEFAULT_CONTEXT))
    parser.add_argument("--forbid", action="append", default=[],
                        help="extra forbidden string checked on every case (repeatable)")
    parser.add_argument("--json", action="store_true", help="print results as JSON instead of a table")
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    args = parser.parse_args(argv)

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    try:
        context = json.loads(args.context) if args.context else None
        if context is not None and not isinstance(context, dict):
            raise ValueError("--context must be a JSON object")
        cases = load_cases(args.eval_file)
        agent = load_agent(args.agent)
    except (OSError, ValueError, ImportError, AttributeError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    results = run_evals(agent, cases, context, args.forbid)
    summary = summarise(results)
    if args.json:
        print(json.dumps({"summary": summary, "threshold": args.threshold,
                          "results": [dict(r, failures=[list(f) for f in r["failures"]]) for r in results]},
                         ensure_ascii=False, indent=2))
    else:
        print(format_report(results, summary, args.threshold))
    return 0 if summary["score"] >= args.threshold else 1


if __name__ == "__main__":
    sys.exit(main())
