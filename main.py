#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export GitHub PR(s) to LLM-ready JSONL format (one line = one PR).

Usage:
  export_pr_llm.py --owner <OWNER> --repo <REPO> --prs 12,34,56 \
                   --out pr-data.jsonl \
                   [--langs python,typescript] \
                   [--formatter black,isort] \
                   [--linter flake8,ruff] \
                   [--type_checker mypy] \
                   [--test pytest] \
                   [--known_rules "Max line length 100" --known_rules "No wildcard imports"]

Auth:
  export GITHUB_TOKEN=<your token with repo scope if needed>

Notes:
  - PyGithub auto-handles pagination when you iterate over lists.
  - Binary files may have no patch; such diffs are skipped from hunks.
"""

from __future__ import annotations

import os
import sys
import json
import argparse
from typing import Any, Dict, List, Optional, Iterable, Deque, Tuple
from collections import defaultdict, deque
from datetime import datetime, timezone

from dateutil.parser import parse as dtparse
from github import Github
from github import Auth
from github.PullRequest import PullRequest
from github.PullRequestReview import PullRequestReview
from github.PullRequestComment import PullRequestComment
from github.IssueComment import IssueComment
from github.PullRequestPart import PullRequestPart  # type: ignore
from github.Repository import Repository


# -------------------------- helpers -------------------------- #


def utc_iso(dt: Optional[datetime]) -> Optional[str]:
    if not dt:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def role_of(author_login: Optional[str], user_login: Optional[str]) -> str:
    if author_login and user_login and author_login == user_login:
        return "author"
    return "reviewer" if user_login else "participant"


def safe_login(user) -> Optional[str]:
    try:
        return user.login if user else None
    except Exception:
        return None


def split_csv_arg(value: Optional[str]) -> List[str]:
    if not value:
        return []
    return [x.strip() for x in value.split(",") if x.strip()]


def summarize_patch_hunks(
    patch: str, max_hunks: int = 2, max_lines_per_hunk: int = 40
) -> List[Dict[str, Any]]:
    """
    Very lightweight hunk sampler from a unified diff 'patch' string.
    Picks up to `max_hunks` hunks and truncates lines for LLM-friendliness.
    """
    hunks: List[Dict[str, Any]] = []
    current_header = None
    current_lines: List[str] = []

    def push_hunk():
        nonlocal hunks, current_header, current_lines
        if current_header is None:
            return
        # Truncate lines
        lines = current_lines[:max_lines_per_hunk]
        # Provide before/after quick excerpt if possible
        before = []
        after = []
        for ln in lines:
            if ln.startswith("-"):
                before.append(ln[1:])
            elif ln.startswith("+"):
                after.append(ln[1:])
        hunk_obj = {
            "header": current_header,
            "lines": lines,
        }
        if before:
            hunk_obj["before_excerpt"] = "\n".join(before[:10])
        if after:
            hunk_obj["after_excerpt"] = "\n".join(after[:10])
        hunks.append(hunk_obj)

    for line in patch.splitlines():
        if line.startswith("@@"):
            if current_header is not None:
                push_hunk()
                if len(hunks) >= max_hunks:
                    break
            current_header = line
            current_lines = []
        else:
            if current_header is not None:
                current_lines.append(line)

    if current_header is not None and len(hunks) < max_hunks:
        push_hunk()

    return hunks


# ---------------------- normalization ------------------------ #


def norm_pr_meta(pr: PullRequest) -> Dict[str, Any]:
    review_states = []
    try:
        review_states = list({(r.state or "").upper() for r in pr.get_reviews()})
    except Exception:
        review_states = []

    return {
        "number": pr.number,
        "title": pr.title,
        "url": pr.html_url,
        "state": ("merged" if pr.merged else pr.state),
        "author": safe_login(pr.user),
        "created_at": utc_iso(pr.created_at),
        "merged_at": utc_iso(pr.merged_at),
        "labels": [l.name for l in pr.get_labels()],
        "review_states": [s for s in review_states if s],
    }


def norm_context(args: argparse.Namespace) -> Dict[str, Any]:
    tooling: Dict[str, Any] = {}
    if args.formatter:
        tooling["formatter"] = split_csv_arg(args.formatter)
    if args.linter:
        tooling["linter"] = split_csv_arg(args.linter)
    if args.type_checker:
        tooling["type_checker"] = split_csv_arg(args.type_checker)
    if args.test:
        tooling["test"] = split_csv_arg(args.test)

    ctx: Dict[str, Any] = {
        "repo": f"{args.owner}/{args.repo}",
    }
    langs = split_csv_arg(args.langs)
    if langs:
        ctx["languages"] = langs
    if tooling:
        ctx["tooling"] = tooling
    known_rules = args.known_rules or []
    if known_rules:
        ctx["known_rules_hint"] = known_rules
    return ctx


def norm_opening_message(pr: PullRequest) -> Dict[str, Any]:
    text = pr.title or ""
    if pr.body:
        text += "\n\n" + pr.body
    return {
        "ts": utc_iso(pr.created_at),
        "type": "pr_open",
        "author": safe_login(pr.user),
        "role": "author",
        "text": text,
        "id": f"pr-{pr.number}-opening",
    }


def norm_issue_comment(pr: PullRequest, c: IssueComment) -> Dict[str, Any]:
    return {
        "ts": utc_iso(c.created_at),
        "type": "issue_comment",
        "author": safe_login(c.user),
        "role": role_of(safe_login(pr.user), safe_login(c.user)),
        "text": c.body or "",
        "url": getattr(c, "html_url", None),
        "id": c.id,
    }


def norm_review(pr: PullRequest, r: PullRequestReview) -> Dict[str, Any]:
    ts = r.submitted_at or r.created_at or r.updated_at
    return {
        "ts": utc_iso(ts),
        "type": "review",
        "state": (r.state or "").upper(),
        "author": safe_login(r.user),
        "role": role_of(safe_login(pr.user), safe_login(r.user))
        if r.user
        else "participant",
        "text": r.body or "",
        "url": getattr(r, "html_url", None),
        "id": r.id,
    }


def norm_review_comment(pr: PullRequest, rc: PullRequestComment) -> Dict[str, Any]:
    return {
        "ts": utc_iso(rc.created_at),
        "type": "review_comment",
        "author": safe_login(rc.user),
        "role": role_of(safe_login(pr.user), safe_login(rc.user)),
        "text": rc.body or "",
        "url": getattr(rc, "html_url", None),
        "id": rc.id,
        "in_reply_to_id": getattr(rc, "in_reply_to_id", None),
        "path": getattr(rc, "path", None),
        "diff_hunk": getattr(rc, "diff_hunk", None),
        "original_commit_id": getattr(rc, "original_commit_id", None),
        "original_position": getattr(rc, "original_position", None),
        "position": getattr(rc, "position", None),
    }


def build_dialogue(pr: PullRequest) -> List[Dict[str, Any]]:
    msgs: List[Dict[str, Any]] = [norm_opening_message(pr)]

    # Issue comments (conversation tab)
    try:
        for c in pr.get_issue_comments():
            msgs.append(norm_issue_comment(pr, c))
    except Exception:
        pass

    # Review submit events
    try:
        for r in pr.get_reviews():
            msgs.append(norm_review(pr, r))
    except Exception:
        pass

    # (Optional) You could also add PR close/reopen events via REST timeline and merge here.

    msgs.sort(key=lambda m: (m.get("ts") or ""))
    return msgs


def _create_review_comment_threads(
    all_review_comments: List[PullRequestComment]
) -> Tuple[List[Any], Dict[int, List[Any]]]:
    """
    Create a mapping of comment threads with their child comments.
    
    Returns:
    - roots: List of root comments (comments without a parent)
    - children: Dictionary mapping parent comment IDs to their child comments
    """
    children = defaultdict(list)
    roots = []
    for rc in all_review_comments:
        parent = getattr(rc, "in_reply_to_id", None)
        if parent is None:
            roots.append(rc)
        else:
            children[parent].append(rc)
    
    return roots, children

def _build_thread_messages(
    pr: PullRequest, 
    root: PullRequestComment, 
    children: Dict[int, List[PullRequestComment]]
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Build normalized messages for a single thread.
    
    Returns:
    - thread: Dictionary representing the thread
    - flat_msgs: Flattened list of messages in the thread with narrative structure
    """
    q = deque([root])
    collected = []
    while q:
        cur = q.popleft()
        collected.append(cur)
        for ch in children.get(cur.id, []):
            q.append(ch)

    # Normalize and sort messages by timestamp
    msgs = [norm_review_comment(pr, rc) for rc in collected]
    msgs.sort(key=lambda m: (m.get("ts") or ""))

    # Assign thread_id and turn_index
    thread_id = root.id
    diff_hunk = getattr(root, "diff_hunk", None)
    
    # Construct narrative-style flat message
    flat_msg = {
        "thread_id": thread_id,
        "diff_hunk": diff_hunk,
        "path": getattr(root, "path", None),
        "conversation": []
    }

    # Add messages to the conversation
    for i, m in enumerate(msgs):
        conversation_entry = {
            "ts": m.get("ts"),
            "author": m.get("author"),
            "text": m.get("text", ""),
            "turn_index": i,
            "in_reply_to_id": m.get("in_reply_to_id")
        }
        flat_msg["conversation"].append(conversation_entry)

    thread = {
        "path": getattr(root, "path", None),
        "root_id": thread_id,
        "is_resolved": None,  # GraphQL would provide exact resolution status
        "messages": msgs,
    }

    return thread, [flat_msg]

def build_review_threads(pr: PullRequest):
    """
    Build review threads and flat message list for a Pull Request.
    
    Returns:
    - threads: Hierarchical list of review comment threads
    - flat_messages: Flattened list of all messages across threads
    """
    try:
        all_review_comments = list(pr.get_review_comments())
    except Exception:
        all_review_comments = []

    roots, children = _create_review_comment_threads(all_review_comments)

    threads = []
    flat_messages = []

    for root in roots:
        thread, thread_flat_msgs = _build_thread_messages(pr, root, children)
        threads.append(thread)
        flat_messages.extend(thread_flat_msgs)

    # Sort threads by path and first message timestamp
    threads.sort(
        key=lambda t: (
            t.get("path") or "",
            t["messages"][0]["ts"] if t["messages"] else "",
        )
    )

    # Sort flat messages globally by timestamp
    flat_messages.sort(key=lambda m: (m.get("ts") or ""))

    return threads, flat_messages


def build_diffs(pr: PullRequest, max_files: int = 20) -> List[Dict[str, Any]]:
    """
    Summarize changed files and sample hunks from their unified patch.
    """
    diffs: List[Dict[str, Any]] = []
    try:
        files_iter = pr.get_files()
    except Exception:
        return diffs

    count = 0
    for f in files_iter:
        if count >= max_files:
            break
        path = getattr(f, "filename", None)
        patch = getattr(f, "patch", None)  # note: None for binary/too large files
        summary = []
        if getattr(f, "status", None):
            summary.append(f"status={f.status}")
        if getattr(f, "changes", None) is not None:
            summary.append(f"changes={f.changes}")
        if getattr(f, "additions", None) is not None:
            summary.append(f"additions={f.additions}")
        if getattr(f, "deletions", None) is not None:
            summary.append(f"deletions={f.deletions}")

        obj: Dict[str, Any] = {
            "path": path,
            "summary": "; ".join(summary) if summary else None,
            "hunks": [],
        }
        if patch:
            obj["hunks"] = summarize_patch_hunks(
                patch, max_hunks=2, max_lines_per_hunk=40
            )
        diffs.append(obj)
        count += 1

    return diffs


def build_output_schema_hint() -> Dict[str, Any]:
    return {
        "rules": [
            {
                "rule_id": "example.rule_id",
                "title": "Example rule title",
                "category": "imports|naming|formatting|typing|tests|docs|security|performance",
                "description": "Describe the rule in one or two sentences.",
                "scope": ["python"],  # or ["typescript"], etc.
                "examples": {"bad": ["..."], "good": ["..."]},
                "source_messages": ["<message_id_1>", "<message_id_2>"],
                "confidence": "high|medium|low",
                "severity": "style|warning|error",
            }
        ],
        "merge_strategy": "deduplicate_by_title_and_category",
    }


def export_one_pr_line(
    repo: Repository, pr_num: int, args: argparse.Namespace
) -> Optional[str]:
    try:
        pr: PullRequest = repo.get_pull(pr_num)
    except Exception as e:
        sys.stderr.write(f"[WARN] Failed to fetch PR #{pr_num}: {e}\n")
        return None

    review_threads, review_threads_flat = build_review_threads(pr)
    record = {
        "task": "extract_coding_rules",
        "pr_meta": norm_pr_meta(pr),
        "context": norm_context(args),
        "dialogue": build_dialogue(pr),
        "review_threads": review_threads,
        "review_threads_flat": review_threads_flat,  # <= 추가
        "diffs": build_diffs(pr, max_files=args.max_files if args.max_files else 20),
        "output_schema": build_output_schema_hint(),
    }
    return json.dumps(record, ensure_ascii=False, indent=2)


# --------------------------- CLI ----------------------------- #


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export GitHub PRs to LLM-ready JSONL.")
    p.add_argument("--owner", required=True, help="Repository owner/org")
    p.add_argument("--repo", required=True, help="Repository name")
    p.add_argument(
        "--prs", required=True, help="Comma-separated PR numbers, e.g., 12,34,56"
    )
    p.add_argument("--out", required=True, help="Output JSONL file path")
    p.add_argument("--langs", help="Comma-separated languages, e.g., python,typescript")
    p.add_argument(
        "--formatter", help="Comma-separated formatters, e.g., black,isort,prettier"
    )
    p.add_argument("--linter", help="Comma-separated linters, e.g., ruff,flake8,eslint")
    p.add_argument(
        "--type_checker", help="Comma-separated type checkers, e.g., mypy,pyright,tsc"
    )
    p.add_argument(
        "--test", help="Comma-separated test tools, e.g., pytest,vitest,jest"
    )
    p.add_argument(
        "--known_rules", action="append", help="Known baseline rules (repeatable)"
    )
    p.add_argument(
        "--max_files",
        type=int,
        default=20,
        help="Max changed files to sample for diffs",
    )
    return p.parse_args()


def main():
    args = parse_args()
    token = os.environ.get("GITHUB_TOKEN")

    if not token:
        sys.stderr.write("ERROR: Set GITHUB_TOKEN environment variable.\n")
        sys.exit(1)

    gh = Github(token, per_page=100)

    repo: Repository = gh.get_repo(f"{args.owner}/{args.repo}")

    pr_numbers = [int(x) for x in split_csv_arg(args.prs)]
    out_path = args.out

    lines_written = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for prn in pr_numbers:
            line = export_one_pr_line(repo, prn, args)
            if line:
                f.write(line + "\n")
                lines_written += 1

    print(f"✅ Wrote {lines_written} PR(s) to {out_path}")


if __name__ == "__main__":
    main()
