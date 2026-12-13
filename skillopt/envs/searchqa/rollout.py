"""SearchQA rollout — single-turn QA agent + batch execution.

The QA agent receives a skill document, question, and context passages,
then produces an answer in <answer>...</answer> tags.

Public API
----------
- :func:`process_one`  — run + evaluate one QA item
- :func:`run_batch`    — parallel execution of a list of items
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from skillopt.envs.searchqa.evaluator import evaluate, gold_answer_list
from skillopt.envs.task_output import confined_task_output_dir
from skillopt.model import chat_target, is_target_exec_backend
from skillopt.model.codex_harness import prepare_workspace, render_skill_md, run_target_exec
from skillopt.prompts import load_prompt
from skillopt.utils import extract_json

# ── Prompt templates ─────────────────────────────────────────────────────────

_MAX_CONTEXT_CHARS = 6000


def _gold_answers(item: dict) -> list[str]:
    """Return the item's gold answers as a list of strings; a single answer is one item."""
    return gold_answer_list(item.get("answers", []))


def _raise_on_systemic_failure(results: list[dict]) -> None:
    """Abort when all rollout rows failed before any agent response."""
    if not results or not all(row.get("agent_ok") is False for row in results):
        return
    reasons = Counter(str(row.get("fail_reason") or "unknown error") for row in results)
    common_reason, count = reasons.most_common(1)[0]
    raise RuntimeError(
        f"SearchQA rollout failed for all {len(results)} items before an agent "
        f"response ({count}x): {common_reason}"
    )


def _truncate_context(context: str, max_chars: int = _MAX_CONTEXT_CHARS) -> str:
    """Truncate context at [DOC] boundaries to stay within budget."""
    if len(context) <= max_chars:
        return context
    docs = context.split("[DOC]")
    result = ""
    for doc in docs:
        candidate = result + "[DOC]" + doc if result else doc
        if len(candidate) > max_chars:
            break
        result = candidate
    if not result:
        result = context[:max_chars] + "\n...[truncated]"
    return result


def _build_system(skill_content: str) -> str:
    if skill_content.strip():
        skill_section = f"## Skill\n{skill_content.strip()}\n\n"
    else:
        skill_section = ""
    return load_prompt("rollout_system", env="searchqa").format(skill_section=skill_section)


def _build_user(
    question: str,
    context: str,
    *,
    diagnostic_mode: bool = False,
    diagnostic_instruction: str = "",
    diagnostic_trace_context: str = "",
) -> str:
    context = _truncate_context(context)
    parts = [
        f"## Context\n{context}",
        f"## Question\n{question}",
    ]
    if diagnostic_trace_context.strip():
        parts.append(
            "## Previous Codex Trace Snapshot\n"
            "This is a partial transcript from an earlier attempt. Use it as your current reasoning context.\n\n"
            f"{diagnostic_trace_context.strip()}"
        )
    if diagnostic_mode and diagnostic_instruction.strip():
        parts.append(f"## Training Readout\n{diagnostic_instruction.strip()}")
    return "\n\n".join(parts)


def _build_codex_skill(skill_content: str) -> str:
    return render_skill_md(
        skill_content,
        description="Dynamic ReflACT skill for solving the current SearchQA example.",
        preamble=(
            "Use this skill when solving the current SearchQA task.\n"
            "Read the provided context carefully, ground the answer in that context,\n"
            "and return the final answer inside <answer>...</answer>."
        ),
    )


def _run_codex_once(
    *,
    pred_dir: str,
    skill_content: str,
    question: str,
    context: str,
    model: str,
    timeout: int,
    diagnostic_mode: bool = False,
    diagnostic_instruction: str = "",
    diagnostic_trace_context: str = "",
    previous_response: str = "",
) -> tuple[str, str, str, str]:
    user = _build_user(
        question,
        context,
        diagnostic_mode=diagnostic_mode,
        diagnostic_instruction=diagnostic_instruction,
        diagnostic_trace_context=diagnostic_trace_context,
    )
    task_parts = [user]
    if previous_response:
        task_parts.append(
            "## Previous Attempt\n"
            f"{previous_response}\n\n"
            "Review it against the same context and question. If needed, correct it."
        )
    task_text = "\n\n".join(task_parts)
    skill_md = _build_codex_skill(skill_content)
    work_dir = os.path.join(pred_dir, "codex_exec")
    prepare_workspace(
        work_dir=work_dir,
        skill_md=skill_md,
        task_text=task_text,
    )
    prompt = (
        "Solve the SearchQA task below without using tools.\n\n"
        f"## Skill\n{skill_content.strip()}\n\n"
        f"{task_text}\n\n"
        "Return only the final answer inside <answer>...</answer>."
    )
    final_message, raw = run_target_exec(
        work_dir=work_dir,
        prompt=prompt,
        model=model,
        timeout=timeout,
    )
    return final_message or raw, raw, skill_md, task_text


# ── Single-item execution ───────────────────────────────────────────────────


def _parse_microbatch_response(response: str) -> dict[str, str]:
    """Parse a JSON object mapping item ids to tagged answers."""
    payload = extract_json(response)
    if not isinstance(payload, dict):
        return {}
    return {
        str(item_id): str(answer).strip()
        for item_id, answer in payload.items()
        if str(answer).strip()
    }


def _build_microbatch_user(items: list[dict]) -> str:
    parts = [
        "## Multiple Questions",
        (
            "Answer every item independently. Return exactly one JSON object and no "
            "additional prose. Each key must be the item id and each value must be "
            "the final answer inside <answer>...</answer>."
        ),
    ]
    for item in items:
        parts.append(
            f"### Item id={item['id']}\n"
            f"## Context\n{_truncate_context(item.get('context', ''))}\n\n"
            f"## Question\n{item['question']}"
        )
    return "\n\n".join(parts)


def _microbatch_result(item: dict, response: str) -> dict:
    item_id = str(item["id"])
    question = item["question"]
    gold_answers = _gold_answers(item)
    eval_result = evaluate(response, gold_answers)
    result = {
        "id": item_id,
        "question": question,
        "em": eval_result["em"],
        "f1": eval_result["f1"],
        "sub_em": eval_result["sub_em"],
        "hard": int(eval_result["em"]),
        "soft": eval_result["f1"],
        "predicted_answer": eval_result["predicted_answer"],
        "gold_answers": gold_answers,
        "response": response,
        "fail_reason": "",
        "agent_ok": True,
        "n_turns": 1,
        "microbatch": True,
    }
    if eval_result["em"] < 1.0:
        result["fail_reason"] = (
            f"EM=0: predicted '{eval_result['predicted_answer']}' "
            f"but expected {gold_answers}"
        )
    return result


def _process_microbatch(
    items: list[dict],
    out_root: str,
    skill_content: str,
    max_turns: int,
    diagnostic_mode: bool,
    diagnostic_instruction: str,
    diagnostic_trace_context_by_id: dict[str, str] | None,
    exec_timeout: int,
    max_completion_tokens: int,
) -> list[dict]:
    """Answer a small independent item batch with one model call."""
    del max_turns, diagnostic_instruction, diagnostic_trace_context_by_id
    if diagnostic_mode:
        return [
            process_one(
                item,
                out_root,
                skill_content,
                exec_timeout=exec_timeout,
                max_completion_tokens=max_completion_tokens,
            )
            for item in items
        ]

    user = _build_microbatch_user(items)
    try:
        if is_target_exec_backend():
            from skillopt.model import azure_openai as _llm

            group = hashlib.sha256(
                "|".join(str(item["id"]) for item in items).encode("utf-8")
            ).hexdigest()[:16]
            group_dir = os.path.join(out_root, "_microbatch", group)
            skill_md = _build_codex_skill(skill_content)
            prepare_workspace(
                work_dir=group_dir,
                skill_md=skill_md,
                task_text=user,
            )
            response, raw = run_target_exec(
                work_dir=group_dir,
                prompt=(
                    "Solve the SearchQA items below without using tools.\n\n"
                    f"## Skill\n{skill_content.strip()}\n\n"
                    f"{user}\n\n"
                    "Return exactly one JSON object mapping item id to its "
                    "<answer> response."
                ),
                model=_llm.TARGET_DEPLOYMENT,
                timeout=exec_timeout,
            )
            system = skill_md
        else:
            system = _build_system(skill_content)
            response, _usage = chat_target(
                system=system,
                user=user,
                max_completion_tokens=max_completion_tokens,
                retries=5,
                stage="rollout",
                timeout=exec_timeout,
            )
            raw = ""
    except Exception:
        return [
            process_one(
                item,
                out_root,
                skill_content,
                max_turns=1,
                diagnostic_mode=False,
                exec_timeout=exec_timeout,
                max_completion_tokens=max_completion_tokens,
            )
            for item in items
        ]

    answers = _parse_microbatch_response(response)
    expected = {str(item["id"]) for item in items}
    if not expected.issubset(answers):
        return [
            process_one(
                item,
                out_root,
                skill_content,
                max_turns=1,
                diagnostic_mode=False,
                exec_timeout=exec_timeout,
                max_completion_tokens=max_completion_tokens,
            )
            for item in items
        ]

    rows = []
    for item in items:
        item_id = str(item["id"])
        answer = answers[item_id]
        row = _microbatch_result(item, answer)
        pred_dir = confined_task_output_dir(out_root, item_id)
        os.makedirs(pred_dir, exist_ok=True)
        with open(os.path.join(pred_dir, "target_system_prompt.txt"), "w") as handle:
            handle.write(system)
        with open(os.path.join(pred_dir, "target_user_prompt.txt"), "w") as handle:
            handle.write(user)
        with open(os.path.join(pred_dir, "conversation.json"), "w") as handle:
            json.dump(
                [
                    {"type": "message", "turn": 1, "content": answer},
                    {
                        "role": "system",
                        "content": (
                            f"[EVALUATION RESULT]\n"
                            f"Question: {item['question']}\n"
                            f"Predicted answer: {row['predicted_answer']!r}\n"
                            f"Gold answers: {row['gold_answers']!r}\n"
                            f"Exact Match: {row['em']}\n"
                            f"F1: {row['soft']:.4f}"
                        ),
                    },
                ],
                handle,
                ensure_ascii=False,
                indent=2,
            )
        if raw:
            from skillopt.model.codex_harness import _persist_codex_artifacts

            _persist_codex_artifacts(
                os.path.join(pred_dir, "codex_exec"),
                raw,
                answer,
            )
        rows.append(row)
    return rows


def process_one(
    item: dict,
    out_root: str,
    skill_content: str,
    max_turns: int = 1,
    diagnostic_mode: bool = False,
    diagnostic_instruction: str = "",
    diagnostic_trace_context: str = "",
    exec_timeout: int = 120,
    max_completion_tokens: int = 16384,
) -> dict:
    """Process a single QA item: run agent + evaluate.

    Parameters
    ----------
    item : dict
        Must have keys: ``id``, ``question``, ``context``, ``answers``.
    out_root : str
        Output directory (predictions saved under ``predictions/<id>/``).
    skill_content : str
        Current skill document text.
    max_turns : int
        Max reasoning turns (1 = single-turn QA).

    Returns
    -------
    dict
        Result with ``hard`` (EM as int), ``soft`` (F1), etc.
    """
    item_id = str(item["id"])
    pred_dir = confined_task_output_dir(out_root, item_id)
    question = item["question"]
    context = item.get("context", "")
    gold_answers = _gold_answers(item)

    result = {
        "id": item_id,
        "question": question,
        "em": 0.0,
        "f1": 0.0,
        "sub_em": 0.0,
        "hard": 0,
        "soft": 0.0,
        "predicted_answer": "",
        "gold_answers": gold_answers,
        "response": "",
        "fail_reason": "",
        "agent_ok": False,
        "n_turns": 0,
    }

    try:
        os.makedirs(pred_dir, exist_ok=True)

        if is_target_exec_backend():
            from skillopt.model import azure_openai as _llm

            conversation: list[dict] = []
            response = ""
            system = ""
            user = ""
            for turn in range(max_turns):
                response, raw, system, user = _run_codex_once(
                    pred_dir=pred_dir,
                    skill_content=skill_content,
                    question=question,
                    context=context,
                    model=_llm.TARGET_DEPLOYMENT,
                    timeout=exec_timeout,
                    diagnostic_mode=diagnostic_mode if turn == 0 else False,
                    diagnostic_instruction=diagnostic_instruction if turn == 0 else "",
                    diagnostic_trace_context=diagnostic_trace_context if turn == 0 else "",
                    previous_response=response if turn > 0 else "",
                )
                conversation.append({"type": "message", "turn": turn + 1, "content": response})
                if turn > 0 and "<answer>" in response.lower():
                    break

            result["response"] = response
            result["agent_ok"] = True
            result["n_turns"] = len(conversation)

            with open(os.path.join(pred_dir, "target_system_prompt.txt"), "w") as f:
                f.write(system)
            with open(os.path.join(pred_dir, "target_user_prompt.txt"), "w") as f:
                f.write(user)
            with open(os.path.join(pred_dir, "conversation.json"), "w") as f:
                json.dump(conversation, f, ensure_ascii=False, indent=2)

            eval_result = evaluate(response, gold_answers)
            result["em"] = eval_result["em"]
            result["f1"] = eval_result["f1"]
            result["sub_em"] = eval_result["sub_em"]
            result["predicted_answer"] = eval_result["predicted_answer"]
            result["hard"] = int(eval_result["em"])
            result["soft"] = eval_result["f1"]
            if eval_result["em"] < 1.0:
                result["fail_reason"] = (
                    f"EM=0: predicted '{eval_result['predicted_answer']}' "
                    f"but expected {gold_answers}"
                )
            eval_detail = (
                f"[EVALUATION RESULT]\n"
                f"Question: {question}\n"
                f"Predicted answer: {eval_result['predicted_answer']!r}\n"
                f"Gold answers: {gold_answers!r}\n"
                f"Exact Match: {eval_result['em']}\n"
                f"F1: {eval_result['f1']:.4f}"
            )
            conversation.append({"role": "system", "content": eval_detail})
            with open(os.path.join(pred_dir, "conversation.json"), "w") as f:
                json.dump(conversation, f, ensure_ascii=False, indent=2)
            return result

        system = _build_system(skill_content)
        user = _build_user(
            question,
            context,
            diagnostic_mode=diagnostic_mode,
            diagnostic_instruction=diagnostic_instruction,
            diagnostic_trace_context=diagnostic_trace_context,
        )

        conversation: list[dict] = []
        response = ""

        for turn in range(max_turns):
            if turn == 0:
                resp_text, _ = chat_target(
                    system=system, user=user,
                    max_completion_tokens=max_completion_tokens,
                    retries=5, stage="rollout",
                    timeout=exec_timeout,
                )
            else:
                # chat_target keeps no history, so resend the context and
                # question, as the Codex path does in later turns.
                refinement = (
                    f"{_build_user(question, context)}\n\n"
                    f"## Previous Attempt\n"
                    f"Your previous answer was:\n{response}\n\n"
                    f"Review it against the context and question. "
                    f"If correct, repeat it. If wrong, provide a corrected answer.\n"
                    f"Use <answer>...</answer> tags for your final answer."
                )
                resp_text, _ = chat_target(
                    system=system, user=refinement,
                    max_completion_tokens=max_completion_tokens,
                    retries=5, stage="rollout",
                    timeout=exec_timeout,
                )

            response = resp_text
            conversation.append({"type": "message", "turn": turn + 1, "content": resp_text})

            if turn > 0 and "<answer>" in resp_text.lower():
                break

        result["response"] = response
        result["agent_ok"] = True
        result["n_turns"] = len(conversation)

        # Save conversation
        with open(os.path.join(pred_dir, "target_system_prompt.txt"), "w") as f:
            f.write(system)
        with open(os.path.join(pred_dir, "target_user_prompt.txt"), "w") as f:
            f.write(user)
        with open(os.path.join(pred_dir, "conversation.json"), "w") as f:
            json.dump(conversation, f, ensure_ascii=False, indent=2)

        # Evaluate
        eval_result = evaluate(response, gold_answers)
        result["em"] = eval_result["em"]
        result["f1"] = eval_result["f1"]
        result["sub_em"] = eval_result["sub_em"]
        result["predicted_answer"] = eval_result["predicted_answer"]
        result["hard"] = int(eval_result["em"])
        result["soft"] = eval_result["f1"]

        if eval_result["em"] < 1.0:
            result["fail_reason"] = (
                f"EM=0: predicted '{eval_result['predicted_answer']}' "
                f"but expected {gold_answers}"
            )

        # Append eval details to conversation for the analyst
        eval_detail = (
            f"[EVALUATION RESULT]\n"
            f"Question: {question}\n"
            f"Predicted answer: {eval_result['predicted_answer']!r}\n"
            f"Gold answers: {gold_answers!r}\n"
            f"Exact Match: {eval_result['em']}\n"
            f"F1: {eval_result['f1']:.4f}"
        )
        conversation.append({
            "role": "system",
            "content": eval_detail,
        })
        # Re-save enriched conversation
        with open(os.path.join(pred_dir, "conversation.json"), "w") as f:
            json.dump(conversation, f, ensure_ascii=False, indent=2)

    except Exception as e:  # noqa: BLE001
        result["fail_reason"] = f"error: {e}"

    return result


# ── Batch execution ──────────────────────────────────────────────────────────


def run_batch(
    items: list[dict],
    out_root: str,
    skill_content: str,
    max_turns: int = 1,
    exec_timeout: int = 120,
    workers: int = 64,
    max_completion_tokens: int = 16384,
    diagnostic_mode: bool = False,
    diagnostic_instruction: str = "",
    diagnostic_trace_context_by_id: dict[str, str] | None = None,
    task_timeout: int = 600,
    rollout_microbatch_size: int = 1,
) -> list[dict]:
    """Run QA agent on all items with ThreadPoolExecutor. Resume-aware."""
    task_timeout = max(int(task_timeout), int(exec_timeout) + 60)
    rollout_microbatch_size = max(1, int(rollout_microbatch_size))
    results_path = os.path.join(out_root, "results.jsonl")
    os.makedirs(out_root, exist_ok=True)

    # Resume: load already-done
    done_ids: set[str] = set()
    existing: list[dict] = []
    if os.path.exists(results_path):
        with open(results_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done_ids.add(str(r["id"]))
                    existing.append(r)
                except Exception:
                    pass

    pending = [it for it in items if str(it["id"]) not in done_ids]
    if not pending:
        _raise_on_systemic_failure(existing)
        return existing

    total = len(existing) + len(pending)
    completed = len(existing)
    correct_count = sum(1 for r in existing if r.get("hard", 0))
    if existing:
        print(f"    [rollout] resuming: {completed}/{total} already done", flush=True)

    results = list(existing)

    def _timeout_result(item: dict) -> dict:
        return {
            "id": str(item["id"]),
            "question": item.get("question", ""),
            "task_description": item.get("question", ""),
            "task_type": item.get("task_type") or "searchqa",
            "hard": 0,
            "soft": 0.0,
            "predicted_answer": "",
            "response": "",
            "fail_reason": f"task-timeout-{task_timeout}s",
            "agent_ok": False,
            "n_turns": 0,
            "gold_answer": _gold_answers(item),
            "phase": "timeout",
        }

    def _error_result(item: dict, exc: Exception) -> dict:
        row = _timeout_result(item)
        row["phase"] = "error"
        row["fail_reason"] = f"unexpected: {type(exc).__name__}: {exc}"
        return row

    started_at: dict[str, float] = {}

    if (
        rollout_microbatch_size > 1
        and max_turns == 1
        and not diagnostic_mode
        and not diagnostic_trace_context_by_id
    ):
        groups = [
            pending[index:index + rollout_microbatch_size]
            for index in range(0, len(pending), rollout_microbatch_size)
        ]
    else:
        groups = [[item] for item in pending]

    def _run_group(group: list[dict]) -> list[dict]:
        start = time.time()
        for item in group:
            started_at[str(item["id"])] = start
        if len(group) == 1:
            item = group[0]
            return [
                process_one(
                    item,
                    out_root,
                    skill_content,
                    max_turns,
                    diagnostic_mode,
                    diagnostic_instruction,
                    (diagnostic_trace_context_by_id or {}).get(str(item["id"]), ""),
                    exec_timeout,
                    max_completion_tokens,
                )
            ]
        return _process_microbatch(
            group,
            out_root,
            skill_content,
            max_turns,
            diagnostic_mode,
            diagnostic_instruction,
            diagnostic_trace_context_by_id,
            exec_timeout,
            max_completion_tokens,
        )

    with open(results_path, "a") as outf:
        ex = ThreadPoolExecutor(max_workers=workers)
        try:
            futs = {ex.submit(_run_group, group): group for group in groups}
            pending_futs = set(futs)
            while pending_futs:
                done, _ = wait(pending_futs, timeout=5, return_when=FIRST_COMPLETED)
                now = time.time()
                timed_out = [
                    fut for fut in pending_futs - done
                    if any(
                        str(item["id"]) in started_at
                        and now - started_at[str(item["id"])] >= task_timeout
                        for item in futs[fut]
                    )
                ]
                for fut in done:
                    pending_futs.remove(fut)
                    group = futs[fut]
                    try:
                        res_rows = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        res_rows = [_error_result(item, exc) for item in group]
                    by_id = {str(row.get("id")): row for row in res_rows}
                    for item in group:
                        res = by_id.get(str(item["id"])) or _error_result(
                            item,
                            RuntimeError("microbatch omitted item result"),
                        )
                        results.append(res)
                        completed += 1
                        if res.get("hard", 0):
                            correct_count += 1
                        acc = correct_count / completed if completed else 0
                        print(
                            f"    [rollout] {completed}/{total} "
                            f"(acc={acc:.3f}) id={res['id']} "
                            f"hard={res.get('hard', '?')}",
                            flush=True,
                        )
                        outf.write(json.dumps(res, ensure_ascii=False) + "\n")
                        outf.flush()
                for fut in timed_out:
                    pending_futs.remove(fut)
                    fut.cancel()
                    for item in futs[fut]:
                        res = _timeout_result(item)
                        results.append(res)
                        completed += 1
                        acc = correct_count / completed if completed else 0
                        print(
                            f"    [rollout] {completed}/{total} "
                            f"(acc={acc:.3f}) id={res['id']} TIMEOUT",
                            flush=True,
                        )
                        outf.write(json.dumps(res, ensure_ascii=False) + "\n")
                        outf.flush()
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    _raise_on_systemic_failure(results)
    return results
