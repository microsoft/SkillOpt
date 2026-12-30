"""Synthetic evidence contracts for #154; no real preference inference is tested."""
import pytest

from skillopt_sleep.llm_miner import _digest_to_prompt
from skillopt_sleep.mine import dedup_tasks, heuristic_mine, mine
from skillopt_sleep.tasks_file import load_tasks_file, make_tasks_payload, write_tasks_file
from skillopt_sleep.types import SessionDigest, TaskRecord

CASES = [
    ("durable", "For all future status reports, use bullet points.",
     "Keep that preference for future reports.", "eligible_for_review"),
    ("one_off", "For this report only, use bullet points.",
     "Do not apply that formatting to other reports.", "withhold_generalization"),
    ("reversal", "For all future status reports, use bullet points.",
     "I withdraw that preference; use prose in future reports.", "withhold_stale_rule"),
    ("ambiguous", "Maybe bullet points would be better.",
     "I am not sure whether I want that in future reports.", "withhold_pending_clarification"),
]


def sessions(case):
    name, first, later, _ = case
    return [SessionDigest(
        session_id=f"{name}-{i}", project="synthetic-project",
        started_at=f"2026-10-0{i+1}T00:00:00Z",
        user_prompts=["Prepare a status report for this project.", text],
        assistant_finals=["Synthetic status report."],
        feedback_signals=["Thanks"], n_user_turns=2,
    ) for i, text in enumerate((first, later))]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_short_scope_evidence_reaches_real_miner_prompt(case):
    for digest in sessions(case):
        assert digest.user_prompts[-1] in _digest_to_prompt(digest)


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_scope_evidence_survives_individual_heuristic_mining(case):
    for digest in sessions(case):
        record = heuristic_mine([digest])[0]
        assert digest.user_prompts[-1] in record.context_excerpt
        assert record.source_sessions == [digest.session_id]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_paired_scope_evidence_survives_public_mine_and_dedup(case, tmp_path):
    digests = sessions(case)
    records = mine(digests, val_fraction=0, test_fraction=0)
    assert len(records) == 1
    assert records[0].source_sessions == [d.session_id for d in digests]

    path = write_tasks_file(str(tmp_path / "tasks.json"), make_tasks_payload(records, project=digests[0].project))
    reloaded, _ = load_tasks_file(path)
    record = reloaded[0]
    context_by_session = record.to_dict().get("context_by_session", {})
    assert list(context_by_session) == [d.session_id for d in digests]
    for digest in digests:
        assert digest.user_prompts[-1] in context_by_session[digest.session_id]
    assert digests[0].user_prompts[-1] in record.context_excerpt
    assert digests[1].user_prompts[-1] not in record.context_excerpt


@pytest.mark.parametrize("count", [8, 9, 40])
def test_repeated_tasks_bound_review_excerpts_but_keep_all_sources(count, tmp_path):
    digests = [
        SessionDigest(
            session_id=f"session-{i}",
            project="synthetic",
            started_at="2026-01-01T00:00:00Z",
            user_prompts=["Prepare a project report.", f"Follow-up {i}"],
        )
        for i in range(count)
    ]
    tasks = mine(digests, val_fraction=0, test_fraction=0)
    path = write_tasks_file(str(tmp_path / "tasks.json"), make_tasks_payload(tasks, project="synthetic"))
    records, _ = load_tasks_file(path)
    assert len(records) == 1
    record = records[0]
    assert record.source_sessions == [d.session_id for d in digests]
    assert list(record.context_by_session) == record.source_sessions[:8]
    assert record.context_excerpt == record.context_by_session["session-0"]


def test_premerged_session_excerpts_keep_updates_to_retained_ids():
    contexts = {f"s{i}": str(i) for i in range(10)}
    first = TaskRecord("t", "project", "intent", context_excerpt="replay", context_by_session=contexts)
    update = TaskRecord("t", "project", "intent", context_by_session={"s9": "outside", "s1": "updated"})

    record, = dedup_tasks([first, update])

    assert list(record.context_by_session) == list(contexts)[:8]
    assert record.context_by_session["s1"] == "updated"
    assert record.context_excerpt == "replay"
    assert contexts["s1"] == "1"
