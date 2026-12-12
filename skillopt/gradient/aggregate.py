"""ReflACT Aggregate stage — hierarchical patch merging.

The Aggregate stage takes independently-generated patches from the Reflect
stage and merges them into a single coherent patch via hierarchical LLM calls.
Failure-driven patches take priority over success-driven ones.
"""

from __future__ import annotations

import json
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy

from skillopt.model import chat_optimizer
from skillopt.optimizer.meta_skill import format_meta_skill_context
from skillopt.optimizer.skill import apply_patch
from skillopt.optimizer.update_modes import (
    get_payload_items,
    is_full_rewrite_minibatch_mode,
    is_rewrite_mode,
    normalize_update_mode,
    payload_key,
    payload_label,
)
from skillopt.prompts import load_prompt
from skillopt.utils import extract_json

_SOURCE_EDIT_IDS = "_source_edit_ids"
_DISCARDED_SOURCE_EDIT_IDS = "_discarded_source_edit_ids"


def _tag_source_edits(patches: list[dict], prefix: str) -> list[dict]:
    """Attach temporary provenance IDs so merge decisions can be checked."""
    tagged = deepcopy(patches)
    for patch_index, patch in enumerate(tagged):
        patch.pop(_DISCARDED_SOURCE_EDIT_IDS, None)
        for edit_index, edit in enumerate(get_payload_items(patch, "patch")):
            edit[_SOURCE_EDIT_IDS] = [f"{prefix}:{patch_index}:{edit_index}"]
    return tagged


def _validate_patch_merge(
    skill_content: str,
    source_patches: list[dict],
    merged: dict,
) -> str | None:
    """Return a reason when a claimed source replacement was lost in merging.

    Source IDs must be accounted for as either carried by an output edit or
    intentionally discarded. For carried replacements, applying the merge
    must change the source target in place or retain the source replacement
    within the merged edit that covers it. This is deliberately conservative:
    a correction copied elsewhere does not count as replacing the old rule,
    while a replacement that keeps a heading and adds guidance is allowed.
    """
    source_edits: dict[str, dict] = {}
    for patch in source_patches:
        for edit in get_payload_items(patch, "patch"):
            ids = edit.get(_SOURCE_EDIT_IDS, [])
            if isinstance(ids, list):
                for source_id in ids:
                    if isinstance(source_id, str):
                        source_edits[source_id] = edit

    output_edits = get_payload_items(merged, "patch")
    carried: set[str] = set()
    for edit in output_edits:
        ids = edit.get(_SOURCE_EDIT_IDS, [])
        if not isinstance(ids, list) or any(not isinstance(source_id, str) for source_id in ids):
            return "merged edits contain invalid source references"
        if len(ids) != len(set(ids)):
            return "merged edit contains duplicate source references"
        for source_id in carried.intersection(ids):
            if source_edits.get(source_id, {}).get("op") == "replace":
                return f"source replacement {source_id} was carried by multiple edits"
        carried.update(ids)
    discarded = merged.get(_DISCARDED_SOURCE_EDIT_IDS, [])
    if not isinstance(discarded, list) or any(not isinstance(source_id, str) for source_id in discarded):
        return "merge did not report intentionally discarded source edits"
    if len(discarded) != len(set(discarded)):
        return "merge reported duplicate discarded source references"
    if carried.intersection(discarded) or carried.union(discarded) != set(source_edits):
        return "merge must account for every source edit as carried or discarded"

    result_skill = apply_patch(skill_content, {"edits": output_edits})
    for edit in output_edits:
        for source_id in edit.get(_SOURCE_EDIT_IDS, []):
            source = source_edits[source_id]
            if source.get("op") != "replace":
                continue
            target = str(source.get("target", ""))
            content = str(source.get("content", ""))
            if not target or target not in result_skill:
                continue
            source_start = skill_content.find(target)
            source_end = source_start + len(target)
            merged_target = str(edit.get("target", ""))
            merged_start = skill_content.find(merged_target) if merged_target else -1
            merged_end = merged_start + len(merged_target)
            covers_source = merged_start >= 0 and merged_start <= source_start and merged_end >= source_end
            if not covers_source or not content or content not in str(edit.get("content", "")):
                return f"source replacement {source_id} was claimed but not preserved in place"
    return None


def _strip_source_metadata(patch: dict) -> dict:
    """Remove merge-only provenance from the public patch payload."""
    cleaned = deepcopy(patch)
    cleaned.pop(_DISCARDED_SOURCE_EDIT_IDS, None)
    for edit in get_payload_items(cleaned, "patch"):
        edit.pop(_SOURCE_EDIT_IDS, None)
    return cleaned


# ── Internal helpers ──────────────────────────────────────────────────────────


def _merge_batch(
    skill_content: str,
    patches: list[dict],
    system_prompt: str,
    update_mode: str,
    meta_skill_context: str = "",
    level: int = 1,
    *,
    provenance_failures: list[dict] | None = None,
    group: str = "",
) -> dict:
    """Call optimizer LLM to merge a batch of patches into one."""
    patches_text = json.dumps(patches, ensure_ascii=False, indent=2)
    user = (
        f"## Current Skill\n{skill_content}\n\n"
        f"## Patches to merge ({len(patches)} total, merge level {level})\n{patches_text}"
    )
    optimizer_ctx = format_meta_skill_context(meta_skill_context)
    if optimizer_ctx:
        user = f"{optimizer_ctx}\n\n{user}"
    provenance_failure = False
    try:
        response, _ = chat_optimizer(
            system=system_prompt,
            user=user,
            max_completion_tokens=64000 if is_full_rewrite_minibatch_mode(update_mode) else 16384,
            retries=3,
            stage="merge",
        )
        merged = extract_json(response)
        key = payload_key(update_mode)
        items = merged.get(key) if isinstance(merged, dict) else None
        if isinstance(items, list) and all(isinstance(e, dict) for e in items):
            if update_mode == "patch" and any(
                _SOURCE_EDIT_IDS in edit for patch in patches for edit in get_payload_items(patch, update_mode)
            ):
                reason = _validate_patch_merge(skill_content, patches, merged)
                if reason is not None:
                    provenance_failure = True
                    if provenance_failures is not None:
                        provenance_failures.append({"group": group, "level": level, "reason": reason})
                    warnings.warn(
                        f"Patch merge failed provenance validation ({reason}); using fallback",
                        stacklevel=2,
                    )
                    items = None
            if items is not None:
                for e in items:
                    e["merge_level"] = level
                return merged
    except Exception:  # noqa: BLE001 — optimizer/provider failures must fall back
        warnings.warn(
            "Optimizer call or parsing failed during batch merge; using fallback",
            stacklevel=2,
        )
    else:
        if provenance_failure:
            # The specific provenance warning above is sufficient.
            items = None
        else:
            warnings.warn(
                "Optimizer returned unusable output during batch merge; using fallback",
                stacklevel=2,
            )
    # Fallback: concatenate all edits
    all_edits = []
    for p in patches:
        for e in get_payload_items(p, update_mode):
            e.setdefault("merge_level", level)
            all_edits.append(e)
    return {"reasoning": "fallback concatenation", payload_key(update_mode): all_edits}


def _hierarchical_merge(
    skill_content: str,
    patches: list[dict],
    system_prompt: str,
    update_mode: str,
    batch_size: int,
    verbose: bool,
    label: str = "",
    workers: int = 16,
    meta_skill_context: str = "",
    provenance_failures: list[dict] | None = None,
) -> dict:
    """Hierarchically merge N patches using the given system prompt.

    Same-level batches are executed in PARALLEL via ThreadPoolExecutor.
    batch_size values < 2 are clamped to 2 so each merge level shrinks
    (values < 2 cannot make progress). Trainer-level config validation
    separately enforces merge_batch_size >= 2; this clamp is defense-in-depth.
    """
    if not patches:
        return {"reasoning": "no patches", payload_key(update_mode): []}
    if len(patches) == 1:
        return patches[0]

    batch_size = max(2, batch_size)
    current = list(patches)
    level = 0
    while len(current) > 1:
        level += 1
        batches: list[tuple[int, list[dict]]] = []
        for i in range(0, len(current), batch_size):
            batch = current[i : i + batch_size]
            if update_mode == "patch" and level > 1 and len(batch) > 1:
                # A non-replacement can split into multiple edits. Give each
                # fragment its own ID so the next merge accounts for all of them.
                batch = _tag_source_edits(batch, f"{label}:{level}:{i}")
            batches.append((i, batch))

        if verbose:
            print(
                f"    [aggregate {label}] level={level}  "
                f"{len(current)} patches → {len(batches)} batches "
                f"(parallel, batch_size={batch_size})"
            )

        next_level: list[dict | None] = [None] * len(batches)

        to_merge: list[tuple[int, list[dict]]] = []
        for idx, (i, batch) in enumerate(batches):
            if len(batch) == 1:
                next_level[idx] = batch[0]
            else:
                to_merge.append((idx, batch))

        if to_merge:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {
                    ex.submit(
                        _merge_batch,
                        skill_content,
                        batch,
                        system_prompt,
                        update_mode,
                        meta_skill_context,
                        level,
                        provenance_failures=provenance_failures,
                        group=label,
                    ): idx
                    for idx, batch in to_merge
                }
                for fut in as_completed(futs):
                    idx = futs[fut]
                    next_level[idx] = fut.result()
                    if verbose:
                        batch_i, batch_data = batches[idx]
                        n_edits = len(get_payload_items(next_level[idx], update_mode))
                        print(
                            f"      [aggregate {label}] level={level} "
                            f"batch [{batch_i}:{batch_i + len(batch_data)}] "
                            f"→ 1 patch ({n_edits} {payload_label(update_mode)})"
                        )

        current = [x for x in next_level if x is not None]

    return current[0]


# ── Public API ────────────────────────────────────────────────────────────────


def merge_patches(
    skill_content: str,
    failure_patches: list[dict],
    success_patches: list[dict],
    batch_size: int = 8,
    verbose: bool = True,
    workers: int = 16,
    update_mode: str = "patch",
    meta_skill_context: str = "",
    provenance_failures: list[dict] | None = None,
) -> dict:
    """Failure-first hierarchical merge with support count tracking.

    1. Merge failure patches independently (parallel)
    2. Merge success patches independently (parallel)
    3. Final merge: combine both groups with failure priority

    Returns a merged :class:`~skillopt.types.Patch` dict (``edits`` + ``reasoning``).
    """
    if verbose:
        print(
            f"    [3/6 AGGREGATE] "
            f"failure={len(failure_patches)} success={len(success_patches)} "
            f"(parallel, workers={workers})"
        )

    update_mode = normalize_update_mode(update_mode)
    if is_full_rewrite_minibatch_mode(update_mode):
        merge_failure_prompt = load_prompt("merge_failure_full_rewrite")
        merge_success_prompt = load_prompt("merge_success_full_rewrite")
        merge_final_prompt = load_prompt("merge_final_full_rewrite")
    elif is_rewrite_mode(update_mode):
        merge_failure_prompt = load_prompt("merge_failure_rewrite")
        merge_success_prompt = load_prompt("merge_success_rewrite")
        merge_final_prompt = load_prompt("merge_final_rewrite")
    else:
        merge_failure_prompt = load_prompt("merge_failure")
        merge_success_prompt = load_prompt("merge_success")
        merge_final_prompt = load_prompt("merge_final")

    if update_mode == "patch":
        failure_patches = _tag_source_edits(failure_patches, "failure")
        success_patches = _tag_source_edits(success_patches, "success")

    failure_merged = _hierarchical_merge(
        skill_content,
        failure_patches,
        merge_failure_prompt,
        update_mode,
        batch_size,
        verbose,
        label="failure",
        workers=workers,
        meta_skill_context=meta_skill_context,
        provenance_failures=provenance_failures,
    )

    success_merged = _hierarchical_merge(
        skill_content,
        success_patches,
        merge_success_prompt,
        update_mode,
        batch_size,
        verbose,
        label="success",
        workers=workers,
        meta_skill_context=meta_skill_context,
        provenance_failures=provenance_failures,
    )

    f_edits = get_payload_items(failure_merged, update_mode)
    s_edits = get_payload_items(success_merged, update_mode)

    if not f_edits and not s_edits:
        return {"reasoning": "no updates from either group", payload_key(update_mode): []}
    if not s_edits:
        return _strip_source_metadata(failure_merged) if update_mode == "patch" else failure_merged
    if not f_edits:
        return _strip_source_metadata(success_merged) if update_mode == "patch" else success_merged

    combined_patches = [failure_merged, success_merged]
    if update_mode == "patch":
        combined_patches = _tag_source_edits(combined_patches, "final")
    combined_text = json.dumps(combined_patches, ensure_ascii=False, indent=2)
    if is_full_rewrite_minibatch_mode(update_mode):
        item_label = payload_label(update_mode)
        user = (
            f"## Current Skill\n{skill_content}\n\n"
            f"## Two pre-merged candidate groups to combine\n"
            f"Group 1 (from failed trajectories): "
            f"{len(f_edits)} {item_label}\n"
            f"Group 2 (from successful trajectories): "
            f"{len(s_edits)} {item_label}\n\n"
            f"{combined_text}"
        )
    else:
        user = (
            f"## Current Skill\n{skill_content}\n\n"
            f"## Two pre-merged patch groups to combine\n"
            f"Group 1 (failure-driven, HIGH priority): "
            f"{len(f_edits)} edits\n"
            f"Group 2 (success-driven, lower priority): "
            f"{len(s_edits)} edits\n\n"
            f"{combined_text}"
        )
    optimizer_ctx = format_meta_skill_context(meta_skill_context)
    if optimizer_ctx:
        user = f"{optimizer_ctx}\n\n{user}"
    provenance_failure = False
    try:
        response, _ = chat_optimizer(
            system=merge_final_prompt,
            user=user,
            max_completion_tokens=64000 if is_full_rewrite_minibatch_mode(update_mode) else 16384,
            retries=3,
            stage="merge",
        )
        final = extract_json(response)
        key = payload_key(update_mode)
        items = final.get(key) if isinstance(final, dict) else None
        if isinstance(items, list) and all(isinstance(e, dict) for e in items):
            if update_mode == "patch":
                reason = _validate_patch_merge(skill_content, combined_patches, final)
                if reason is not None:
                    provenance_failure = True
                    if provenance_failures is not None:
                        provenance_failures.append({"group": "final", "reason": reason})
                    warnings.warn(
                        f"Final patch merge failed provenance validation ({reason}); using fallback",
                        stacklevel=2,
                    )
                    items = None
            if items is not None:
                if verbose:
                    print(
                        f"    [aggregate final] "
                        f"{len(f_edits)}+{len(s_edits)} → {len(items)} {payload_label(update_mode)}"
                    )
                return _strip_source_metadata(final) if update_mode == "patch" else final
    except Exception:  # noqa: BLE001 — optimizer/provider failures must fall back
        warnings.warn(
            "Optimizer call or parsing failed during final merge; using fallback",
            stacklevel=2,
        )
    else:
        if not provenance_failure:
            warnings.warn(
                "Optimizer returned unusable output during final merge; using fallback",
                stacklevel=2,
            )

    fallback = {
        "reasoning": "fallback: failure first, then success",
        payload_key(update_mode): f_edits + s_edits,
    }
    return _strip_source_metadata(fallback) if update_mode == "patch" else fallback
