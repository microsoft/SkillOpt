# AppWorld Results

**The first three tables on this page were produced with an earlier revision of the AppWorld environment.** The current code re-tested some of those skills (see [Re-test with the current code](#re-test-with-the-current-code)), and the [Simplified recipe](#simplified-recipe) runs were trained and tested with the current code. The earlier revision differed in four ways:

- `{{ app_descriptions }}` was left unfilled, so the few-shot example showed that literal text where the app list should be;
- failure text was `fail_reason_style: legacy`;
- the system prompt mentioned an "enterprise workflow" and an "attached document";
- servers were started through the `appworld serve environment` CLI and not closed between tasks.

Test success rates (AppWorld task goal completion) on all 585 test tasks (`test_normal` 168 + `test_challenge` 417), for three executor / optimizer pairs. For setup and scoring, see [AppWorld Benchmark](appworld.md).

## Common settings

- Training: 4 epochs × 3 steps (batch 40) on the 90 train tasks, temperature 0.7.
- Selection: the 57 dev tasks, used only for the gates and the Best-skill choice.
- Test: run once per skill after training.
- "Best skill" is the skill with the best val score (the training step that produced it is given in parentheses). "Last skill" is the final skill. "= Best" means it is the same skill, tested once.
- Infrastructure failures, including failed model calls, count as failures.
- Each cell is one training run and one test run.

Columns:

| Column | Slow update | Per-step gate |
|---|---|---|
| slow update (Gated) | candidate must pass the selection gate | on |
| slow update (Force-accept) | written unconditionally | on |
| slow update (turned off) | off (meta skill stays on) | on |
| Accept Every Edit | written unconditionally | off (every candidate accepted; Best still tracked) |

"Trajectory budget" below is `optimizer.longitudinal_traj_char_budget`: the total characters of trajectories shown to the slow update and the meta skill. Longer inputs are middle-clipped to fit the optimizer's context.

## Qwen3.8-27B executor, Qwen3.8-27B optimizer

- Executor: Qwen3.8-27B (FP8), thinking off.
- Optimizer: Qwen3.8-27B (FP8), thinking off.
- Trajectory budget: 330,000 characters (never reached in these runs). `longitudinal_parse_retries`: 2.
- These runs correspond to `configs/appworld/qwen38_nothink_*.yaml`.

| Skill | slow update (Gated) | slow update (Force-accept) | slow update (turned off) | Accept Every Edit |
|---|---|---|---|---|
| No skill | 68.0% (398/585) | 68.0% (398/585) | 68.0% (398/585) | 68.0% (398/585) |
| Best skill | 84.6% (495/585) (step 8) | 86.7% (507/585) (step 10) | 75.7% (443/585) (step 3) | 86.5% (506/585) (step 1) |
| Last skill | 84.6% (495/585) (= Best) | 86.3% (505/585) | 75.7% (443/585) (= Best) | 87.5% (512/585) |

## Qwen3.5-4B executor, Qwen3.5-4B optimizer

- Executor: Qwen3.5-4B, thinking on.
- Optimizer: Qwen3.5-4B, thinking on.
- Trajectory budget: 480,000 characters. `longitudinal_parse_retries`: 2.

| Skill | slow update (Gated) | slow update (Force-accept) | slow update (turned off) | Accept Every Edit |
|---|---|---|---|---|
| No skill | 24.1% (141/585) | 24.1% (141/585) | 24.1% (141/585) | 24.1% (141/585) |
| Best skill | 30.9% (181/585) (step 6) | 29.2% (171/585) (step 1) | 29.7% (174/585) (step 8) | 34.5% (202/585) (step 9) |
| Last skill | 30.9% (181/585) (= Best) | 33.2% (194/585) | 29.7% (174/585) (= Best) | 35.0% (205/585) |

## Qwen3.5-4B executor, Qwen3.8-27B optimizer

- Executor: Qwen3.5-4B, thinking on.
- Optimizer: Qwen3.8-27B (FP8), thinking off.
- Trajectory budget: 480,000 characters for Gated and turned off, 330,000 for Force-accept and Accept Every Edit. `longitudinal_parse_retries`: 0.
- The columns therefore differ in the trajectory budget as well as in the slow-update setting.

| Skill | slow update (Gated) | slow update (Force-accept) | slow update (turned off) | Accept Every Edit |
|---|---|---|---|---|
| No skill | 24.1% (141/585) | 24.1% (141/585) | 24.1% (141/585) | 24.1% (141/585) |
| Best skill | 25.8% (151/585) (step 9) | 35.6% (208/585) (step 6) | 39.8% (233/585) (step 9) | 37.4% (219/585) (step 12) |
| Last skill | 25.8% (151/585) (= Best) | 35.0% (205/585) | 39.8% (233/585) (= Best) | 36.1% (211/585) |

## Findings

- **Skills beat No skill in every setting.** Every Best and Last skill in the three tables scores above No skill:
  - Qwen3.8 / Qwen3.8: +7.7 to +19.5 points.
  - 4B / 4B: +5.1 to +10.9 points.
  - 4B / Qwen3.8: +1.7 to +15.7 points.
- **A 4B optimizer gives smaller gains than a Qwen3.8 optimizer for the same 4B executor.** With the Qwen3.8 optimizer, three of the four columns end higher (best cell 39.8% vs 35.0%). The exception is Gated, where the 4B optimizer scored 30.9% vs 25.8%.
- **The slow update shows no consistent effect.**
  - Qwen3.8 / Qwen3.8: turned off is the lowest column. That run's val score reached 56/57 at step 3, and under the strict `>` gate only 57/57 could replace it afterwards, so it stopped changing early.
  - 4B / Qwen3.8: turned off is the highest column.
  - 4B / 4B: all four columns are within a few points of each other.

  Whether the slow update helps therefore depends on the setting, and single runs cannot separate it from run-to-run variation.
- **Small differences are noise.**
  - With the 4B executor, re-testing an identical skill moved its score by about ±2 points.
  - Across these runs' tests of the near-empty initial skill, scores ranged from 22.2% to 26.2%, against 24.1% for No skill.
  - Differences of a few points between cells, especially in the 4B tables, are within this range.
- **Val saturates with the Qwen3.8 executor.** Most candidates score 89–98% on the 57 val tasks, so the gate and the Best choice hinge on one or two tasks.

## Simplified recipe

A cheaper variant of Accept Every Edit, trained and tested with the current code. It makes three changes:

- **Fewer steps:** 2 epochs (6 steps) instead of 4 (12).
- **No slow update and no meta skill** (`optimizer.use_slow_update: false`, `optimizer.use_meta_skill: false`).
- **Val only at the end of each epoch** (`evaluation.selection_epoch_end_only: true`, which requires `use_gate: false`): the selection set runs on steps 3 and 6 only. Every candidate is accepted and the run ships the Last skill.

Configs: `configs/appworld/*_simplify.yaml`, trained with `--cfg-options train.num_epochs=2`.

Cost for Qwen3.8-27B / Qwen3.8-27B, thinking off:

| | Accept Every Edit (12 steps) | Simplified (6 steps) |
|---|---|---|
| Episodes during training (train rollouts + val) | 1,449 | 351 (−76%) |
| Executor prompt tokens during training | 197M | 40M (−79%) |

Test success on all 585 test tasks:

| Executor / optimizer (thinking) | No skill | Simplified, Last skill | Accept Every Edit, Last skill (12 steps) |
|---|---|---|---|
| Qwen3.8-27B off / Qwen3.8-27B off | 68.0% (398/585) ¹ | 85.5% (500/585) | 87.5% (512/585) ¹ |
| Qwen3.8-27B off / Qwen3.8-27B on | 68.0% (398/585) ¹ | 86.5% (506/585) | – |
| Qwen3.8-27B on / Qwen3.8-27B on | 77.4% (453/585) | 92.3% (540/585) | – |
| Qwen3.5-4B on / Qwen3.8-27B off | 25.0% (146/585) | 34.5% (202/585) | 36.1% (211/585) ¹ |
| Qwen3.5-4B on / Qwen3.5-4B on | 25.0% (146/585) | 9.2% (54/585) | 35.2% (206/585) |

¹ Earlier revision (tables above). The other cells use the current code. Sampling and token limits match the tables above (temperature 0.7, 16,384 tokens per executor call, 32,768 per optimizer call).

### Findings

- **With a strong optimizer, Simplified keeps the gain at about a quarter of the training cost.** The differences to the 12-step Accept Every Edit run are within noise:
  - Qwen3.8 / Qwen3.8: −2.0 points (tasks won / lost 27 / 39, two-sided sign test p = 0.18).
  - 4B / Qwen3.8: −1.5 points (p = 0.53).

  Both remain far above No skill (tasks won / lost against No skill: Qwen3.8 129 / 27, 4B / Qwen3.8 111 / 55).
- **Six steps are enough for Accept Every Edit.** Re-testing the step-6 skill of the 4B / Qwen3.8 Accept Every Edit run gave 38.3% (224/585), against 36.1% (211/585) for its step-12 Last skill (p = 0.35).
- **Executor thinking helps; optimizer thinking does not.**
  - Turning on only the optimizer's thinking changed the score by +1.0 point (p = 0.57).
  - With thinking on for both roles, the skill reaches 92.3%: +14.9 points over No skill with the same executor (105 won / 18 lost, p < 1e-15) and +4.8 over the 12-step Accept Every Edit with thinking off (42 / 14, p = 2e-4).
- **Simplified needs a capable optimizer.** With the 4B optimizer the run ended at 9.2%, far below No skill.
  - The optimizer added a rule to answer action tasks with a confirmation text (for example "Successfully deleted X item(s)"), while AppWorld expects no answer for them, and never removed it.
  - Without a gate nothing stopped it: val at step 3 was already below the initial skill (12/57 vs 14/57).
  - The Qwen3.8 optimizer wrote a similar rule in steps 1 to 3 of its run (val 0.44 at step 3) but removed it at step 4.
  - With a small optimizer, keep a gate.
- **Per-step gating with the soft metric does not help on the saturated Qwen3.8 val set.** `qwen38_nothink_softgate.yaml` (no slow update or meta skill, every step gated on the soft score) accepted only the step-3 candidate. On the first 285 test tasks it scored 74.0% (211/285), against 89.1% (254/285) for Simplified on the same tasks; the run was stopped there. It froze early, like the slow-update-turned-off column of the first table.
- **Evaluate small differences on the full test set.** On the 195-task one-per-scenario subset, Simplified (Qwen3.8 / Qwen3.8) looked better than Accept Every Edit: 88.2% (172/195) vs 85.6% (167/195). On the other 390 tasks Accept Every Edit won 345 vs 328 (p = 0.016), and the full 585 shows −2.0.

`qwen38_nothink_smokegate.yaml` adds a per-step smoke gate (`evaluation.smoke_gate_size`, `evaluation.smoke_gate_max_drop`): each candidate first runs on a fixed, seeded subset of the val set and is rejected if that subset's score drops by more than the allowed amount. Its run was stopped after two steps, so there is no result for it.

**Known limitation.** With `selection_epoch_end_only`, if the last step of an epoch produces no edits (`skip_no_patches`), that epoch's val does not run. This happened at step 6 of the 4B / 4B run.

## Re-test with the current code

The No-skill baseline and the best skill of each 4B table were tested again with the current code on all 585 test tasks. The question was whether the four changes listed at the top move the scores. These are the skills trained with the earlier revision; nothing was retrained. Executor settings match the original tests: Qwen3.5-4B, thinking on, temperature 0.7, 16,384 tokens per model call.

| Skill | Earlier revision | Current code | Tasks won / lost (current vs earlier) |
|---|---|---|---|
| No skill | 24.1% (141/585) | 25.0% (146/585) | 58 / 53 |
| 4B / 4B, Accept Every Edit, Last skill | 35.0% (205/585) | 35.2% (206/585) | 80 / 79 |
| 4B / Qwen3.8, slow update turned off, Best skill | 39.8% (233/585) | 37.9% (222/585) | 67 / 78 |

- **Scores are unchanged within noise.** No score moved by more than 2 points. Two-sided sign tests on the per-task wins and losses give p ≥ 0.41, against the ±2-point re-test noise noted in Findings.
- **Both skills still beat No skill with the current code**, by 10.2 and 12.9 points:
  - 4B / 4B: 118 tasks won, 58 lost.
  - 4B / Qwen3.8: 121 tasks won, 45 lost.
  - Sign test p < 1e-5 in both cases.
- **The executor now rarely looks up the app list itself.** With the list in the prompt, `show_app_descriptions` was called in 44% of No-skill episodes (94% before) and in 9–12% of skill episodes (76–79% before).
- **No infrastructure failures** occurred in these runs.

## Run notes

- **Optimizer code versions.** Some runs predate two optimizer fixes: [#408](https://github.com/microsoft/SkillOpt/pull/408) (an `insert_after` edit whose target ends in a newline is inserted right after it) and [#422](https://github.com/microsoft/SkillOpt/pull/422) (a force-written slow-update skill is re-measured).
  - Before both: the Gated and turned-off runs of the two 4B tables.
  - Mixed: the Qwen3.8 Gated, turned-off and Accept Every Edit runs switched to the fixed code from step 5.
  - After both: the Force-accept and Accept Every Edit runs of the 4B tables and the Qwen3.8 Force-accept run.
- **Shared "No skill" row.** Each table's No-skill score is one test run with an empty skill. It involves no optimizer code, so the same run serves as the baseline for all four columns. The two 4B tables share their executor and therefore their No-skill run.
- **4B Gated test.** The two 4B Gated runs were tested on a 195-task subset (one task per scenario) during training, and on the remaining 390 tasks afterwards. Their 585-task scores combine the two, with the same skill.
- **Split test runs.** Some 585-task scores combine two test runs of the same skill (the remaining tasks were moved to a second server): Simplified Qwen3.8 off / off (195 + 390), Simplified Qwen3.8 off / on (163 + 422) and No skill with Qwen3.8 thinking on (195 + 390).
- **Qwen3.8 No skill, thinking off.** The Simplified table reuses the earlier-revision No-skill run (68.0%). An unfinished current-code re-test matched it on the 426 tasks it covered (65.7% vs 64.6%).
