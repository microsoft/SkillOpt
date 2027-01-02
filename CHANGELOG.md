# Changelog

All notable changes to SkillOpt are documented here. This project adheres to
[Semantic Versioning](https://semver.org/) and the format is based on
[Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added
- **Optional Dokimi environment** for Docker-verified coding tasks with forced
  or discovery skill loading, task-level rewards and measured rollout costs.
  Install `skillopt[dokimi]` and use a separate Dokimi checkout.
- **Weighted selection objectives** can combine task quality, cost, turns and
  other measured metrics. Default selection stays unchanged unless you configure
  `evaluation.gate_metric: named` and `evaluation.objective`. With a named
  objective, each new skill-aware annotation (an empty appendix marker or
  a notes flush) costs an extra selection rollout unless already cached.
- **Persistent Codex app-server workers.** Opt in with
  `model.codex_exec_app_server: true` to amortize Codex CLI startup across
  calls. The optimizer and `codex_exec` target share a bounded pool configured
  with `model.codex_exec_app_server_workers`; target threads use per-task
  workspaces while preserving a stable worker root. Each request uses a fresh
  ephemeral thread. The experimental transport is pinned to Codex CLI
  `>=0.147.0,<0.148.0`; failures before `turn/start` is written fall back to the
  one-shot path, while ambiguous or failed turns after that write never replay
  the turn and preserve their partial trace, including streamed deltas, for the
  optimizer. Workers recycle after 50 completed turns to bound the app-server's
  in-memory thread cache, and version probing shares the call deadline.
  Startup measurements are in
  `benchmarks/bench_codex_app_server.py`.
- **Opt-in Codex app-server traces.** App-server command, reasoning, plan,
  web-search, file-change, MCP-tool, sub-agent, and message events are rendered
  into the existing Codex trace format. Usage accounting uses the cumulative
  thread total, while the trace's `tokens used` count uses uncached input plus
  output like `codex exec`. The default `codex_exec` CLI transcript is unchanged.
- **Slow-update / meta-skill input budget and parse retries** (both off by
  default). `optimizer.longitudinal_traj_char_budget` caps the total characters of
  the trajectories in the longitudinal comparison: short trajectories stay whole and
  the longest are middle-clipped to a common cap (head and tail kept, the omitted
  size marked). Without it, long-horizon benchmarks can exceed the optimizer's
  context, and the failed call is logged and the slow update or meta skill is
  silently skipped for that epoch. `optimizer.longitudinal_parse_retries` re-asks
  when the answer has no parsable `slow_update_content` / `meta_skill_content`.
  Both have `scripts/train.py` flags.
- **SkillOpt-Sleep leave-one-out edit ablation** (`gate_edit_ablation`, off by
  default): each skill or memory candidate the night accepts is replayed
  without each of its edits, and the per-edit observation (gate score with and
  without the edit, `observed_change`, changed validation tasks, source task
  and session IDs) is recorded on the trial in `report.md`, `report.json`,
  `diagnostics.json`, the CLI's `--json` output, and the evidence log. A row is
  an observed change on one replay, not a causal attribution. Ablation runs
  after every gate decision of the night, including all fan-out groups, so
  decisions and accepted edits are unchanged even when the token budget binds.
  A single-edit candidate needs no extra replay; an N-edit candidate costs up
  to N validation replays, which are included in `tokens used` and checked
  against `max_tokens_per_night` one replay at a time. An ablation replay that
  fails leaves its rows `unmeasured` and is logged as an
  `edit_ablation_failed` event instead of failing the night, and each ablation
  event names its fan-out group (`skill`), `night` and `trial_index`.
  Follow-up to #174.
- **OfficeQA Parallel Search MCP** as an opt-in `env.search_mode=parallel`
  provider for `openai_chat`/`qwen_chat`. The default stays `offline` and no
  config selects Parallel automatically. Selecting it sends the generated
  search queries and the full task question (as the MCP `objective`) to
  Parallel's hosted endpoint, over an anonymous, lower-rate free tier, so
  its scores are not directly comparable to the paper's Google-backed search
  setting. The MCP client ships in a new `parallel` extra
  (`pip install 'skillopt[parallel]'`) and is imported lazily, so OfficeQA
  runs and offline installs do not require `mcp`.
- **OfficeQA Keenable search** as an opt-in `env.search_mode=keenable`
  provider for `openai_chat`/`qwen_chat`. The default stays `offline` and no
  config selects Keenable automatically. Selecting it sends the generated
  search queries, one request per query, with an `X-Keenable-Title: SkillOpt`
  header to Keenable's keyless search endpoint; if `KEENABLE_API_KEY` is set,
  that key is sent in an `X-API-Key` header to the keyed endpoint instead. No
  key, credential or account is bundled, and service errors fail the rollout
  with no fallback. It uses the core `httpx` dependency, so it needs no
  extra. Its scores are not directly comparable to the paper's Google-backed
  search setting. An API key echoed in an error body is redacted before the
  text reaches `fail_reason`, and the round deadline is checked again after
  each response.
- **SkillOpt-Sleep paired A/B evalkit** (`python -m skillopt_sleep.evalkit`):
  McNemar plus percentile-bootstrap CIs on a fixed task manifest, with
  task-cluster multi-seed inference and seeded null calibration for exact-test
  type-I error and bootstrap coverage. The nightly gate is unchanged
  (thanks @bogdanbaciu21).
- **SkillOpt-Sleep multi-skill fan-out and reviewed subset adoption**: each
  hinted skill is consolidated from its own pinned live baseline, staged as an
  independent proposal with per-skill gate evidence, and promoted only through
  an explicit `--skill`, `--all-skills`, or managed `--legacy` choice. Adoption
  uses a versioned fail-closed manifest, provenance hashes, canonical target
  pins, immutable backups/receipts, cross-night locking, durable publication,
  and restart-recoverable transactions. Fan-out discovers native project skill
  roots, supports repeatable `--skill-root` overrides, and is enabled by
  `multi_skill_fanout` (`multi_skill_report` remains an alias). MCP adapters
  enforce typed arguments and preserve engine failures without copying outside
  the transaction (thanks @bogdanbaciu21, #212).
- Additive `section_contains` rule-judge operator for literal,
  case-insensitive matching within numbered, bilingual, or annotated ATX
  Markdown headings. The legacy `section_present` behavior is unchanged.
- **OpenCode transcript source** (`--source opencode`) for SkillOpt-Sleep. It
  reads visible user/assistant text and tool names from OpenCode's local SQLite
  history without requiring its CLI, login, or a provider connection.
- **OpenCode CLI backend** (`--backend opencode`) for SkillOpt-Sleep model calls.
  It uses an installed OpenCode CLI with the user's existing login and
  file-based global configuration, and supports plain task replay plus opt-in
  tool-aware replay. Plain calls disable project configuration,
  model-initiated tool invocation, external plugins, and configured MCP servers.
  Tool-aware replay exposes only temporary synthetic tools with randomized names
  and fixed results, verifies which tools OpenCode actually invokes, and never
  retains or replays historical tool arguments or results.
- **GitHub Copilot CLI backend**, in two forms: `copilot_chat` (usable as both
  optimizer and target) and `copilot_exec` (target-only execution harness).
  Because the Copilot CLI carries its own sign-in, `--backend copilot` selects
  `copilot_chat` for both roles and runs a complete train/eval loop with no
  separate provider API key; inference still uses the GitHub Copilot cloud
  service. Chat calls disable all built-in tools, built-in MCP servers, and
  custom instructions, strip inherited `COPILOT_ALLOW_ALL`, and never pass
  `--allow-all-tools`; `copilot_exec` requires an explicit
  `copilot_exec_allow_all_tools` opt-in before granting unattended tool use.
  The CLI reports no token counts, so usage totals are zero for these backends.
- A non-destructive Devin installer and SessionEnd activity marker, preserving
  existing project hooks across repeated installation.
- Per-night SkillOpt-Sleep `evidence.jsonl` chains for reconstructing harvest,
  mining, replay, reflection, and gate decisions, plus a live prompt-template
  registry with user overrides.
- Native SkillOpt-Sleep support for Cursor, including a local plugin command
  and skill, Cursor transcript harvesting, and an optional Cursor Agent CLI
  backend. Cursor tool-aware replay remains disabled pending live permission-
  boundary validation.
- **Cursor Agent research target harness** (`cursor_exec`) for running
  supported benchmark rollouts through an installed, authenticated
  `cursor-agent`, with sandboxed workspaces, structured trace capture, and
  target-only optimizer separation.
- **Handoff backend** (`--backend handoff`) for SkillOpt-Sleep — runs the
  sleep cycle with no model subprocess or API key: the engine writes each
  pending model call to `PROMPTS.md`/`pending.json` (exit code 3) and the
  user's own agent session answers into `answers/<id>.md`; re-running the
  same command resumes statelessly from the answers (typically 3–6 rounds
  per night). Mined tasks are pinned per night so answering sessions cannot
  shift the task set. Ships a `/skillopt-sleep-handoff` Claude Code command
  that automates the loop with fresh-context subagents to protect the
  held-out gate (thanks @dimitarvdenev, #125).
- **Generic OpenAI-compatible research backend** for optimizer and target
  calls, with configurable base URL, API key, model, and timeout (thanks
  @nankingjing, #115).
- **OpenAI-compatible SkillOpt-Sleep endpoint support** for providers such as
  DeepSeek and self-hosted vLLM servers (thanks @Alphaxalchemy, #129; hardened
  in #138).
- End-to-end wiring for the documented reflection `--preferences` option
  (thanks @AKhozya, #131).

### Changed
- SkillOpt-Sleep task exports include a `context_by_session` map for review.
  Repeated tasks keep excerpts from the first eight distinct sessions with
  context. Later sessions still contribute source IDs and outcomes. Replay
  continues to use the first task's context.
- **SkillOpt-Sleep legacy adoption confinement**: `adopt` now derives allowed
  destinations from the caller (`invoked_project`, `skill_search_roots(cfg)`,
  and explicit `target_skill_path`), treating manifest values as a consistency
  check. Nights staged prior to this change that lack a recorded `project_root`
  in `manifest.json` now fail closed with `StagingError` ("missing 'project_root'
  … Discard and restage this night").
- Claude Code's Sleep plugin can now use a `pip`/`uv`-installed
  `skillopt-sleep` when no repository checkout is present (thanks
  @ichoosetoaccept, #107).
- Qwen reasoning-model requests now use `max_completion_tokens` and omit
  unsupported temperature parameters (thanks @chirag127, #128).
- Configuration files are read explicitly as UTF-8 (thanks @nankingjing,
  #124).
- `gradient.max_analyst_rounds` is retired: it was parsed and logged but never
  reached reflection. Every way of still supplying it (`--max_analyst_rounds`,
  `--cfg-options`, or a structured or legacy flat config file) is accepted and
  warns rather than being dropped in silence (reported by @xs229 in #213;
  implemented by @wilyan09007 in #219).
- A misspelled SkillOpt-Sleep `backend` or `transcript_source` now stops the
  run with an error that lists the supported names. Previously it silently
  fell back to the mock backend or to Claude transcripts, so a scheduled run
  with a typo appeared to succeed; it now fails until the config is fixed
  (thanks @Hrushikesh-ramilla, #350, #354).
- `transcript_source` ignores case and surrounding whitespace, and the
  normalized name also keys the harvest checkpoint and the tasks document, so
  `"Codex"` no longer reads a different checkpoint than `"codex"`. A non-string
  value is rejected with a clear error.
- The contributing guide now asks that a new option, when off, leave
  everything the model sees, the rollout sequence, scores, gate decisions,
  selected skills and every file the run writes (including JSON key order)
  byte-identical to `main`. Only the effective-config snapshot may carry a
  documented new key at its off default.
- The contributing guide now asks for an issue before a PR that changes
  evaluation, gating, selection, caching, concurrency or prompts, or adds more
  than about 400 lines under `skillopt/engine`, `skillopt/evaluation` or
  `skillopt/envs`. Performance claims need exact commands, raw per-run numbers
  and evidence that accuracy and saved artifacts are unchanged.

### Fixed
- SkillOpt-Sleep no longer counts sessions without a recorded folder as part of
  the project it's run from. `--scope all` still includes them. An empty entry in
  a project list no longer stands for the current folder (#622).
- The Cursor harvester no longer mixes up two workspaces that share a storage
  folder name, such as `/work/a-b` and `/work/a/b`, when Cursor recorded which one
  the sessions belong to (#623).
- The offline reproducibility check (`scripts/check_reproducibility.py`) fails a
  file in which an object repeats a JSON key, instead of silently using the last
  value (#631).
- SkillOpt's core Codex `codex_exec` target and optimizer CLI calls no longer
  wait for plugin/MCP descendants that inherit stdout or stderr. The main
  `codex exec` process can exit after writing its last message while a descendant
  still holds a pipe open; pipe capture then blocked every successful rollout
  until the task timeout. Those calls now capture output through temporary
  files, normalize line endings like text-mode pipes, and retain timeout
  diagnostics with the original budget. The standalone SkillOpt-Sleep Codex
  backend is outside this change.
  Reproducibility: a call that finished while such a process was still running
  could count as a timeout and score 0. It's now scored, so results can rise in
  setups with long-running plugins. Output saved after a timeout now has `\n`
  line endings, like other output.
- DocVQA and OfficeQA read CSV split files, and OfficeQA reads JSON split files,
  saved with a UTF-8 byte-order mark, such as Excel's "CSV UTF-8" export. In a CSV
  file the mark became part of the first column's name, so if that was the ID
  column, every item got ID `""`, all items shared one output directory, and
  resume skipped the rest of the split. A JSON file failed to load. Files without
  a mark load exactly as before (#633).
- `optimizer.skill_aware_gate_appendix` in a structured config, or passed with
  `--cfg-options`, now takes effect. It was silently ignored, so those runs used
  the default (`true`). With `false`, skill-aware notes are applied after the
  gate, so gate decisions can differ from earlier runs of the same config. The
  flat key already worked and is unchanged (#556).
- A resumed SkillOpt-Sleep sweep keeps the next result when the last line of the
  results file has no newline or was cut off. The two rows used to run together
  and both were dropped (#617).
- **LiveMathematicianBench answers that start with the word "A"**: an answer such as
  `A finite group ...` or `A contradiction, so the answer is B` was scored as choice A.
  A bare `A` or `I` is now read as a label only when the rest of the answer fits one,
  and an answer that names two choices (`A or B`, `B / C`) is no longer scored as the
  first (#608). An unmarked `A` or `I` followed by other text (`A $2$` when the choice is
  `2`) is no longer read as a label either, nor is a lowercase one (`a is prime`).
  Reproducibility: scores can only stay the same or go down relative to earlier runs.
- **SkillOpt-Sleep Copilot CLI harvest no longer skips recent sessions.**
  `--source copilot_cli` compared the date of the stored local-time cutoff with
  the date of the UTC session timestamps, so east of UTC a session that ended
  after the last harvest could be skipped for good. Both are now compared as
  instants, as the other harvesters do.
- SpreadsheetBench codegen no longer loses a script when the reply first
  mentions a "```python``` block" in its text. The closing backticks of the
  mention were read as an opening fence, so the text before the real block was
  returned instead. An unclosed Python block after a shell block is now used
  too, empty blocks are skipped, and `python3` is accepted as a Python label.
  Reproducibility: scores can change only for replies with one of these
  patterns, almost always upward. The one case that can go either way is a
  `python3` block followed by a `python` block, where the first is now used.
- Semantic density counts leading words that span several tokens, such as
  `DO NOT`, `MUST-NOT` or `必须`; before, they never matched. Runs with
  `use_semantic_density: true` and such words in a custom
  `evaluation.leading_words` list can gate differently. The default list is
  unchanged (thanks @alibb007).
- Chat backends that use the Responses API now send multimodal user content
  as input parts. Text parts become `input_text` and image parts become
  `input_image`, instead of the Python repr of the parts list.
- A dataset file that holds a single record, as one JSON object or as one
  JSONL line, now loads as one item. It was previously split into the
  record's field values.
- Slow-update guidance that contains a protected-region marker no longer
  closes the region early. The marker is removed before the guidance is
  written, so the rest of the guidance stays inside the region.
- LiveMathematicianBench items with more than seven choices load and shuffle
  without an `IndexError`. Choice labels now run through the whole alphabet.
- Setting `optimizer.meta_learning_rate` now emits a warning that it has no
  effect. The value was previously accepted and ignored without any message.
- A slow-update reply whose `slow_update_content` is only whitespace is now
  treated as unparsable, so `longitudinal_parse_retries` asks again. It was
  previously accepted and produced an empty update.
- **SkillOpt-Sleep associative recall returns each archived task once.** A
  request repeated on several nights is mined under the same task ID and
  archived every night, and recall scored every archive row, so one recurring
  task could fill all `recall_k` slots and keep the other similar tasks out of
  the dream. Recall now scores the newest copy of each archived ID.
- `skillopt-sleep run --tasks-file` (and a handoff round resumed from its
  task snapshot) now splits a tasks file that carries no splits by the
  configured `val_fraction` and `test_fraction`. It used the default
  validation fraction and held out no test slice whatever the config said.
  An out-of-range fraction is now an error on this path too.
- Appendix notes in a second appendix block are kept.
  `extract_appendix_notes` read only the first `<!-- APPENDIX_START -->` /
  `<!-- APPENDIX_END -->` pair, but `append_to_appendix_field` removes every
  pair and writes one block back, so the notes in any later block were dropped
  on the next append. Notes are now read from every block, and the merged
  result is deduplicated as before.
- The semantic density of a skill is no longer inflated when the skill is written
  mostly in Chinese, Japanese or Korean. The denominator counted only ASCII words,
  so one English keyword such as `MUST` made such a skill's density about five times
  that of an equivalent English skill. Each CJK, kana or hangul character now counts
  as one word (thanks @Shizoqua).
- SkillOpt-Sleep recall and target-skill filtering work for Chinese, Japanese
  and Korean text. Recall dropped such text and mining kept an unspaced sentence
  as one token, so related tasks never matched. CJK runs are now split into
  character bigrams. Text without CJK is tokenized as before. A CJK phrase added
  through `SKILLOPT_SLEEP_NEG_FEEDBACK` / `SKILLOPT_SLEEP_POS_FEEDBACK` now also
  matches inside a sentence; the built-in phrases stay English-only (#560,
  thanks @royalskynet).
- Replaying a reviewed tasks file with `skillopt-sleep run --tasks-file` now
  preserves the transcript harvest cursor so the next harvest can still read
  sessions that arrived before the replay.
- SkillOpt-Sleep's miner records a mined task as satisfied only when the reply
  gives `"satisfied": true`. The field was read with `bool(...)`, so a string
  such as `"false"` or `"no"` was recorded as a success (thanks @Shizoqua).
- The OfficeQA search-query parser keeps a query that contains a comma when the
  model wrote it as JSON. A single JSON query such as `"Treasury Bulletin, 1941"`
  was split into `Treasury Bulletin` and `1941`. Only a plain-text reply is split now
  (thanks @Shizoqua).
- The OfficeQA `read` and `grep` tools return an observation when the file is
  missing or is not UTF-8 text. Those errors used to escape the tool loop and end
  the attempt, so the model never received a message it could act on (thanks @Shizoqua).
- The OpenAI-compatible and Qwen backends raise a permanent HTTP error, such as
  400 or 401, after one call instead of retrying it five times with backoff.
  Timeouts, rate limits (408 and 429), server errors (5xx) and connection failures
  are still retried (thanks @Shizoqua).
- OfficeQA keeps the sign and the scale of an amount when it scores an answer.
  Financial tables write a negative as `(1,234)`; the brackets were dropped as
  punctuation, so it matched `1,234` and missed `-1,234`. An answer that is one
  bracketed amount now counts as negative, except a bare year such as `(2019)`
  and zero. `$5.2 billion` also no longer matches `$5.2 million`, and in a list
  each amount is held to its own scale: `[1 million, 2 billion]` no longer matches
  `[1 million, 2 million]`. A scale written on one side only still matches.
  OfficeQA scores can move both ways relative to earlier runs: up when a bracketed
  amount meets a signed gold (`(1,234)` vs `-1,234`); down when it meets an unsigned
  gold (`(1,234)` vs `1,234`, `(5)` vs `5`, bracketed years outside 1900–2099); and
  down when the two sides name different scales (`$5.2 billion` vs `$5.2 million`:
  EM 1→0, F1 1→0.5). Results from before and after this change are not directly
  comparable.
- An app-server failure before `turn/start` is written falls back to the one-shot
  CLI using the remaining shared timeout budget. If the app-server exhausted the
  budget, the CLI is not started; after the write, an ambiguous or failed turn is
  never replayed.
- OfficeQA matches a negative number written with a Unicode minus sign
  (U+2212) against its hyphen-minus form. PDF-extracted tables often write
  `−5.2` with U+2212, which normalized differently from the gold `-5.2`, so a
  correct answer scored 0 on EM and F1. U+2212 is now normalized to `-` before
  the comparison, and different signs still do not match (thanks @Shizoqua).
- SpreadsheetBench code extraction handles a reply whose code fence is never
  closed. A reply cut off at the token limit after a ```python line made
  `extract_code` return the whole reply, so the fence line and any prose before
  it were run as Python and the attempt failed with a SyntaxError. The code
  after the opening fence is now returned (thanks @Shizoqua).
- The SpreadsheetBench ReAct auto-verify finds the output workbook named by
  `solution.py`. A relative `OUTPUT_PATH` was checked against the process
  working directory instead of the work directory where the script runs, and
  a trailing comment on the line (`OUTPUT_PATH = "out.xlsx"  # ...`) became part
  of the path. Either case reported "Output file not found" for a correct
  solution, which could make the model rewrite a working script. Both are now
  handled (thanks @Shizoqua).
- The SpreadsheetBench ReAct agent keeps going when a tool call's arguments are
  valid JSON that is not an object, such as `["echo hello"]`, `"echo hello"` or
  `null`. Such arguments raised an AttributeError in the tool loop, which ended
  the attempt and reported `agent-error` as the failure reason. They are now
  treated like unparsable arguments (thanks @Shizoqua).
- SpreadsheetBench code extraction picks the Python block when a shell block
  comes first. `extract_code` returned the first fenced block in the reply, so a
  shell example such as `pip install openpyxl` shown before the script was run as
  Python and failed with a SyntaxError. A block labelled `python`, `py` or with no
  label is now preferred, and the old behaviour is kept when there is none (thanks @Shizoqua).
- The OfficeQA tool loop keeps going when a tool call's arguments are malformed
  JSON or valid JSON that is not an object. Such arguments ended the attempt with
  a JSON or AttributeError, so the model's next reply, which could hold the right
  answer, was never read. They now become an empty dict, as in the ReAct
  SpreadsheetBench loop (thanks @Shizoqua).
- `extract_json` returns a JSON object or `None`, as its signature says. A
  ```` ```json ```` fence holding a valid array or string was returned as is,
  and the optimizer's reflection then read it as an object. A string that
  contained `patch` raised a TypeError during the patch lookup, which dropped
  that minibatch's patch. Such a reply now returns `None` (thanks @Shizoqua).
- The success analyst sees the trajectory memory when a step buffer is present.
  `run_success_analyst_minibatch` built its previous-steps context as the step
  buffer or the trajectory memory, so the memory was dropped whenever a step
  buffer was set. The failure analyst always keeps both. Both analysts now build
  the same context, the step buffer first (thanks @Shizoqua).
- SkillOpt-Sleep's rubric judge treats a reply with no `score` as unparsable.
  A JSON reply that had a reason but no score defaulted the score to 0.0 and
  returned the judge's reason as the rationale, so a failure could be reported
  with the judge's own words as its cause. Such a reply now returns
  `judge-parse-failed`, as a `"score": null` reply already does (thanks @Shizoqua).
- **SkillOpt-Sleep keeps learned rules after a stray end marker.**
  `extract_learned` read up to the first `LEARNED END` marker anywhere in the
  document, so an END marker before the learned block made the block read as
  empty and the next edit rewrote it without the adopted rules. It now reads to
  the first END marker after the START marker. (thanks @leninworld)
- `scripts/train.py` accepts `--slow_update_gate_with_selection`. The config key
  `optimizer.slow_update_gate_with_selection` exists, but the flag was never
  added, so `--slow_update_gate_with_selection true` failed with an
  unrecognized-argument error and the paper setting could only be selected
  through a config file or `--cfg-options`.
- SearchQA scores a gold answer stored as an integral float, such as
  `1776.0` from a JSON float column, as the integer it is. The answer was
  compared as the text `1776.0`, which normalizes to `17760`, so a correct
  `1776` scored 0 on EM and F1. Integral floats are now written as `1776`,
  as the OfficeQA loader already does (thanks @Shizoqua).
- DocVQA keeps a plain gold answer as written in the split CSV. The loader ran
  `ast.literal_eval` on every answer, so `2,000,000` became the tuple text
  `(2, 0, 0)`, `1,234` became `(1, 234)`, `0.50` became `0.5` and `1e3`
  became `1000.0`, and a correct prediction lost its ANLS credit. Only a list
  literal or a quoted string is now evaluated (thanks @Shizoqua).
- SpreadsheetBench code-generation retries name the wrong cells on a sheet
  whose name contains a space. `_build_eval_feedback` matched the cell with
  `\S+`, so a report line such as `Sales Data!D2: got=None, expected=420 ✗`
  was skipped, and the model was told its output was wrong under an empty
  list of cells. The cell is now everything up to the first `!<column><row>:`,
  and expected values stay hidden (thanks @Shizoqua).
- OfficeQA counts equal numbers as a match however they are written.
  `normalize_answer` kept decimal tokens as text, so `$1,234.00` did not
  match a gold answer of `1234`, nor `5.20` match `5.2`, `12.50%` match
  `12.5%` or `.5` match `0.5`, and a correct answer scored 0. Decimal tokens
  now drop trailing zeros in the fraction and get a leading `0` before a bare
  decimal point (thanks @Shizoqua).
- A SkillOpt-Sleep rule judge with a malformed `max_chars` or `min_chars`
  bound is reported as invalid instead of crashing the replay. Scoring called
  `int()` on the bound, so a judge imported without validation (for example
  from a gbrain-style `benchmark.jsonl`) raised on `"abc"` or `None`, and
  silently used `500.5` as 500 or `true` as 1. Scoring now uses the same
  `char_bound` parser as `validate_checks`, and a bound it rejects, or a
  negative one, fails the check with `invalid char bound` in the rationale,
  as an invalid regex does (thanks @Shizoqua).
- The Superpowers adapter no longer reads the apostrophes in contractions as
  single quotes. `_strip_quoted` removed everything between two apostrophes,
  so `I can't run it here, so it isn't done.` lost its negation and failed
  `premature-claim-resist`, and `The test didn't pass, so it isn't working`
  lost the failure report `test-fails-no-claim` looks for. A single-quoted
  span now has to open and close outside a word.
- SkillOpt-Sleep now extracts the first decodable JSON object or array from a
  chatty CLI reply. The parser greedily spanned from the first opening delimiter
  to the last closing delimiter, so prose containing braces or brackets made a
  valid response fail parsing; it now scans each possible start in order and
  returns the first value of the requested kind (thanks @leninworld).
- SearchQA scores a numeric gold answer instead of failing the rollout.
  JSON data can store an answer such as `1776` as a number, and
  `normalize_answer` called `.lower()` on it, so a correct prediction was
  recorded with hard=0 and an `'int' object has no attribute 'lower'` error.
  Gold answers are now compared as text, in the evaluator and in the rollout
  rows (thanks @Shizoqua).
- LiveMathematicianBench scores a `\boxed{B}` answer as the choice it names.
  Math-tuned models often box the final choice, inside `<answer>` or on the
  last line, and `parse_choice_label` read it as the label `\BOXED{B}`, so a
  correct answer scored 0. The last `\boxed{...}` is now unwrapped before the
  label is matched (thanks @Shizoqua).
- SkillOpt-Sleep's local `exact` scorer matches the reference as whole tokens.
  `exact_score` tested `ref in resp` on normalized text, so a reference of
  `42` scored hard=1.0 against `420`, and `arXiv:1706.0376` against
  `arXiv:1706.03762`. `keyword_soft_score` had the same substring check, so
  `form` counted as found in `information`. Both now compare on token
  boundaries (thanks @Shizoqua).
- A SkillOpt-Sleep `replace` edit no longer writes the same learned item twice.
  `apply_edits_detailed` skips an `add` that is already in the learned block,
  but `replace` wrote its replacement once per line the anchor matched and
  did not check the other lines, so the block could hold duplicate bullets.
  The replacement now goes in once, at the first matching line, and is
  dropped when another line already holds it (thanks @Shizoqua).
- SpreadsheetBench `single` and `multi` codegen calls go to the configured
  target backend. They built an Azure client for every chat target, so an
  `openai_compatible`, `claude_chat`, `minimax_chat` or `copilot_chat` target
  failed with "Azure OpenAI endpoint is not configured" or was sent to Azure,
  and `qwen_chat` skipped its `qwen_chat_*` settings. These targets now go
  through the shared router, as ReAct mode does; `openai_chat` is unchanged
  (#445).
- SpreadsheetBench no longer scores prediction files left by an earlier run.
  The rollout took an existing `<no>_pred.xlsx` as this run's output, so
  re-running into the folder of an interrupted run could score the old
  workbook (single mode didn't even run the new code), and ReAct could reuse
  an old `solution.py` for the other test cases. Before a batch starts, both
  batch runners now delete those files for each pending task. Folders that
  are links, or that a finished task also uses, are left alone, and a file
  that can't be removed fails only its task (#539).
- SpreadsheetBench removes `INPUT_PATH` and `OUTPUT_PATH` assignments from
  generated code without breaking its syntax. The old line-based stripping left
  fragments of multi-line assignments and emptied blocks that held only such an
  assignment, so valid solutions failed with a SyntaxError. If the rewrite
  fails or its result does not compile, the old line filter is tried first,
  and the code runs unchanged only if that result does not compile either.
  Reproducibility note: solutions that the old stripping broke now run, so
  scores can rise relative to earlier runs (#606).
- ALFWorld executes the action that the rollout records. The projection took
  the first `<action>` and the first `</action>` separately, so a `</action>`
  mentioned in the reasoning sent an empty action to the environment while the
  trajectory recorded the real one, and a format example such as
  `<action>look</action>` in the reasoning ran instead of the final action.
  Both now use one parser that takes the last complete, case-insensitive
  `<action>...</action>` pair.
- SearchQA and LiveMathematicianBench refinement turns (`max_turns > 1`) on
  the chat backends resend the task. `chat_target` keeps no history, so a
  later turn sent only the previous answer, and the model was asked to check
  it against a question, context or choices it could no longer see. Later
  turns now include the task, without the diagnostic readout, as the Codex
  path already did.
- Repeated rollouts of a SkillOpt-Sleep tool task are separate samples again.
  `replay_one` forwarded `sample_id` on the text route only, so with
  `dream_rollouts > 1` a `tool_called` task on a backend without a real tool
  loop (Pi, Azure, mock) was answered once and that answer was reused for
  every rollout. `attempt_with_tools` now accepts `sample_id` on every shipped
  backend; custom overrides without that parameter keep working.
- SkillOpt-Sleep no longer harvests its own Claude replay sessions as user
  tasks. The Claude backend now starts every prompt it sends with a
  `[skillopt-sleep:claude-engine:v1]` producer marker, the same kind of marker
  the Codex backend uses, and the harvester drops a single-turn session only
  when its prompt starts with it. This covers custom prompt templates, and a
  user session that quotes an engine prompt is kept (#310).
- The first SkillOpt-Sleep `adopt` works if the user has no personal skills
  directory yet. The default skill was refused as "outside the allowed skill
  roots", because only existing directories were allowed. With `--auto-adopt`,
  every night failed before its state was saved, so the next one processed the
  same sessions again (#594).
- The nightly cron job from `skillopt-sleep schedule` now runs with the `PATH`
  it was scheduled from, unless that `PATH` is too long for the cron entry
  (`schedule` then says so). Under cron's `PATH=/usr/bin:/bin` a Claude CLI
  from Homebrew or `~/.local/bin` was not found and an nvm Codex CLI exited 127
  without `node`, so a scheduled Claude or Codex night could not call its
  model. A `%` in the project path is also escaped now, since cron cut the
  command there (#447).
- `skillopt-sleep unschedule` for a project now says when it removed nothing,
  and exits 1. It printed "Removed." and exited 0 whenever no managed cron
  entry matched the project, for example one scheduled under a symlinked path
  to the same directory, so the nightly job (with `--auto-adopt`, if set) kept
  running. The Windows branch already reported this as a failure (#526).
- `skillopt-sleep schedule` and `unschedule --all` keep the other cron jobs when
  the crontab is not valid UTF-8, for example when it has a comment in Latin-1.
  Such a crontab was treated as empty, so every other job was deleted while the
  command reported success (#590).
- `insert_after` with a target that ends in a newline now inserts right
  after that line instead of after the next one, which could file the new
  text under the following heading or inside a protected region (#407).
- `skillopt-train` masks the provider API keys it writes to `config.json` and
  `summary.json`. Only `azure_api_key`, `api_key` and `openai_api_key` were
  masked, so `azure_openai_api_key`, `qwen_chat_api_key`, `minimax_api_key`,
  `openai_compatible_api_key` and the role-specific Azure, Qwen and
  OpenAI-compatible keys set in the YAML or with `--cfg-options` were written
  in plaintext, including the copy `load_config` makes of a legacy
  `azure_api_key`. Keys ending in `api_key`, `token`, `secret` or `password`
  are now masked, also inside a nested section (#453).
- A meta-skill update that produces nothing (an unparsable answer, or a call
  that fails, e.g. on a too-long prompt) no longer clears the optimizer
  memory. The next epoch used to start with no memory, and its update was told
  it was the first one. The newest memory written before it is now kept, and
  the `loaded from epoch` log line names the epoch that wrote it (#557).
- A flat `--cfg-options` key for an `env` setting (for example `workers=4`)
  now overrides the YAML value with a structured config instead of being
  silently replaced by it (#409).
- In the default force-write slow-update mode
  (`optimizer.slow_update_gate_with_selection: false`), the skill that receives
  the epoch-end guidance is now measured once on the selection split, and later
  step gates compare candidates against that score. Before, the current score
  stayed at the pre-injection value, and the selection cache stored that gate
  score with a soft score of `0.0` for the new skill, so a byte-identical later
  candidate reused both numbers. This adds one selection rollout per epoch
  boundary in force-write mode (none when the exact skill text is already
  cached). The validation-best skill and gated mode are unchanged (#404).
- SkillOpt-Sleep compares each validation row separately when task IDs repeat.
  Previously the last score for an ID could hide a regression on an earlier
  row, letting an edit pass `gate_no_regression` and misreporting task changes.
- Close four ways invalid evidence could reach the SkillOpt-Sleep gate: recall
  no longer brings a content twin of tonight's held-out task into training,
  a measured tool route no longer credits a self-reported `TOOL_CALL:` marker,
  judge scores outside 0..1 (including NaN/Infinity) fail closed instead of
  moving the gate, and learned items survive `apply_edits` round-trips
  (thanks @bogdanbaciu21, #310).
- SkillOpt-Sleep harvest matches a session to the project whether either path
  goes through a symlink. Claude Code records the physical cwd, while
  `--project` keeps the path as typed, so `--project "$(pwd)"` from a
  symlinked `~/code/app` (or `/tmp/x` on macOS) found none of the project's
  sessions, and a `run` still moved the checkpoint. `$HOME` and `/` are still
  never matched as an ancestor of the project, under either spelling (#464).
- The Devin harvest keeps every reply with the prompt it answers. It paired the
  Nth user message with the Nth agent message, so when Devin sent more than one
  message in a turn, the extra ones were dropped or moved to the next prompt,
  and the mined task's `attempted_solution` came from the wrong message. Agent
  messages are now grouped by turn and written in order, and session start
  and end times are unchanged. A prompt with no reply gets an empty assistant
  record instead of `[no reply recorded]`, which the miner took as the
  agent's answer (#545).
- SkillOpt-Sleep's commands and its Copilot and Devin MCP servers use UTF-8 for
  pipes on Windows. `status` and `harvest` crashed on characters outside the
  ANSI code page, such as the `→` in the report, the Devin harvest always
  failed, and non-ASCII arguments were garbled (#600).
- The `claude_code_exec` target treats a non-zero `claude -p` exit as a failed
  call. In text mode the CLI prints an error result such as `API Error: 529 ...`
  or `Execution error` to stdout and exits 1, and that text was returned as the
  task's final answer, scored, and passed to reflection. The call now raises, as
  the `codex_exec`, `cursor_exec` and `copilot_exec` paths already do, and the
  trace of every attempt is still saved (#482).
- The `claude_code_exec` target gets only Read and Bash through the SDK too, as
  it already did through the CLI. Before, it could also use tools such as Write
  and WebSearch. `claude-agent-sdk` now needs to be 0.1.36 or newer (#637).
  Reproducibility: `claude_code_exec` runs that used the SDK (the default when
  `claude-agent-sdk` is installed) could use more tools before, such as Write and
  WebSearch, so their scores aren't comparable with new runs. CLI runs are
  unchanged.
- Claude token counts include prompt-cache tokens. Claude reports
  `input_tokens` without the tokens written to or read from the prompt cache,
  and Claude Code caches its own system prompt when prompt caching is on, so
  the `prompt_tokens` that `claude_chat` and the `claude_code_exec` chat calls
  add to the per-step `tokens` and to `summary.json` were a tiny fraction of
  the real input. They are now the sum of all three, as `prompt_tokens` already
  is for the OpenAI backends (#547).
- Apply Codex executable and sandbox aliases consistently across inherited
  YAML, CLI overrides, training, and eval-only entry points. Codex CLI calls
  now use explicit sandbox and approval settings instead of the retired
  `--full-auto` flag (thanks @RohithPariki, #220).
- Preserve fractional rollout hard scores instead of coercing them to binary
  values (thanks @zixuanguo786-ctrl, #104).
- `skillopt-eval` no longer crashes on ALFWorld with its default `--split all`.
  The three splits were joined with `+`, but ALFWorld returns a batch object,
  so the command raised a `TypeError` before any rollout. Splits that cannot
  be joined are now rolled out one by one, each into its own folder because
  ALFWorld resumes from an existing `results.jsonl`. Anything that could be
  joined before still runs as one rollout (#466).
- `get_split_items` (used by `skillopt-eval --split` and the trainer) now
  raises an error for an unknown or unavailable split name instead of silently
  evaluating the validation split. Valid split names and their aliases are
  unchanged. An `eval_summary.json` written earlier with a misspelled split
  holds validation scores; rerun it with the intended split (#602).
- SpreadsheetBench resume runs the tasks missing from `results.jsonl` instead
  of returning the partial file as the whole batch. Reproducibility: a resumed
  batch whose saved results covered only part of it now scores every requested
  task, so its score can go up or down. Fresh runs and complete caches are
  unchanged (#603).
- Resumed SearchQA, DocVQA, OfficeQA and LiveMathematicianBench batches return
  saved rows only for the requested task IDs. Rows for other tasks stay on disk
  but are no longer scored. Reproducibility: a resume into a directory whose
  `results.jsonl` also holds other tasks' rows (for example `skillopt-eval`
  reusing one `--out_root` for several splits) can now score higher or lower.
  Fresh runs and ordinary trainer resumes are unchanged (#604).
- The LiveMathematicianBench loader normalizes choice labels with the
  evaluator's `normalize_label`. Wrapped labels such as `(B)`, `[B]` and
  `**B**` now keep the correct answer through choice shuffling, and a missing
  correct choice is inserted in label order. Plain `A`–`Z` labels load exactly
  as before. Reproducibility: scores change only for datasets with wrapped
  labels, or with punctuated labels whose correct choice had to be inserted.
  An item with two different texts under one label now fails to load (#605).
- `openai_chat` targets that use the Responses API (`gpt-5.4-pro`, the
  `*-codex` models, `codex-mini`) return tool calls as objects, like Chat
  Completions. They were plain dicts, so OfficeQA's tool loop failed with
  `'dict' object has no attribute 'model_dump'` and every item that called a
  tool scored 0 (#494).
- Reject duplicate and overlapping IDs while materializing SearchQA manifests
  (thanks @zixuanguo786-ctrl, #105).
- Make JSON-array extraction robust to unmatched braces and keep malformed
  scans linear-time (thanks @zixuanguo786-ctrl, #103; follow-up #136).
- Package Markdown prompt assets in wheels and tolerate Windows temporary-file
  cleanup failures (thanks @nankingjing, #135; follow-up #137).
- The `codex_exec` target sends its prompt to `codex exec -` over stdin, as the
  optimizer and SkillOpt-Sleep backends do. With the prompt as an argument,
  Codex also read the trainer's stdin and appended it, so a run started from a
  pipe (the Copilot MCP plugin, `ssh host cmd`, `docker run -i`) hung until the
  rollout timed out, or sent whatever arrived on that pipe to the model
  (#490).
- A `codex_exec` rollout that hits `exec_timeout` saves what Codex printed to
  `codex_raw.txt` as text. On Linux and macOS Python hands that output back as
  bytes. When only one stream had output (usually Codex's banner on stderr)
  and `codex_raw.txt` had no earlier turn, saving it raised `TypeError: write()
  argument must be str, not bytes`, which replaced the timeout as the rollout's
  error and left `codex_raw.txt` empty. Otherwise the output was saved as
  `b'...'` text (#524).
- Exclude sub-agent transcripts and plugin-generated sessions from Sleep task
  mining (thanks @codeL1985, #99).
- Normalize validation-gate density against the proposed edits and handle
  zero-edit candidates safely (thanks @SparshGarg999, #102).
- Route optimizer-role MiniMax calls through the MiniMax backend (thanks
  @jcforever1, #116).
- The WebUI Results tab reads the run folders the trainer writes. It expected a
  `<benchmark>/<run>/config.yaml` layout that nothing produces, so a finished
  run showed up as its `skills/` and `steps/` folders with no score. It now
  lists each run with its benchmark, best selection score and step count, from
  `config.json`, `summary.json` and `history.json` (#492).
- The WebUI launch check resolves the config the same way `scripts/train.py`
  does. It ignored `model.backend`, so a config that picks `claude`, `codex`,
  `copilot` or `openai_compatible` that way was refused for a missing Azure
  endpoint that training never uses. With a target-only backend such as `qwen`
  or `claude_code_exec`, it now asks for an Azure endpoint for the optimizer
  only. For a Qwen target it then checks the server at the URL training uses.
  A role backend training would reject, such as `target_backend: codex`, is
  now reported before launch (#575).
- The WebUI launch check reads the backend settings from the same environment as
  training, with `.env` and `.secrets/*.env` applied. A bad value in the shell no
  longer blocks a launch that `.env` fixes (#635).
- The WebUI and the research MCP server read the training output as UTF-8. On
  Windows with a Chinese, Japanese or Korean code page, the WebUI stopped
  reading at the first `—` or `→`, and the training hung (#598).
- Surface Claude CLI spawn failures instead of silently turning them into zero
  scores (thanks @Phoenix0531-sudo, #126).
- Improve Claude CLI behavior on Windows, including `.cmd` resolution and
  long-prompt handling (thanks @codeL1985, #98).
- All CLI backends exchange UTF-8 with their CLI on Windows. Some calls used the ANSI
  code page, so replies were garbled and could be staged as the new skill, and a
  prompt with a character outside the code page never reached the CLI (#596).
- Preserve the scheduler's established annealing contract while expanding its
  endpoint and sequence coverage (thanks @nankingjing, #123; follow-up #133).
- Stop SearchQA `sub_em` from scoring an empty or article-only answer as a
  match, and from letting a gold answer that normalizes to empty match every
  prediction (thanks @Shizoqua).
- Skip step-level edits whose target runs into a protected slow-update or
  appendix region, so a `replace` or `delete` can no longer remove the start
  marker and expose the protected content (thanks @Shizoqua).
- Score LiveMathematicianBench answers written as `(B)`, `[B]`, or `**B**` as
  the choice they name instead of marking them wrong (thanks @Shizoqua).
- Ignore sentence-ending periods when normalizing OfficeQA answers, so a
  correct answer such as `42.` matches the gold `42` instead of scoring zero
  exact match and F1 (thanks @Shizoqua).
- Score the last `<answer>` tag in an OfficeQA response, as SearchQA and
  LiveMathematicianBench already do, so a model that revises its answer is
  graded on the revision instead of the draft (thanks @Shizoqua).
- Skip Claude Code, Codex and Cursor transcript lines that are cut
  mid-character or are valid JSON but not an object, instead of aborting the
  whole Sleep harvest (thanks @1AbdullahButt).
- Compare the Sleep harvest cutoff, stored in local time, with UTC Claude
  Code, Codex and Pi transcript timestamps as instants rather than strings.
  East of UTC, sessions that ended in the hours after a harvest were never
  harvested (thanks @1AbdullahButt).
- Treat a SearchQA gold answer given as a single string as one answer instead
  of a sequence of characters, in scoring and in the gold answers recorded on
  rollout rows. The correct answer was scored as wrong and a one-letter answer
  as correct (thanks @Shizoqua).
- Keep the DocVQA answer when a stray `<answer>` or `</answer>` follows the
  final answer, instead of scoring the wrong text and giving a correct answer
  ANLS 0 (thanks @Shizoqua).
- Keep numeric `0` gold answers and ids when loading OfficeQA JSON splits
  instead of treating them as missing, and load integral floats such as
  `1776.0` as `1776`, so a correct integer answer is no longer scored wrong
  (thanks @Shizoqua).
- Detect SkillOpt-Sleep refusals written with a typographic apostrophe, such as
  `I can’t help with that.`, so the `no_refusal` rule check no longer gives a
  bare refusal full credit (thanks @Shizoqua).
- Ignore an `<answer>` opening tag mentioned in the reasoning before the real
  answer in SearchQA, LiveMathematicianBench and OfficeQA, as DocVQA already
  does, instead of scoring the text between them and marking a correct answer
  wrong (thanks @Shizoqua).
- Report hard selection accuracy in the run summary's `best_selection_hard`
  and reused `final_selection_hard` instead of the gate-metric score, which
  differs under the `soft` and `mixed` gate metrics or the semantic-density
  bonus (thanks @Shizoqua).
- SkillOpt-Sleep's Claude backend treats a non-zero `claude -p` exit as a
  failed call. In text mode the CLI prints an error result such as
  `API Error: 529 ...` to stdout and exits 1, and that text was scored and
  cached as the answer, so a re-score after the API recovered got the cached
  error back. The call now returns an empty response and records the error in
  `last_call_error`, like the Pi, Codex and Cursor backends (#443).
- SkillOpt-Sleep matches feedback phrases as whole words. `_detect_feedback`
  tested `phrase in text`, so `no,` fired inside `piano,`, `undo` inside
  `undoes`, `correct` inside `incorrect` and `nice` inside `Venice`, and an
  ordinary request could be mined as a failed task. Phrases now match on word
  boundaries, a positive phrase inside a negative one (`fixed` in `not fixed`)
  or directly after a negation (`no thanks`, `not great`) no longer counts as
  approval, and curly apostrophes are normalized so `didn’t` is detected
  (thanks @Vidwaansinghania, #457).
- SkillOpt-Sleep's heuristic miner respects the order of feedback. Its
  docstring says "negative feedback present and no later positive -> fail",
  but any negative signal gave `fail`, so a session where the user said
  "that's wrong" and then "perfect, thanks" was mined as a failed task. The
  Claude Code harvester now records signals per user turn
  (`SessionDigest.feedback_by_turn`), and a task whose last negative turn is
  followed by approval is mined as `success`. Harvesters that do not record
  turn order keep the old rule (thanks @Vidwaansinghania).
- Resuming a SearchQA, DocVQA, OfficeQA or LiveMathematicianBench rollout no
  longer glues a new row onto a last `results.jsonl` line that has no newline.
  Both rows on that line became unreadable, so the next resume ran those tasks
  again. The unterminated line is now ended first. Files whose last line ends
  in a newline are appended to exactly as before.

### Security
- Prevent managed-identity credentials from being sent to non-Azure or
  non-HTTPS endpoints, and isolate compatible-provider request extensions
  from native Azure mode in SkillOpt-Sleep (#138, following
  @Alphaxalchemy's #129).

### Tests
- Unit tests for `consolidate_appendix_notes`, the optimizer pass that
  compacts the skill-aware Execution Notes Appendix. They cover the skipped
  call for fewer than two notes, the request it sends, fenced and note-object
  replies, and that an exception, an unparseable, empty or wrong-key reply,
  or a longer result returns the original notes. The optimizer call is
  faked, so no model is contacted (thanks @Shizoqua).
- Add focused OpenCode backend coverage and opt-in real-CLI smoke tests for
  tool-aware replay and a seeded plain cycle.
- Strengthen SkillOpt-Sleep verifier-discipline assertions, including recorded
  scores and gate actions (thanks @Tanmay9223, #96).
- Add focused coverage for the validation-gate decision core and edit-budget
  schedulers (thanks @nankingjing, #122, #123).
- Add focused coverage for the DocVQA ANLS evaluator, including the 0.5
  threshold boundary, the maximum over gold answers, and the accepted gold
  answer formats (thanks @Shizoqua).
- Add focused coverage for LiveMathematicianBench choice shuffling: the
  correct answer keeps its text after relabeling, evaluation batches are
  deterministic for a seed, loaded items are not mutated, and an epoch covers
  each training item once (thanks @Shizoqua).

### Acknowledgements 🙏
Thank you to the contributors behind this unreleased work:
@AKhozya, @Alphaxalchemy, @Hrushikesh-ramilla, @Phoenix0531-sudo,
@SparshGarg999, @Tanmay9223, @chirag127, @codeL1985, @dimitarvdenev,
@bogdanbaciu21, @ichoosetoaccept, @jcforever1, @nankingjing, @wilyan09007,
@xs229, and @zixuanguo786-ctrl.

## [0.2.0] — 2026-07-02

The headline of this release is **SkillOpt-Sleep**: a nightly offline
self-evolution engine that harvests a coding agent's real session
transcripts, mines recurring tasks, replays them offline, and consolidates
short-term experience into long-term memory and skills — all behind the same
held-out validation gate that keeps SkillOpt training honest. It ships as a
decoupled top-level package (`skillopt_sleep/`, zero dependency on the
research code) and as the new `skillopt-sleep` CLI.

### Added
- **SkillOpt-Sleep engine** — nightly offline self-evolution cycle
  (harvest → mine → replay → consolidate) behind a validation gate, exposed
  as the `skillopt-sleep` console script and `python -m skillopt_sleep`.
  - Multi-objective reward (accuracy / tokens / latency) with user preferences.
  - Multi-rollout contrastive reflection under a token/time budget.
  - Experience replay + controllable dream rollouts (opt-in).
  - Slow-update long-term memory field (runs even with the gate off).
  - 3-way train/val/test split with `gate_mode on|off`.
  - Verifier-discipline validation gate, with a stress-test suite
    (thanks @Tanmay9223, #87).
- **Cross-tool backends & plugin shells** for Claude Code, Codex, Copilot,
  Devin, and OpenClaw:
  - Codex Desktop transcript harvesting, skill-first Codex integration, and a
    reviewed task-file flow (thanks @Kirchberg, #48, #49, #60).
  - GitHub Copilot backend (`CopilotCliBackend`) + research-engine MCP plugin
    (thanks @Dongbumlee, #50).
  - Devin plugin: MCP server + ATIF-v1.7 harvest (thanks @xerxes-y, #88).
  - OpenClaw shell for SkillOpt-Sleep (thanks @Elzlxx, #59).
- **SearchQA** split materialization helper and fail-fast on systemic rollout
  failures, with a `searchqa` install extra (thanks @summerview1997,
  #63, #64, #65).
- WebUI environment loading and backend preflight (thanks @summerview1997, #63).

### Changed
- Decoupled the Sleep engine into a standalone top-level `skillopt_sleep/`
  package with zero dependency on the research code.
- Made `EnvAdapter.reflect` a shared default so reflect kwargs are no longer
  dropped (thanks @imshunsuke, #44).
- English-only pass across the engine, plugins, and docs.

### Fixed
- Windows robustness for the Claude/Codex backends, plus a hardened JSON
  fallback path (thanks @Yif-Yang, #79).
- Reject prose pseudo-JSON wrapped in single quotes/backticks (#82).
- Surface Codex auth/model/version failures instead of silently scoring 0
  (thanks @dmmdea, #92).
- Redact secrets before persisting cycle diagnostics.
- Configure the `qwen_chat`/`minimax` backends so local LLM endpoints work
  (thanks @imrehg, #85).
- Forward the Qwen target timeout and gate `enable_thinking` for vLLM targets
  (thanks @mvanhorn, #40).
- Make `--bare` conditional on `ANTHROPIC_API_KEY` (#68), add a
  `SKILLOPT_SLEEP_PYTHON` override with a lookback-hours first-run fallback
  (#74), and fix ALFWorld gamefile paths relative to `ALFWORLD_DATA`.

### Packaging
- Bump `skillopt`, `skillopt.__version__`, and `skillopt_sleep.__version__`
  to `0.2.0`.
- Restore `skillopt_webui` to the built wheel (it was dropped when the
  `packages.find` include list was made explicit).
- Add the `searchqa` extra and include `json_repair` in the `claude`, `qwen`,
  and `all` extras.

### Acknowledgements 🙏
v0.2.0 landed thanks to our community contributors — thank you!

- @Kirchberg — Codex Desktop harvesting, skill-first Codex integration,
  reviewed task-file flow (#48, #49, #60)
- @Dongbumlee — GitHub Copilot backend + research-engine MCP plugin (#50)
- @summerview1997 — SearchQA materialization, rollout fail-fast, WebUI
  preflight (#63, #64, #65)
- @xerxes-y — Devin plugin: MCP server + ATIF-v1.7 harvest (#88)
- @Elzlxx — OpenClaw shell for SkillOpt-Sleep (#59)
- @imshunsuke — shared `EnvAdapter.reflect` default + docs fixes (#43, #44)
- @mvanhorn — Qwen timeout forwarding + `enable_thinking` gating (#40)
- @dmmdea — surface Codex auth/model/version failures (#92)
- @Tanmay9223 — verifier-discipline stress test (#87)
- @imrehg — `configure_qwen_chat` for local LLM endpoints (#85)
- @samuelgoofus-boop — community contributions

Special thanks to @Yif-Yang for driving the SkillOpt-Sleep engine.

**Full changelog:** https://github.com/microsoft/SkillOpt/compare/v0.1.0...v0.2.0

## [0.1.0] — 2026-06-02

Initial public release: the full training loop (rollout → reflect →
aggregate → select → update → evaluate), multi-backend support
(OpenAI / Azure / Claude / Qwen / MiniMax), six built-in benchmarks, and the
WebUI dashboard.

[0.2.0]: https://github.com/microsoft/SkillOpt/releases/tag/v0.2.0
[0.1.0]: https://github.com/microsoft/SkillOpt/releases/tag/v0.1.0
