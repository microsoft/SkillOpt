# AppWorld

[AppWorld](https://github.com/StonyBrookNLP/appworld) is a benchmark of everyday tasks: an agent writes Python against 9 simulated apps (Spotify, Venmo, a file system, a phone, and others) behind 457 APIs. Each task is graded by the benchmark's own state-based unit tests.

SkillOpt's AppWorld environment is an adaptation of AppWorld's `react_code` agent:

- AppWorld's few-shot ReAct prompt, copied unchanged and sent as one user message after the task instruction.
- Native tool calls: one `execute_code` tool instead of fenced code blocks in the reply.
- A short system prompt of SkillOpt's own and three closing lines after the few-shot (date and time, the `execute_code` convention, the call budget).
- AppWorld's budget of 50 executed tool calls per task.

Because of these changes, scores are not comparable with the AppWorld leaderboard.

The skill is appended to the system prompt under `## Skill Knowledge`. An empty skill adds nothing.

The prompt's placeholders are filled the way AppWorld's own `react_code` agent fills them: the task instruction, the supervisor's name, email and phone, and `{{ app_descriptions }}` (the app list, read once from the AppWorld venv; a venv that cannot produce it stops the run).

The few-shot prompt is AppWorld's, under the Apache License 2.0. Its licence text and a notice (source URL, commit, "copied unchanged") ship next to it in `skillopt/envs/appworld/prompts/` (`LICENSE`, `NOTICE`).

## Install

AppWorld's dependencies conflict with SkillOpt's, so install AppWorld into its own virtual environment. SkillOpt starts AppWorld environment servers from that venv and talks to them over HTTP (see [Servers](#servers)).

```bash
# 1. AppWorld in its own venv
python -m venv ~/venvs/appworld
~/venvs/appworld/bin/pip install appworld   # or `pip install -e <clone>` from source
~/venvs/appworld/bin/appworld install
~/venvs/appworld/bin/appworld download data --root ~/.appworld-roots/skillopt-appworld

# 2. Tell SkillOpt where it is
export APPWORLD_VENV=~/venvs/appworld      # or env.appworld_venv in the config
```

`env.appworld_root` (default `~/.appworld-roots/skillopt-appworld`) must contain the downloaded `data/` directory.

## Build the split

Task instructions stay in your local AppWorld data; SkillOpt does not ship them. Build the split once:

```bash
python -m skillopt.envs.appworld.make_split \
    --appworld_root ~/.appworld-roots/skillopt-appworld --out data/appworld_split_full
```

| Split | AppWorld source | Tasks | Use |
|---|---|---|---|
| train | `train` | 90 | rollouts the optimizer reflects on |
| val | `dev` | 57 | selection gate and Best-skill choice only |
| test | `test_normal` + `test_challenge` | 168 + 417 = 585 | final report only |

`--test_set scen1` builds a cheaper 195-task test split instead. It takes one task per scenario, using the lists in `skillopt/envs/appworld/splits/`.

## Run

The model endpoint is any OpenAI-compatible server (vLLM, SGLang, or a hosted gateway) set through `QWEN_CHAT_BASE_URL`, plus `QWEN_CHAT_API_KEY` if the server needs one.

```bash
export QWEN_CHAT_BASE_URL=http://<host>:<port>/v1
python scripts/train.py --config configs/appworld/qwen38_nothink_gated.yaml \
    --out_root outputs/appworld_gated

python scripts/eval_only.py --config configs/appworld/qwen38_nothink_gated.yaml \
    --skill outputs/appworld_gated/best_skill.md --split valid_unseen   # valid_unseen = test split
```

| Config | Slow update | Per-step gate |
|---|---|---|
| `qwen38_nothink_gated.yaml` | candidate must pass the selection gate (paper setting) | on |
| `qwen38_nothink_force.yaml` | written unconditionally | on |
| `qwen38_nothink_noslow.yaml` | off (meta skill stays on) | on |
| `qwen38_nothink_accept_all.yaml` | written unconditionally | off (every candidate accepted; Best still tracked) |
| `qwen38_nothink_simplify.yaml` | off (meta skill off too) | off; val only on each epoch's last step, ship Last ("Simplified", run with `train.num_epochs=2`) |

Variants of the Simplified config: `qwen38_exec_nothink_opt_think_simplify.yaml` and `qwen38_think_simplify.yaml` (thinking on for the optimizer, or for both roles), `qwen35_4b_exec_qwen38_opt_simplify.yaml` (Qwen3.5-4B executor; set `model.target_qwen_chat_base_url` and `model.optimizer_qwen_chat_base_url` when the two models are served separately) and `qwen35_4b_simplify.yaml` (Qwen3.5-4B for both roles; not recommended, see the results page).

Each episode needs one AppWorld server, and `env.workers` sets how many run at once. Servers bind free ports in `[env.port_base, env.port_base + env.port_span)`.

### Servers

- **What runs.** Each server is AppWorld's environment server app (`appworld.serve.environment:app`, the app `appworld serve environment` runs), started with uvicorn from the AppWorld venv. SkillOpt does not use the CLI because it always binds `0.0.0.0`, which would expose `/execute` (arbitrary code execution) on the network, and because it kills whatever process holds the requested port before binding.
- **Loopback only.** Servers bind `127.0.0.1`. Requests to them never go through an HTTP proxy, whatever `http_proxy` says.
- **Allowlisted environment.** A server executes model-written code, and AppWorld's safety guard is in-process, not an OS sandbox. So a server sees only `PATH`, `HOME`, `LANG`, `LC_*`, `TMPDIR`, `APPWORLD_ROOT`, `APPWORLD_CACHE` and `NO_PROXY`, never provider API keys.
- **One world per task.** After a task is graded, `/close` releases its world before the server takes the next task. A server that fails `/close`, times out or dies is replaced.
- **Ports.** A per-port lock file (in the system temp directory) is held for each server's lifetime, so SkillOpt processes whose port ranges overlap never share a port; separate ranges are not required. If a run is killed without cleanup (SIGKILL, OOM), the next run that claims the port stops the leftover server. SIGTERM and Ctrl-C stop all servers and drop queued tasks.
- **Broken setups fail.** If a replacement server cannot start, the batch continues with one server fewer and fails once none is left. A batch in which at least 90% of tasks are infrastructure failures raises instead of being scored as zeros.

## How tasks are scored and what the optimizer sees

- **Official interface only.** SkillOpt talks to AppWorld only through the environment server routes `/initialize` (with `load_ground_truth=False`), `/execute`, `/task_completed`, `/evaluate` and `/close`.
  - `hard` is AppWorld's task goal completion: all of the task's tests pass.
  - `soft` is the fraction of tests that pass.
  - An episode that crashes on infrastructure is kept and counted as a failure.
- **Failure feedback.** For a failed train task, the analysts and the slow update see up to 8 of the failed test descriptions from `/evaluate` (for example "assert answers match"). This feedback comes only from train rollouts. Val is used only for its score, and test is never seen during training. Set `env.fail_reason_style`:
  - `checks` (default): leads with the failed tests. It names the stop reason only when the stop reason itself explains the failure: the call budget ran out, a generation or context limit was hit, or `complete_task` never succeeded.
  - `legacy`: opens every failure with the stop reason. `no_tool_call` is how every AppWorld episode normally ends, so naming it as the outcome of a failure can reinforce a mistaken "emit no text after `complete_task`" rule once such a rule is in the skill. Use `legacy` only to reproduce older runs.

## Results

Results for three executor / optimizer pairs (Qwen3.8-27B / Qwen3.8-27B, Qwen3.5-4B / Qwen3.5-4B and Qwen3.5-4B / Qwen3.8-27B) under the four slow-update settings, and for the cheaper Simplified recipe (including thinking-on runs), are on [AppWorld Results](appworld-results.md).
