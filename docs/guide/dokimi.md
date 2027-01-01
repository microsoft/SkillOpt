# Executable task rewards with Dokimi

Use `env.name: dokimi` to train a skill against Docker-verified coding tasks. SkillOpt reads the train dialogues, proposes edits and applies its selection gate. Dokimi launches the target coding agent and verifier in a separate process for each rollout. The example runs Claude Code on Bedrock `us.anthropic.claude-haiku-5-5` with forced skill loading. The smoke config uses `us.openai.gpt-6.2-astra` for reflection.

## Run one training step and evaluate on public SpreadsheetBench tasks

Start in the SkillOpt checkout containing the adapter. The commands use Linux x86‑64, Bash, uv, Python 3.13, Docker with access to the base and solver images, and access to the two Bedrock models.

```bash
repo=$(pwd -P)
uv venv --seed --python 3.13 .venv
uv pip install --python .venv/bin/python -e '.[dev,dokimi]'
work=$(mktemp -d)
git clone https://github.com/intel/dokimi.git "$work/Dokimi"
git -C "$work/Dokimi" checkout 3a040c9f14ed0acb5b764e49264f533696316f75
project="$work/Dokimi/dokimi"
(cd "$project" && make dev && ../.venv/bin/python cli.py tasks run --help)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q tests/test_dokimi*.py
```

Supply `AWS_REGION` and `AWS_BEARER_TOKEN_BEDROCK` in the calling environment. Both models must be available in that region. These settings select the optimizer's Bedrock Chat Completions endpoint and its token-limit parameter. The example reuses the Bedrock token for the optimizer. Use a separate optimizer token if the two roles need different permissions.

```bash
export CLAUDE_CODE_USE_BEDROCK=1 LITELLM_LOCAL_MODEL_COST_MAP=True
export OPTIMIZER_OPENAI_COMPATIBLE_BASE_URL="https://bedrock-runtime.${AWS_REGION}.amazonaws.com/openai/v1"
export OPTIMIZER_OPENAI_COMPATIBLE_API_KEY="$AWS_BEARER_TOKEN_BEDROCK"
export OPTIMIZER_OPENAI_COMPATIBLE_TOKEN_LIMIT_FIELD=max_completion_tokens
```

The materializer uses the workbook pairs and instructions from SpreadsheetBench‑912 v0.1. It selects the first two train IDs, one validation ID and four test IDs from SkillOpt's published SpreadsheetBench ID lists. The lists originally refer to Verified‑400. The 912 release supplies three workbook variants for each of these seven tasks. SkillOpt's SpreadsheetBench comparator scores the publisher's answer ranges. Dokimi's binary reward requires the program to pass every case. The log entry `SPREADSHEET_CASES` retains individual case verdicts. The example verifier accepts a regular `output.xlsx` file up to 64 MiB.

From the same shell, fetch the public data and build the evaluator image.

```bash
git clone https://github.com/RUCKBReasoning/SpreadsheetBench.git "$work/source"
git -C "$work/source" checkout 49b73a94775fb489063f60ca1865e3a650079a79
(cd "$work" && echo '9cf7228b54f1edcdd4b372eb736774adf29cb4f804c9920229bac6c154833399  source/data/spreadsheetbench_912_v0.1.tar.gz' | sha256sum -c -)
(cd "$work" && tar -xzf source/data/spreadsheetbench_912_v0.1.tar.gz)
mkdir -p "$work/image/wheels"
cp configs/dokimi/spreadsheetbench/Dockerfile "$work/image/"
.venv/bin/python -m pip download --only-binary=:all: --platform manylinux2014_x86_64 \
  --python-version 3.12 --implementation cp --abi cp312 -d "$work/image/wheels" \
  --require-hashes -r configs/dokimi/spreadsheetbench/requirements.txt
docker build -t skillopt-spreadsheet-public:v1 "$work/image"
image=$(docker image inspect --format '{{.Id}}' skillopt-spreadsheet-public:v1)
p="$work/panel"
.venv/bin/python -m scripts.materialize_dokimi_spreadsheetbench \
  "$work/all_data_912_v0.1" "$p" --image "$image"

common=("env.dokimi_python=$project/../.venv/bin/python" "env.dokimi_cli=$project/cli.py"
        "env.dokimi_skill_bundle=$p/seed"
        "env.skill_init=$repo/skillopt/envs/spreadsheetbench/skills/initial.md")
.venv/bin/skillopt-train --config configs/dokimi/train.yaml --cfg-options "${common[@]}" \
  "env.split_dir=$p/training/splits" "env.dokimi_tasks_root=$p/training/tasks" \
  "env.out_root=$work/train/results" train.train_size=2 train.batch_size=2 gradient.minibatch_size=2
.venv/bin/python configs/dokimi/summarize.py "$work/train" train
(cd "$work/frozen" && sha256sum -c SHA256SUMS)
.venv/bin/skillopt-eval --config configs/dokimi/holdout.yaml --skill "$work/frozen/best_skill.md" \
  --split valid_unseen --cfg-options "${common[@]}" "env.split_dir=$p/holdout/splits" \
  "env.dokimi_tasks_root=$p/holdout/tasks" "env.out_root=$work/eval/results" evaluation.test_env_num=0
.venv/bin/python configs/dokimi/summarize.py "$work/eval" eval
```

The agent receives the first input workbook and writes a Python program. After the solver exits, the verifier runs the program in a fresh directory per workbook and compares the requested cells with the gold workbook. Gold workbooks and alternate inputs are staged only for verification. The optional `docker-oracle` control looks up the publisher's answer by the hash of the input workbook. Before creating a panel, the materializer checks each selected answer position for nonempty A1 cells or bounded A1 ranges. It reports invalid public labels with the task ID. It also checks that identical input files have compatible published answers in the scored cells. It aborts preparation if it finds contradictory labels. The oracle checks the data wiring and reward calculation. `docker-null` checks the missing-program case. Read the raw `reward` for this control because Dokimi counts a failing untouched start as a successful null check.

## Configure a dataset

Use absolute paths for CLI overrides. Relative adapter paths resolve from the invocation's working directory. Each split directory under `env.split_dir` contains an `items.json` array, for example `[{"id":"workbook-example","task_type":"coding"}]`. IDs are unique across `train`, `val` and `test`. The dedicated `env.dokimi_tasks_root` contains the corresponding Harbor task directories with `task.toml` and public `instruction.md`. For training, supply only train and validation tasks, an empty test array and `evaluation.eval_test: false`. The separate holdout configuration uses empty train and val arrays. The evaluation CLI also accepts `--split train` and `--split all`.

| Config key | Value |
| --- | --- |
| `env.dokimi_python`, `env.dokimi_cli` | Interpreter in the Dokimi virtualenv and path to its `cli.py`. The adapter reads the schema shipped in the same checkout. |
| `env.skill_init` | Markdown body for the initial skill, e.g. `export/seed-body.md`. The eval CLI takes a body through `--skill`. |
| `env.dokimi_skill_bundle` | Seed directory, e.g. `export/seed/`. Each rollout copies it, preserves the frontmatter and resources, and replaces the body of `SKILL.md`. |
| `env.dokimi_forward_aws_credentials` | Defaults to `false`. Set to Boolean `true` only for a trusted target that needs IAM credentials. The runner logs a warning. |
| `env.dokimi_loading` | `forced` (default) directs Claude Code to invoke the mounted skill. `discovery` exposes the same bundle and lets the agent decide whether to invoke it. |
| `model.target`, `model.optimizer` | Dokimi target model and SkillOpt optimizer model. |
| `env.dokimi_reps`, `env.dokimi_timeout_sec` | Repeats per task and timeout in seconds for the entire Dokimi CLI invocation. |

## Read the evidence

### Credentials and isolation

SkillOpt starts the pinned CLI as the same host user. The CLI can read host files,
including `~/.aws`. It receives the Bedrock bearer token and region, runtime,
Docker, proxy, CA and provider settings. It gets an empty Claude settings
directory so host settings cannot reintroduce credentials. The opt-in above
also forwards `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`,
`AWS_PROFILE`, `AWS_CONFIG_FILE` and `AWS_SHARED_CREDENTIALS_FILE` to the CLI.
A host profile alone does not make its files available in Docker.

The solver can read its own credentials. Use a scoped, short-lived token.
On the pinned Claude harness the solver runs as UID 10001 with a temporary
home. Docker exec supplies the token, region, provider flags, Claude settings,
CA paths and rewritten proxy variables via a mode-0600 host environment file.
The supervisor removes the CLI temporary directory on exit, including
credential files left behind by an interrupted CLI. With forwarding enabled the solver may receive IAM keys and copies of explicit
credential files. Dokimi copies credential and CA files with mode 0400 and
removes them before verification. It copies the CLI, skill and task inputs
into the container. This example has no host bind mounts or Docker socket
mount. The solver's internal network routes outbound requests through a
sidecar limited to provider hosts and any task-approved destinations.
The verifier runs separately from the solver process. Keep raw logs private.

### Interruption and cleanup

Size `env.dokimi_timeout_sec` for the largest sequential batch. Multiply the
task count by `env.dokimi_reps` and the sum of the solver and verifier time
limits, then allow extra time for Docker setup, builds and cleanup. Four tasks
at one repeat with 300 s for the solver and 240 s for verification need
2,160 s plus overhead. The example allows 2,700 s. Reaching the batch
deadline aborts the rollout.

A separate supervisor watches a pipe from SkillOpt. On a batch deadline,
Ctrl-C, SIGTERM or SIGHUP to the supervisor, or loss of the parent, it sends
SIGTERM to the CLI process group,
allows up to 15 seconds for CLI shutdown and kills survivors. Dokimi stops
tracked subprocesses on SIGTERM. The supervisor also stops leftover CLI
helpers after a successful run. Docker resources can survive that signal.
For the pinned checkout, the supervisor records existing labelled networks
before launch. On cancellation (even if the CLI exits zero) or failure,
it attempts cleanup for each matching label independently. It removes
containers and networks matching a new `dokimi.run` label for this CLI PID
and task. Use a local daemon with a
shared host PID namespace. If the daemon is unavailable or the supervisor
itself dies, check the remaining labels manually. A later run will not
remove resources that predate it.

### Interpreting results

Each rollout creates a fresh `dokimi-*/` directory with the raw `tasks.json`, `dokimi.log`, `trials/`, bundle, manifest and validated `rollouts.json`. The manifest records model IDs, harness, loading mode, revisions, bundle hashes, arguments, image ID, usage and elapsed time. For built images it inspects the local tag after the batch. This cannot prove which image ran if the tag moved. For reproducibility, use an immutable image ID as in the example. For predeclared images it reads the inspected ID from Dokimi. Keep task image tags stable during comparisons. To compare how the agent loads a frozen skill, repeat the holdout command with `env.dokimi_loading=discovery` and a fresh `env.out_root`. The two modes use `docker-claude-skill:<bundle>` and `docker-claude-skill-discover:<bundle>`. For each task and repeat, compare the verifier verdict and the manifest's `n_skill_invocations`. This count measures explicit Skill tool calls. An agent can also open files with other tools. For a separate no-skill control, use Dokimi's `docker-claude` harness. To check a verifier, run `docker-oracle` and `docker-null` on the same pinned image.

The adapter checks the full task/harness/repeat matrix. A completed verifier can return a binary zero. A missing verdict, invalid row, infrastructure timeout or failed CLI aborts the batch. The pinned Dokimi writes an explicit repeat index for multi-repeat requests and uses the trial directory `run1` for a single-shot request. SkillOpt rows contain the task ID and repeat separately, so downstream comparisons can group repeats by task.

The pinned CLI uses exit 124 for several phases. The adapter applies these rules
in addition to the schema, distinct trial directories and matrix checks.

| Evidence | Decision |
| --- | --- |
| Successful operations, CLI cell exit 0, completed or successful verdict (terminal reason may be absent), consistent binary reward | Score the verifier reward, including 0 |
| `solver_timeout`, cell exit 124, failed verdict, reward 0 and successful harness operations | Score 0, set `fail_reason: solver_timeout` and count it in manifest `solver_timeouts` |
| `error`, `solver_error`, `verifier_timeout`, generic `timed_out`, `dry_run`, `missing_step_verdict` or `recompile_failed` | Abort even if the solver timeout flag is present |
| Any other exit or terminal state, failed operation, inconsistent reward, invalid schema or incomplete sweep | Abort |
| All attempts failed and no solver trace contains assistant text or a tool call | Abort |

Rows expose `metrics.cost_usd`, `elapsed_sec`, `total_tokens` and
`n_skill_invocations` under `metrics`. Unknown or incomplete prices are null.
On this pinned Claude harness a single terminal receipt covers the session,
even when the agent made multiple turns.

Only train writes `predictions/<segment>/conversation.json`. The optimizer sees the public instruction, up to 40 allowlisted tool names in order and the verifier verdict. The primary task JSON, solver stream and test outputs stay in the measurement directory. Use `train/results/history.json` for the selection decision, `frozen/SHA256SUMS` for the selected body, and the two `cost-and-results.json` files for solver time, reported dollar amounts, pricing coverage and optimizer token usage. Missing prices are represented as JSON null.
