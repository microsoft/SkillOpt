# Contributing to SkillOpt

Thank you for your interest in contributing! SkillOpt welcomes contributions of all kinds.

## Getting Started

```bash
git clone https://github.com/microsoft/SkillOpt.git
cd SkillOpt
python -m pip install -e ".[dev,docs]"
```

## How to Contribute

### 🐛 Bug Reports
Open a GitHub issue with reproduction steps, expected/actual behavior, and your config file (remove API keys).

### 🔧 Add a Benchmark
See the [guide](docs/guide/new-benchmark.md) and use the scaffold at
`skillopt/envs/_template/`. Register the adapter lazily in both
`scripts/train.py` and `scripts/eval_only.py`, and add focused tests.

### 🤖 Add a Model Backend
First check whether the built-in `openai_compatible` backend covers the
provider. Otherwise follow the function-based backend contract in the
[backend guide](docs/guide/new-backend.md), including routing, configuration,
token accounting, and no-network tests.

### 📝 Improve Documentation
```bash
python -m mkdocs serve   # Preview at http://localhost:8000
```

## Pull Request Process

1. Fork the repo and create a feature branch
2. Make changes and run focused tests plus `python -m pytest -q`
3. Submit a PR with a clear description
4. For documentation changes, run `python -m mkdocs build --strict`
5. Ensure CI passes

## Review norms for behaviour changes

**Off means unchanged.** With a new option off, keep these byte-identical to
`main`: everything the model sees (prompts, tool schemas, request parameters,
tool-call strings fed back to reflection); the rollout sequence, scores, gate
decisions and selected skills; every file the run writes, including JSON key
order. Add new keys only when the feature is on. The one exception is the
effective-config snapshot (`config.json`, `summary.json["config"]`), which may
carry a documented new key at its off default. Any other additive schema
change needs maintainer approval, a test that old readers still work, and a
CHANGELOG line. Log wording isn't covered, but keep the markers the WebUI
parses (`1/6`…`6/6`, `slow update`, `baseline` + `evaluate`, `[STEP`,
`[EPOCH`), and note user-visible log changes in the CHANGELOG.

**Issue first for large or protocol changes.** Open an issue before a PR that
changes evaluation, gating, selection, caching, concurrency or prompts, or
adds more than about 400 lines under `skillopt/engine`, `skillopt/evaluation`
or `skillopt/envs`. Performance claims need the exact commands, raw per-run
numbers, and evidence that accuracy and saved artifacts are unchanged (or a
stated, measured difference).

## Third-party services

**Model endpoints.** Providers that work with the `openai_compatible` backend can
be listed on the [third-party endpoints page](docs/guide/third-party-endpoints.md),
with one table row (name, base URL, one example model ID) and at most three lines
of notes.

- Notes cover only what changes a run: the model ID format, regional base URLs,
  and any routing or fallback that can serve a different model. One docs link is
  fine.
- The example is a general-purpose chat model from the provider's public model
  list, with its version in the name. It isn't a router, or a name that moves to
  newer models, such as `deepseek-chat`.
- No claims about price, speed, quality, privacy, data retention, safety or
  compliance, and no sign-up, referral or tracking links. We don't join referral
  or revenue-share programmes.
- Say in the PR if you work for the provider.
- We remove a row if we learn that its endpoint or example model no longer works.

## Code Style
- Follow existing patterns in the codebase
- Use type hints for function signatures
- Keep docstrings concise

## License
By contributing, you agree your contributions are licensed under the [MIT License](LICENSE).
