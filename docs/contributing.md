# Contributing to SkillOpt

Thank you for your interest in contributing to SkillOpt! This guide covers how to get started.

## Development Setup

```bash
git clone https://github.com/microsoft/SkillOpt.git
cd SkillOpt
pip install -e ".[dev]"
```

## Ways to Contribute

### 🐛 Bug Reports

Open an issue with:

- Steps to reproduce
- Expected vs actual behavior
- Config file used (sanitize API keys)
- Python version and OS

### 🔧 New Benchmark

See [Add a New Benchmark](guide/new-benchmark.md) for the implementation guide.

**Checklist:**

- [ ] Data loader in `skillopt/envs/<benchmark>/dataloader.py`
- [ ] Scored rollout implementation in `skillopt/envs/<benchmark>/rollout.py`
- [ ] Per-item `predictions/<id>/conversation.json` artifacts for shared reflection
- [ ] Environment adapter in `skillopt/envs/<benchmark>/adapter.py`
- [ ] Config file in `configs/<benchmark>/default.yaml`
- [ ] Lazy registration in `scripts/train.py` and `scripts/eval_only.py`
- [ ] Focused tests and an optional seed skill referenced by `env.skill_init`
- [ ] Documentation update

### 🤖 New Model Backend

See [Add a New Model Backend](guide/new-backend.md) for the implementation guide.

**Checklist:**

- [ ] Function-based backend module in `skillopt/model/<name>_backend.py`
- [ ] Alias and default model in `skillopt/model/common.py`
- [ ] Optimizer/target whitelist entries in `skillopt/model/backend_config.py`
- [ ] Dispatch, token tracking, and setter forwarding in `skillopt/model/__init__.py`
- [ ] YAML/CLI wiring when the backend exposes structured config fields
- [ ] Focused routing, configuration, tool-call, and token-accounting tests
- [ ] `.env.example` and backend/configuration reference updates

### 📝 Documentation

Documentation is built with MkDocs Material:

```bash
pip install -e ".[docs]"
mkdocs serve  # Preview at http://localhost:8000
```

## Code Style

- Follow existing patterns in the codebase
- Use type hints for function signatures
- Keep docstrings concise

## Pull Request Process

1. Fork the repository
2. Create a feature branch: `git switch -c feature/my-benchmark`
3. Make your changes
4. Run focused tests, the full test suite, and `mkdocs build --strict` when docs change
5. Submit a PR with a clear description

## Code Review Guidelines

See the [code review checklist](review_guidelines.md) for common considerations
that may help reviewers and contributors. Apply the items relevant to the scope
and risk of each change.

## Third-party services

**Model endpoints.** Providers that work with the `openai_compatible` backend can
be listed on the [third-party endpoints page](guide/third-party-endpoints.md),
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

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
