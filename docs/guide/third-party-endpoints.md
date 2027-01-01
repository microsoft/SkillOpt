# Third-Party Model Endpoints

These hosted services offer an OpenAI-compatible Chat Completions API, which the
built-in
[`openai_compatible` backend](new-backend.md#built-in-the-generic-openai-compatible-backend)
can use without code changes.

!!! note "Listed for convenience, not as an endorsement"
    Some entries come from the providers themselves. We don't test these
    services or check their terms, prices, uptime, privacy or data handling.
    Read the provider's own terms before you send data, SkillOpt-Sleep
    transcripts in particular.

Use the same model ID for training and evaluation, and turn off any fallback to
another model. If a request is served by a different model, baseline and
candidate scores aren't comparable.

| Provider | `base_url` | Example model |
|---|---|---|
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-v4-pro` |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` |
| Together AI | `https://api.together.xyz/v1` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` |
| Novita AI | `https://api.novita.ai/openai/v1` | `zai-org/glm-5.2` |
| OrcaRouter | `https://api.orcarouter.ai/v1` | `openai/gpt-5.5` |
| Cheaper Inference | `https://api.cheaperinference.com/v1` | `gpt-5.4-mini` |
| Standard Compute | `https://api.stdcmpt.com/v1` | `deepseek/deepseek-v4-flash` |

Other services with this kind of API can be used the same way: set their base URL
and one of their model IDs.

**OrcaRouter:** IDs are namespaced by upstream provider, for example
`anthropic/claude-sonnet-4.6`.

**Cheaper Inference:** IDs aren't namespaced: use `gpt-5.4-mini`, not
`openai/gpt-5.4-mini`. [Docs](https://www.cheaperinference.com/docs)

**Standard Compute:** use an ID from `GET https://api.stdcmpt.com/v1/models`.
Don't use the `StandardCompute` router model: it can pick a different model for
each request. [Docs](https://docs.standardcompute.com)
