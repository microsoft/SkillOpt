# SkillOpt Meets AppWorld: Teaching Agents Everyday Apps, and Why the Training Loop Can Be Much Lighter

*We ran SkillOpt on AppWorld with open-weight Qwen models. Here is what worked, what didn't, and how we cut the training cost by three quarters.*

## TL;DR

- **Skills work on AppWorld.** A learned skill takes Qwen3.8-27B from 68.0% to 87.5% of test tasks solved. A small Qwen3.5-4B model goes from 24.1% to 39.8% when a bigger model writes its skill.
- **Much of the training loop's safety machinery didn't help here.** Checking every edit before accepting it, the slow update and picking the "best" skill by validation score did not pay off. Accepting every edit did just as well, often better.
- **So we made the loop lighter.** We use half the steps, drop the slow update and the per-edit check, and validate only twice. That cuts training work by about 76–79%, and the test score stays within noise of the full loop: 85.5% vs 87.5%, a gap that is not statistically significant.
- **Turning on thinking for both models gives the best result: 92.3%.** The gain comes from the model that does the tasks, not the one that writes the skill.
- **The light loop needs a smart optimizer.** When a 4B model wrote its own skill with no checks, one bad rule slipped in and the score crashed.

Every number in this post comes from the full AppWorld test set: 585 tasks, each skill tested once.

## What is SkillOpt?

Most ways of improving an agent change the model's weights. [SkillOpt](https://arxiv.org/abs/2605.23904) leaves the model alone and improves a text file instead.

That file is the **skill**: a document of tips and rules that gets pasted into the agent's system prompt. Think of it as the notes a new employee builds up in their first weeks: "the expense tool only shows 5 items per page, so always click Next", "never reply to the customer when the ticket only asks you to close it".

Two models take part:

- The **executor** does the actual tasks, reading the skill as it goes.
- The **optimizer** reads the executor's attempts afterwards, works out what went wrong, and edits the skill.

Repeat this a few times, and the skill turns into a useful playbook.

The SkillOpt team recently published an [expanded ablation report](https://microsoft.github.io/SkillOpt/blog/gating-reflection-safe-updates/). It tests the loop's moving parts on SearchQA, LiveMathematicianBench and SpreadsheetBench, with GPT-5.x models as executors and GPT-5.5 as the optimizer. Two of its takeaways set up this post:
- the validation gate is mainly "a stability control";
- skipping it ("Accept Every Edit") is not a safe default for production.

We wanted to see how all of this plays out on a harder, more realistic benchmark, with open-weight models, and whether every part of the loop is really needed.

## Why AppWorld?

[AppWorld](https://appworld.dev/) (Trivedi et al., ACL 2024) is a simulated digital life:
- **The apps:** 9 everyday apps (Spotify, Venmo, Gmail, Amazon, Splitwise, SimpleNote, Todoist, Phone and a file system), with 457 APIs between them.
- **The people:** about 100 made-up users, each with their own songs, payments, notes, contacts and files.

The agent acts on behalf of one user, called the *supervisor*. It doesn't click buttons. It writes Python that calls the app APIs, runs it, reads the output, and keeps going until it says it is done.

### Real tasks

AppWorld's authors publish only a few task instructions in the open (the rest of the data ships encrypted), so all of our examples come from those public sources.

**A simple one.** This task is the worked example that ships with AppWorld's own agent prompt:

> *How many playlists do I have in my Spotify playlist library?*

Easy, right? This is roughly how the official example solves it:

```python
# 1. Find the password: the supervisor app stores all account passwords
passwords = apis.supervisor.show_account_passwords()

# 2. Log in to Spotify
token = apis.spotify.login(username=email, password=spotify_password)["access_token"]

# 3. Page through the library. show_playlist_library returns only 5 playlists per page by default!
page_index, playlists = 0, []
while True:
    page = apis.spotify.show_playlist_library(access_token=token, page_index=page_index)
    if not page:
        break
    playlists.extend(page)
    page_index += 1

# 4. Hand in the answer
apis.supervisor.complete_task(answer=len(playlists))   # 23 in the example
```

The trap is in step 3. The playlist API returns 5 results per page by default, and the user has 23 playlists. An agent that calls it once confidently answers "5" and fails.

**A realistic one.** This task is shown in the AppWorld paper (Appendix J):

> *Start playing a playlist on Spotify that has enough songs for my workout today. I do not want to have to change the playlist in the middle of my workout. The workout plan is in Simple Note.*

To solve it, the agent has to:
1. log in to SimpleNote and find the workout plan;
2. work out what "today" is in the simulated world, and how long today's workout takes;
3. log in to Spotify and go through *all* the user's playlists;
4. add up song durations, pick a playlist that is long enough, and start playing it;
5. finish without handing in an answer, because nobody asked a question.

The paper also mentions question tasks such as *"How much have I spent on Venmo this month?"* Those need the opposite ending: exactly one value, and nothing else.

### How AppWorld grades

AppWorld doesn't ask an LLM whether the agent did well. Each task comes with unit tests that inspect the apps' databases at the end. For the workout task, the published tests include:

- *"assert music_player in the end state is in the playing state."*
- *"assert the music_player's queue_songs' total duration in the end state is >= data.private.workout_duration_mins."*
- *"assert answers match."*

A task counts as solved only if **every** test passes. The tests also catch "collateral damage": if you were asked to delete two files and you deleted three, you fail, even though the two files are gone. We report the share of tasks solved this way (AppWorld calls it *task goal completion*).

### Why it's a great testbed for skills

- **It's the kind of work real assistants do.** Payments, music, notes, files, contacts. This is very different from the QA, math and spreadsheet tasks in the original report.
- **Small slips sink whole tasks.** Here are some typical ones:
  - reading only the first page;
  - using today's real date instead of the simulated one;
  - rounding too early;
  - answering "You have 23 playlists" instead of "23";
  - handing in an answer on a task that only asked you to *do* something.

  None of these need a smarter model. They need know-how, and know-how is exactly what a skill document can hold.
- **Failures come with explanations.** When a task fails, AppWorld lists which tests failed, in plain English (like the ones above). That gives the optimizer something concrete to learn from. Only training tasks give this feedback. Validation tasks give only a score, and test tasks are never seen during training.
- **The test set checks generalization.** We use AppWorld's released splits:
  - 90 training tasks;
  - 57 dev tasks, which we use for validation;
  - 585 test tasks: 168 "normal" ones and 417 "challenge" ones.

  The challenge set is built from tasks that need Amazon or Gmail, two apps that never appear in training. A skill only does well there if it learned general habits, not app-specific tricks.
- **There's room to improve.** Out of the box, Qwen3.8-27B solves 68.0% of the test set and Qwen3.5-4B about 25%.

One note: our setup adapts AppWorld's official `react_code` agent (a native code-execution tool, its example, at most 50 code runs per task) and adds the skill to the system prompt. Our scores therefore can't be compared with the public leaderboard, but every number here uses the same setup.

## What a learned skill looks like

Training starts with an almost empty skill, just the line `# AppWorld Skill`. After training, it is a playbook of about 9,000 characters. Here are some lines from our best skill, copied as is (just shortened). Notice how many of them match the traps above.

The pagination trap, solved with a template the executor can copy:

```
## Pagination and Server-Side Filters

All list endpoints should be treated as paginated. Use `page_limit=20` and
continue until an empty or short page is returned.

    items = []
    page_index = 0
    while True:
        page = apis.<app>.<list_api>(access_token=token, page_index=page_index, page_limit=20)
        if not page:
            break
        items.extend(page)
        if len(page) < 20:
            break
        page_index += 1
```

The date trap:

```
- Convert relative date phrases to explicit YYYY-MM-DD boundaries before filtering:
  'yesterday' is the previous calendar day, 'last N days including today' is
  current_date - (N - 1) days through current_date ...
```

The collateral-damage trap:

```
- For answer-only or read-only tasks, make no mutations in any app: do not create
  temporary copies, exports, zips, notes, playlists, or files to aid computation ...
- For 'keep only' cleanup tasks, compute the keep set as the union of all stated
  criteria, remove exactly its complement, and verify by re-fetching ...
```

The answer trap:

```
- Pass `answer=` only when the task explicitly asks a question or requests
  information to be reported.
- For action-only tasks (send/reply with a message, create/update/delete, export,
  make payment requests, like/comment, etc.), call apis.supervisor.complete_task()
  with no answer, even if you can summarize what was done.
```

None of these rules mention a particular task. They are general habits pulled from many failed attempts, which is why they still help on Amazon and Gmail tasks that training never touched.

## How the training loop works, with examples

This is the vocabulary we use in the rest of the post.

### Step and epoch

A **step** is one round of "try, review, edit":
1. The executor attempts a batch of up to 40 training tasks with the current skill.
2. The optimizer reads the failures and proposes a change to the skill.

With 90 training tasks, one pass through all of them, an **epoch**, takes 3 steps (40 + 40 + 10). The full loop runs 4 epochs, so 12 steps.

### Edit (candidate skill)

The optimizer doesn't rewrite the whole skill each step. It proposes small **edits**: add this line, change that rule. The skill with the edits applied is the **candidate**.

*Example.* In one step, several counting tasks fail because the executor only read the first page. The optimizer proposes: *"Treat all list endpoints as paginated; loop until a short page is returned."* The candidate skill is the current skill plus that line.

### Gate

The **gate** decides whether a candidate replaces the current skill. It runs the executor on the 57 dev tasks with the candidate, and keeps the candidate only if it solves **more** dev tasks than the current skill. A tie means rejected.

*Example.* The current skill solves 52 of 57 dev tasks. The candidate adds the pagination rule, and now 54 are solved, so it's accepted. Next step, a new candidate solves 53, so it's rejected and the skill stays as it was.

It sounds safe, but there's a catch. In one of our runs, the skill reached **56 of 57** at step 3. From then on, only a perfect 57/57 could get through the gate, so every later edit was thrown away. The skill sat frozen for nine steps, and that run ended up the weakest of its table (75.7%).

### Accept Every Edit

**Accept Every Edit** turns the gate off. Every candidate becomes the new current skill. Dev is still measured each step, but only to record scores, not to block anything.

*Example.* The candidate solves 53 dev tasks while the current skill solved 54. With the gate, the edit is thrown away. With Accept Every Edit, it's kept anyway, on the bet that it's a real improvement and the dev drop is just noise, or that a later step will fix it.

### Best vs Last

At the end of training, you have to pick which skill to ship:

- **Best** is the skill with the highest dev score seen during training.
- **Last** is simply the final skill.

With the gate on, the two are usually the same. With Accept Every Edit, they can be very different.

*Example.* In our Qwen3.8-27B Accept Every Edit run, the dev score happened to peak at step 1, so "Best" was a skill with just one round of learning. "Last" was the skill after all 12 steps. On the test set, Last did better: 87.5% vs 86.7%.

### Slow update

Regular steps make small, local fixes, one batch at a time. The **slow update** is a look back at the end of each epoch, starting from the second. The executor runs both last epoch's skill and this epoch's skill on the same set of tasks. The optimizer then sorts those tasks into four groups:
- improved;
- got worse;
- still failing;
- still passing.

From that, it writes higher-level guidance into the skill. The point is to stop the skill from "forgetting" what it learned earlier.

*Example.* Last epoch, the skill solved a batch of date-filtering tasks. This epoch, an edit about time zones quietly broke some of them. The regular steps never saw both versions side by side, so they missed it. The slow update sees "these tasks got worse" and adds guidance to restore the old behavior.

The slow update has its own settings. **Gated** means its guidance must also pass the dev gate. **Force-accept** means it's always written in.

### Meta skill

The **meta skill** is a note the optimizer keeps for itself, not for the executor. At the end of each epoch it writes down high-level strategy, something like "edits about answer formats keep helping" or "rules that name a specific song don't generalize", and it reads that note when reviewing failures in later steps.

### The four variants we compared

```markdown
| Variant            | Check each edit on dev? | End-of-epoch slow update       |
|--------------------|-------------------------|--------------------------------|
| Gated              | yes                     | must also pass the check       |
| Force-accept       | yes                     | always written in              |
| Slow update off    | yes                     | none                           |
| Accept Every Edit  | no                      | always written in              |
```

## Setup

- **Models:**
  - Qwen3.8-27B (FP8) with thinking off;
  - Qwen3.5-4B with thinking on.
- **Three pairings** (executor / optimizer):
  - 27B / 27B;
  - 4B / 4B;
  - 4B / 27B, a small model coached by a bigger one.
- **Training:** 4 epochs × 3 steps = 12 steps on the 90 training tasks. The 57 dev tasks drive the gate and the choice of Best.
- **Sampling:** temperature 0.7, up to 16,384 tokens per executor call and 32,768 per optimizer call. Everything else is left at server defaults.
- **Reading the tables:** "(step N)" is the step that produced the Best skill. "= Best" means Best and Last are the same file, tested once.

## Main results

### Qwen3.8-27B executor, Qwen3.8-27B optimizer

No skill: **68.0% (398/585)**

```markdown
| Variant            | Best skill (step)          | Last skill         |
|--------------------|----------------------------|--------------------|
| Gated              | 84.6% (495/585) (step 8)   | = Best             |
| Force-accept       | 86.7% (507/585) (step 10)  | 86.3% (505/585)    |
| Slow update off    | 75.7% (443/585) (step 3)   | = Best             |
| Accept Every Edit  | 86.7% (507/585) (step 1)   | 87.5% (512/585)    |
```

### Qwen3.5-4B executor, Qwen3.5-4B optimizer

No skill: **24.1% (141/585)**

```markdown
| Variant            | Best skill (step)          | Last skill         |
|--------------------|----------------------------|--------------------|
| Gated              | 30.9% (181/585) (step 6)   | = Best             |
| Force-accept       | 29.2% (171/585) (step 1)   | 33.2% (194/585)    |
| Slow update off    | 29.7% (174/585) (step 8)   | = Best             |
| Accept Every Edit  | 34.5% (202/585) (step 9)   | 35.0% (205/585)    |
```

### Qwen3.5-4B executor, Qwen3.8-27B optimizer

No skill: **24.1% (141/585)**

```markdown
| Variant            | Best skill (step)          | Last skill         |
|--------------------|----------------------------|--------------------|
| Gated              | 25.8% (151/585) (step 9)   | = Best             |
| Force-accept       | 35.6% (208/585) (step 6)   | 35.0% (205/585)    |
| Slow update off    | 39.8% (233/585) (step 9)   | = Best             |
| Accept Every Edit  | 37.4% (219/585) (step 12)  | 36.1% (211/585)    |
```

### What we learned

**1. Skills help at both sizes.** Every trained skill beats No skill:
- the 27B model gains up to 19.5 points;
- the 4B model gains up to 10.9 points with its own optimizer, and up to 15.7 with the 27B one.

A text file of a few thousand characters turns a model that solves a quarter of the tasks into one that solves 35–40%.

**2. Who writes the skill matters more than how the loop is set up.** The same 4B executor does better when Qwen3.8-27B writes its skill: three of the four variants end higher, and the best result is 39.8% vs 35.0%. You can see the difference in the skills themselves:
- The skill the 4B optimizer wrote for itself (in the light loop below) opens with four separate sections about answer formats, some of them wrong, and repeats its login advice three times.
- The 27B optimizer's skills read like the tidy playbook quoted above.

**3. On AppWorld, the gate mostly gets in the way.** Accept Every Edit is at or near the top in all three tables. The worst cells are gated runs that stopped learning early:
- the frozen 56/57 run described above (75.7%);
- the 4B / 27B "Gated" run, which barely moved from where it started (25.8%).

The root cause is that dev is too easy. With the 27B executor, most candidates solve 89–98% of the 57 dev tasks, so the gate's decision comes down to one or two tasks. That's as much luck as signal, and good edits get thrown away when one dev task happens to flip the wrong way.

**4. The slow update doesn't consistently help.** Turning it off is the worst option for 27B / 27B, the best for 4B / 27B, and about the same as the others for 4B / 4B. With one run per cell, we can't tell its effect apart from run-to-run noise.

**5. "Best on dev" isn't better than "Last".** In the Accept Every Edit column:
- Last beats Best for the 27B pair and for the 4B / 4B pair;
- for 4B / 27B, Last is 1.3 points lower.

A 57-task dev set is too small, and too easy, to rank skills reliably.

**How this fits with the original report.** We agree that the gate is a safety tool, not a way to score higher. On AppWorld, with a reasonably strong optimizer, that safety was rarely needed, and it cost real compute and sometimes froze learning.

## Making the loop lighter

### Where the time goes

In a full 12-step run:
- each step checks the candidate on all 57 dev tasks;
- each epoch also ends with a slow update, which needs its own runs and checks.

Per-step validation took about 45% of the wall-clock time, and the slow update about 18%.

The results above suggest we can drop most of it:
- Accept Every Edit did as well as gating, so we don't need the per-step check.
- "Best on dev" wasn't better than "Last", so we don't need per-step validation to pick a winner either.
- The slow update didn't consistently help.

### What we changed

Starting from Accept Every Edit, the **Simplified** loop:

1. **Trains half as long:** 2 epochs (6 steps) instead of 4 (12). We tested the step-6 skill from a 12-step 4B / 27B run on all 585 tasks. It scored 38.3% (224/585), against 36.1% (211/585) for the step-12 skill, so the extra six steps added nothing.
2. **Drops the slow update and the meta skill.**
3. **Drops the per-step check:** every edit is accepted.
4. **Validates only at the end of each epoch** (steps 3 and 6), as a health check rather than a gate.
5. **Ships the Last skill.** In the same step-6 test, the skill with the best dev score scored 2.4 points *lower* on test than the last one: 35.9% (210/585) vs 38.3% (224/585).

Side by side, for one run:

```markdown
| Per run                         | Full loop (Accept Every Edit)        | Simplified                  |
|---------------------------------|--------------------------------------|-----------------------------|
| Training steps                  | 12 (4 epochs x 3)                    | 6 (2 epochs x 3)            |
| Dev checks (57 tasks each)      | 13 + slow-update checks              | 3 (start, step 3, step 6)   |
| Slow update / meta skill        | every epoch                          | none                        |
| Skill shipped                   | Best or Last                         | Last                        |
```

It is all controlled by config switches. The new one, `evaluation.selection_epoch_end_only`, runs validation only at the end of each epoch.

### How much it saves

For Qwen3.8-27B / Qwen3.8-27B with thinking off:

```markdown
| Metric                                         | Accept Every Edit (12 steps) | Simplified (6 steps) | Change |
|------------------------------------------------|------------------------------|----------------------|--------|
| Agent episodes in training (train + dev runs)  | 1,449                        | 351                  | -76%   |
| Executor prompt tokens in training             | 196.9M                       | 40.4M                | -79%   |
| Test success rate (Last skill)                 | 87.5% (512/585)              | 85.5% (500/585)      | -2.0   |
```

The 351 episodes are 180 training attempts (two passes over the 90 tasks) plus three dev checks of 57 tasks each.

### Results

```markdown
| Executor / optimizer (thinking)   | No skill          | Simplified (Last)  | Accept Every Edit (Last, 12 steps) |
|-----------------------------------|-------------------|--------------------|------------------------------------|
| Qwen3.8-27B off / Qwen3.8-27B off | 68.0% (398/585)   | 85.5% (500/585)    | 87.5% (512/585)                    |
| Qwen3.8-27B off / Qwen3.8-27B on  | 68.0% (398/585)   | 86.5% (506/585)    | -                                  |
| Qwen3.8-27B on  / Qwen3.8-27B on  | 77.4% (453/585)   | 92.3% (540/585)    | -                                  |
| Qwen3.5-4B on   / Qwen3.8-27B off | 25.0% (146/585)   | 34.5% (202/585)    | 36.1% (211/585)                    |
| Qwen3.5-4B on   / Qwen3.5-4B on   | 25.0% (146/585)   | 9.2% (54/585)      | 35.0% (205/585)                    |
```

To check whether a difference is real, we compare two skills task by task, count the tasks only one of them solves, and run a sign test.

**With a strong optimizer, the light loop keeps nearly all of the gain for about a quarter of the cost.**
- **27B / 27B:** 2.0 points below the full loop. The full loop solves 39 tasks the light one misses, and the light one solves 27 the full loop misses. That gap could easily be noise (p = 0.18). Compared with No skill, the light skill solves 129 extra tasks and loses 27.
- **4B / 27B:** 1.5 points below the full loop (p = 0.53), and still 9.5 points above No skill.

**Thinking helps the executor, not the optimizer.**
- Turning on thinking for the optimizer alone moved the 27B result from 85.5% to 86.5%, which is noise.
- Turning it on for the executor too gave 92.3%, our best result:
  - 14.9 points above No skill with the same thinking executor (77.4%);
  - 4.8 points above the full 12-step loop with thinking off, a difference that is clearly real (p = 2e-4).

The reason is that the hard part is doing the task: long chains of API calls where one slip fails everything. That's where extra reasoning pays.

### When the light loop breaks: one bad rule, no safety net

Remember the answer trap: if a task only asks you to *do* something, you must not hand in an answer. Both optimizers got this wrong at some point. Only one recovered.

**The 27B optimizer fixed its own mistake.** After the first epoch of its light-loop run, the skill said:

```
- Action-Only Tasks: For tasks that require performing an action (e.g., "Remove songs",
  "Follow artists", "Delete messages"), the `answer` must be a concise summary of the
  action taken.
```

That's exactly backwards, and the dev score dropped to 44%. The next step brought new failures with the message "assert answers match", and the optimizer flipped the rule to "Default to `None`" for action tasks. By step 6 dev was back at 93%. The final skill says it plainly: *"For action-only tasks ... call complete_task() with no answer, even if you can summarize what was done."*

**The 4B optimizer never noticed.** When Qwen3.5-4B wrote its own skill, the final version still said:

```
5. Confirmation tasks: Use specific phrases based on task requirements
   - For file exports: answer="Created file at /path/to/file with X records"
   - For deletions: answer="Successfully deleted X item(s)"
   - For follow actions: answer="Successfully followed X artists"
```

With this rule, every action the executor carries out correctly still fails at the last line. The dev score was already below the starting skill's at step 3, but with no gate nothing stopped it. The run ended at 9.2%, far below No skill (25.0%).

This matches the original report's warning: in their no-gate stress test, a small model collapsed over a few rounds while the default gate kept it steady. The light loop relies on the optimizer catching its own mistakes. If it can't, keep the gate.

## Takeaways

- **AppWorld is a great testbed for skills.** It's realistic, tasks are long, grading is strict, and failures come with explanations. Learned skills help a lot, even on apps that training never touched.
- **A good skill is a practical playbook:** paginate, pin down dates, don't touch what you weren't asked to touch, and answer exactly what was asked.
- **Much of the full loop is insurance.** With a capable optimizer, the per-edit gate, the slow update and best-on-dev selection added cost and sometimes froze learning. Six steps, no gate and two health checks kept the score within noise for about a quarter of the compute.
- **Watch out for an easy validation set.** When almost every candidate scores 90% or more, a strict gate is basically a coin flip. Use a bigger or harder validation set, or don't gate every step.
- **Match the loop to the optimizer.** A strong optimizer can run the light loop. A weak one needs the gate.
- **Spend thinking where the work is.** Executor thinking gave the biggest single boost; optimizer thinking gave none.
- **Test on the full test set.** Score gaps of a few points are common, and testing the same 4B skill twice can move it by about 2 points. At one point, a smaller test subset made the light loop look better than the full one. The full 585 tasks said otherwise.

## Try it yourself

AppWorld support, the four loop variants and the light-loop configs are in [SkillOpt pull request #471](https://github.com/microsoft/SkillOpt/pull/471):
- `configs/appworld/qwen38_nothink_{gated,force,noslow,accept_all}.yaml` for the four variants;
- `configs/appworld/*_simplify.yaml` for the light loop (train with `train.num_epochs=2`).

Detailed tables and run notes are in `docs/guide/appworld-results.md`.

A few caveats:
- Each number comes from a single training run and a single test run.
- The three main tables were made with an earlier version of our AppWorld setup. When we re-tested the No-skill baseline and two of those skills with the current code, no score moved by more than 2 points.
- The light-loop runs use the current code. Their 4B No-skill baseline comes from the current-code re-test (25.0%).

## References

1. Executive Strategy for Self-Evolving Agent Skills (SkillOpt). arXiv:2605.23904.
2. Ziwei Zhou, Ziyang Gong, Yifan Yang. *Expanded SkillOpt Ablations, Skill-Aware Reflection, and SkillOpt-Sleep.* SkillOpt blog, July 2026. https://microsoft.github.io/SkillOpt/blog/gating-reflection-safe-updates/
3. Harsh Trivedi et al. *AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents.* ACL 2024. arXiv:2407.18901. The task examples in this post come from its Appendix J and Section 3, and from the example in AppWorld's open-source `react_code` agent prompt.

## Appendix: model call settings

```markdown
| Field                              | Qwen3.8-27B (thinking off)    | Qwen3.5-4B (thinking on)      |
|------------------------------------|-------------------------------|-------------------------------|
| enable_thinking                    | false                         | true                          |
| temperature                        | 0.7                           | 0.7                           |
| max_tokens per executor call       | 16,384                        | 16,384                        |
| max_tokens per optimizer call      | 32,768                        | 32,768                        |
| tools                              | executor only (execute_code)  | executor only (execute_code)  |
| request timeout                    | 1,800 s                       | 1,800 s                       |
| top_p / top_k / min_p, penalties   | server default                | server default                |
```
