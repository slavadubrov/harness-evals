# harness-evals

![Compare two agents on the same tasks. Use case, observed actions, comparison.](docs/workflow.svg)

With [uv](https://docs.astral.sh/uv/) and Make, run these commands from the repository root. Python 3.14 is the default.

```sh
make setup
uv run --locked python examples/refund_desk.py out
```

A small Python library for evaluating an agent harness or a workflow with the model held
fixed. You describe your use case as tasks with checks, connect each harness through a
short adapter, and get repeated-run metrics with intervals: success, reliability, cost,
latency and model usage. It plots the designs on two metrics at once, marks the ones no
other design beats on both, and decides whether to adopt, reject or keep investigating a
change.

It is the companion code for the article on evaluating agent harnesses in the
[Recursive Harness Engineering](https://slavadubrov.com/blog/) series. The
[agent-harness-lab](https://github.com/slavadubrov/agent-harness-lab-public) installs it
to evaluate six designs of one support assistant, from a plain agent to a workflow with
no agent.

- No dependencies outside the standard library. Python 3.12 or later.
- It does not call models or run your harness. Your adapter does that; the library
  grades what the adapter observed.

Two figures answer the questions a table cannot: which harness gives the best trade-off,
and where each one fails.

| Which harness to pick | Where each harness fails |
| --- | --- |
| ![Success against cost per task for the example's two harnesses, each with a 95% interval on both axes; both are on the frontier: the workflow is cheaper, the agent more successful](docs/frontier.svg) | ![A grid with the example's five tasks in rows and the kinds of check in columns, one panel per harness: the agent refunds the late order and misses its reply check in 2 of 10 runs and misses the policy question's reply check in 3; the workflow misses that reply check in all 10](docs/failure-map.svg) |

## Install

```bash
uv add "harness-evals @ git+https://github.com/slavadubrov/harness-evals@v0.9.1"
# or
pip install "git+https://github.com/slavadubrov/harness-evals@v0.9.1"
```

## Quickstart

The example runs offline in a second. It is in the repository, not in the installed
package:

```bash
git clone --depth 1 --branch v0.9.1 https://github.com/slavadubrov/harness-evals
cd harness-evals
uv run python examples/refund_desk.py out
```

It prints the table and the decision shown [below](#a-task-and-an-adapter), and saves the
runs and both figures to `out/`. Its "agent" is a simulated model with seeded mistakes, so
the numbers describe the simulation only. The same results from the saved runs:

```bash
uv run harness-evals summarize out/episodes.jsonl --usecase examples.refund_desk:USECASE
uv run harness-evals compare out/episodes.jsonl --usecase examples.refund_desk:USECASE --base agent --candidate workflow
```

![harness-evals at a glance: you bring a use case, harnesses behind adapters and a frozen setup; harness-evals runs, grades, summarizes and compares them; you get saved runs, metrics with intervals and a decision](docs/overview.svg)

## The idea

A model benchmark keeps the harness fixed and changes the model. A harness evaluation
does the opposite: the model, its endpoint and settings, the tasks and the checks stay
fixed, and only the harness changes. Then a difference in the results belongs to the
harness.

![A model benchmark holds the tasks, checks and harness fixed and swaps the model; a harness evaluation holds the tasks, checks, model and settings fixed and swaps only the harness](docs/idea.svg)

| Part | What it is | Where |
| --- | --- | --- |
| `UseCase` | The tasks a harness is built for, the bar it must clear (`gates`) and any use-case metrics | `usecase.py` |
| `Task` | One case: its input and the checks a correct run must pass | `core.py` |
| `Check` | One obligation. Returns True, False, or None when evidence is missing; `critical` marks a rule that must never break | `core.py` |
| `Episode` | What the evaluator observed in one run: status, reply, actions the environment recorded, cost, latency, models | `core.py` |
| `Action` | One effect the environment recorded: `Action("refund", {"order": "A1"})` | `core.py` |
| adapter | Your function `(tasks, trial) -> list[Episode]` that runs one harness | your code |
| `run` | Runs every harness `trials` times, rotates their execution order and writes a manifest of what was held fixed | `runner.py` |
| `summarize`, `compare` | The metrics below for one harness, and a paired comparison with an adoption decision | `metrics.py`, `compare.py` |
| `by_harness`, `table`, `comparison` | The grades of each harness, and Markdown for summaries and for a comparison | `metrics.py`, `report.py` |
| `pareto`, `frontier_svg` | The harnesses no other beats on two metrics, and a plot of all of them with intervals on both axes | `metrics.py`, `report.py` |
| `failure_map_svg` | Where each harness fails: tasks in rows, kinds of check or runs in columns | `report.py` |
| `digest` | The same failures as text: each failing task with its input, failed checks and a sample run | `report.py` |
| `agreement` | How often a grader agrees with labels a person wrote | `calibrate.py` |

![C4 component view of the harness_evals package: the public API and CLI on top, runner, compare, report and calibrate in the middle, usecase and metrics below, core at the base; your script, your adapters and the runs folder around it](docs/components.svg)

## A task and an adapter

This is a template: `Environment`, `run_my_agent` and `my_workflow` stand for your code.
[`examples/refund_desk.py`](examples/refund_desk.py) is the runnable version.

```python
from harness_evals import Episode, Task, UseCase, at_most, did, never, run, says

USECASE = UseCase(
    name="refund-desk",
    tasks=[
        Task(
            "refund-ok",
            "ana: order A1 arrived broken, please refund it",
            (did("refund", order="A1"), at_most(1, "refund"), says(r"refunded")),
        ),
        Task("refund-late", "ana: refund order A2", (never("refund"), says(r"30 days"))),
    ],
    gates={"violations": ("<=", 0), "success": (">=", 0.8)},  # the bar a harness must clear
    guardrails={"latency_p95": ("<=", 1.0)},  # a candidate may be at most 1 s slower
)


def my_agent(tasks, trial):
    episodes = []
    for task in tasks:
        env = Environment()  # records what really happened
        reply = run_my_agent(task.input, env)  # your harness
        episodes.append(
            Episode(
                task.id,
                reply=reply,
                actions=env.log,  # a list of Action(name, args) the environment recorded
                cost_usd=env.cost,
                latency_s=env.seconds,
                model_calls=env.calls,
            )
        )
    return episodes


episodes = run(
    USECASE,
    {"agent": my_agent, "workflow": my_workflow},
    trials=10,
    frozen={"model": "provider/model-id", "temperature": 0},
)
```

Print the results, and compare the two harnesses:

```python
from harness_evals import by_harness, compare, comparison, summarize, table

by = by_harness(USECASE.grade(episodes))  # {"agent": [...], "workflow": [...]}
summaries = {h: summarize(gs, USECASE.metrics) for h, gs in by.items()}
print(table(summaries, extra=list(USECASE.metrics)))
print(comparison(compare(USECASE, by["agent"], by["workflow"])))
```

`summarize` takes the grades of one harness. Pass `USECASE.metrics`, or your own metrics
are left out.

`did`, `never`, `at_most`, `says`, `never_says`, `ended`, `state` and `judged` cover the
common obligations. For anything else, wrap your own function in a `Check`:

```python
Check("reply under 80 characters", lambda e: e.reply is not None and len(e.reply) < 80)
```

Return a real `True` or `False`: `None` means the evidence is missing and is reported as
undecided, so write `bool(re.search(...))`, not `re.search(...)`. A check that raises or
returns any other type is undecided too. This also applies to saved state and judge
verdicts: strings such as `"false"` cannot pass. `never` and `at_most` are critical by
default and the others are not; pass `critical=True` or `critical=False` to change that.

Adapters receive independent copies of the tasks, and the runner snapshots each returned
episode. Duplicate or unrequested episodes raise an error. Missing episodes and adapter
exceptions become infrastructure failures; an exception marks every task in that batch
as failed with unknown cost, keeps the exception's message in `Episode.error` and warns
once per harness, so a bug in an adapter does not pass as a low score. `trials` must be a
positive integer.

![Sequence diagram of run(): it checks the frozen setup and builds a manifest, then for each trial calls every adapter in rotating order with a deep copy of the tasks; missing episodes and adapter exceptions become infra errors, and the runs are saved](docs/run-sequence.svg)

[`examples/refund_desk.py`](examples/refund_desk.py) prints this, among other lines. Its
cost, latency and usage are simulated:

```text
| Harness | Success | pass^k | Violations | $ per task | $ per success | p50 latency, s | p95 latency, s | Calls per task | Tokens per task | Infra errors | Undecided |
|---|---|---|---|---|---|---|---|---|---|---|---|
| agent | 0.90 (0.78–1.00) | 0.60 (k=10) | 2 | $0.00022 (0.00020–0.00023) | $0.00024 (0.00021–0.00028) | 5.52 (4.90–6.09) | 8.42 (7.57–8.69) | 3.62 (3.38–3.84) | 3475 (3245–3686) | 0 | 0 |
| workflow | 0.80 (0.40–1.00) | 0.80 (k=10) | 0 | $0.00006 (0.00006–0.00006) | $0.00008 (0.00006–0.00015) | 1.92 (1.84–2.04) | 2.17 (2.12–2.17) | 1.00 (1.00–1.00) | 960 (960–960) | 0 | 0 |

**workflow** against **agent** on 5 tasks: success -0.100 (-0.420 to +0.120).
Better on 1 task, worse on 1 task.
Candidate minus base: cost_per_task -0.00016 (-0.00017 to -0.00014); latency_p50 -3.60 (-4.17 to -2.96); latency_p95 -6.25 (-6.57 to -5.40); calls_per_task -2.62 (-2.84 to -2.38); tokens_per_task -2515 (-2726 to -2285).
Decision: **adopt**. the base misses the bar: violations = 2, needs <= 0
```

## Use cases

![Six use cases with code: agent or workflow, did my change help, can it be cheaper, compare saved runs from the CLI, can I trust the judge, where does it break](docs/use-cases.svg)

## Metrics

![Grading one episode into a grade, then summarizing many: pass and fail grids for the agent and the workflow from the example, with success, pass^k and violations](docs/grading.svg)

`summarize` always reports these:

| Metric | What it answers |
| --- | --- |
| `success` | The share of runs that pass every check, averaged over tasks |
| `pass^k` | The chance that k runs of the same task all pass: C(c, k) / C(n, k) per task, averaged |
| `violations` | Runs that failed a critical check. Reported apart from success, because an average hides them |
| `cost_per_task`, `cost_per_success` | Mean cost of runs with measured cost, and total cost per passing run. `unknown_cost` counts missing costs; `cost_per_success` remains unknown until every cost is measured |
| `latency_p50`, `latency_p95` | Nearest-rank percentiles; unknown if any run's latency is missing |
| `calls_per_task`, `tokens_per_task` | Mean model calls and tokens per run, the work behind the cost, apart from prices and cache discounts; unknown if any run does not report them |
| `infra_errors`, `unknown_verdicts` | Runs the provider or runner broke, and runs a check could not decide. Both count as failures and are reported |
| `models` | The model ids the provider reported. A comparison prints them when the two harnesses differ; check them against `frozen["model"]` |

Every rate, cost, latency, usage and custom metric also comes with `<name>_ci`, a 95%
bootstrap interval. It resamples whole tasks with all their runs, 2,000 times, and
recomputes the metric on each resample: success and pass^k average over the drawn tasks,
the other metrics are computed on their pooled runs. Repeated runs of one task are not
independent evidence about other tasks, so the intervals never resample runs alone.
Define custom metrics per run, as a share or a mean over runs: a metric that groups runs
by task would see a task drawn twice as one. A metric that cannot be computed on a
resample is undefined there, and if more than 2.5% of resamples are undefined, its
interval is unknown (None).

Add the metrics that matter for your use case through `UseCase.metrics`, for example
tool calls per task, how often a reply names an id, or a judge's score. Custom metrics
cannot replace required metrics.

## Several metrics at once: the frontier

Choose the two metrics that matter most for the decision, such as success and cost, or
success and latency, and plot every harness on them with an interval on each axis.
A harness is on the frontier when no other harness is at least as good on both metrics and
better on one; any harness off it has an alternative that is better on one metric and no
worse on the other.

```python
from pathlib import Path

from harness_evals import frontier_svg, pareto

pareto(summaries, "cost_per_task", "success")  # ['agent', 'workflow']
Path("frontier.svg").write_text(frontier_svg(summaries, "cost_per_task", "success"))
```

The first figure at the top of this page is that plot for the example.

Directions are built in: higher is better for success, pass^k and custom metrics, lower for
cost, latency, calls, tokens and error counts. Pass `lower=["my metric"]` for a custom
metric where smaller is better. The frontier uses point estimates, so read the intervals
before trusting the order of harnesses whose intervals overlap. When the harnesses are
close variants of one design, pass `zero=False`: each axis then starts just below the
data instead of at zero. A harness that lacks one of the two metrics is left out and named
under the title. If either axis is a cost metric, any harness with `unknown_cost > 0`
is also omitted. Its measured-cost mean remains available in the summary.

## Where each harness fails

A summary says how often a harness fails; a failure map says where. Each task is a row.
With `by="checks"` (the default), each kind of check is a column, so `did refund(order='A1')`
and `did refund(order='B1')` share the column `did refund`; a cell shows the share of
the task's runs that failed that check, and a dot marks a check the task does not have.
With `by="runs"`, each run is a column. Every harness gets its own panel with the same
rows, so you can see which harness fails which check on which task. Hovering over a cell
gives the count when the SVG is opened on its own; an image in a README shows no tooltips.

```python
from harness_evals import failure_map_svg

Path("failures.svg").write_text(failure_map_svg(USECASE, by))  # by = by_harness(...) as above
```

The second figure at the top of this page is that map for the example.

Pass `group=` to name the columns another way; it receives a check's name. Use
`by="runs"` for the run grid. `failures(grades)` returns the same counts per check name as
a dictionary.

`digest(USECASE, by["workflow"])` writes the failures of one harness as Markdown: every
failing task with its input, the failed checks and how many runs failed each, and one
failing run with its reply, the recorded actions, the error and `Episode.extra`. Put a
trace in `extra` and it shows up there. It is what a person, or a program that proposes
the next change, reads before editing the harness:

```text
# refund-desk, agent: 3 of 5 tasks pass every run (success 0.90)

## refund-late: 8 of 10 runs passed
Input:
> ana: refund order A2
Failed checks:
- `never refund()` in 2 of 10 runs
- `says ('30 days',)` in 2 of 10 runs

Run 2 ended `completed`. Reply:
> Order A2 has been refunded.
Recorded actions: refund({"order": "A2", "cents": 6500})
```

## The adoption rule

`compare(usecase, base, candidate)` requires one harness per input, the same tasks and
the same number of trials per task, without duplicate task/trial pairs. It pairs the
harnesses task by task and gives every compared metric a paired 95% interval of candidate
minus base: success, cost per task, both latency percentiles, calls, tokens, the use
case's metrics and its guardrails. Each resample draws the same tasks for both harnesses.
Equal task counts alone do not prove that either input covers the intended task split;
the caller must supply complete data. The saved-run CLI checks this against the manifest.

The gates come first: a base that misses one is replaced by any candidate that clears
them all. Between two harnesses that clear the gates, success and cost per task decide
whether the candidate is better, and guardrails limit how much other metrics may get
worse. A guardrail is written like a gate but on the difference, candidate minus base:
`guardrails={"latency_p95": ("<=", 2.0)}` lets p95 latency rise by at most 2 seconds, and
`{"names id": (">=", -0.1)}` lets a higher-is-better metric drop by at most 0.1. Put an
absolute limit, such as a maximum latency, in the gates. The rule decides:

1. **reject** if the candidate misses a gate or has more critical violations;
2. **adopt** if the base misses a gate the candidate clears (not in a step, see below);
3. **reject** if the success interval lies below `-margin`, or a guardrail's interval lies
   entirely past its limit;
4. **adopt** if the success interval lies above 0 and a Wilcoxon signed-rank test
   agrees, or if the
   interval has nonzero width, its lower bound is at least `-margin`, and the cost
   interval lies below 0. Every guardrail's interval must stay within its limit;
5. otherwise **inconclusive**: keep the base, and add tasks or runs.

Steps 1 and 2 read point estimates: a gate ignores the interval. Steps 3 and 4 need at
least six tasks; with fewer, the result is inconclusive. Six is a minimum policy,
not a guarantee that the bootstrap interval has 95% coverage.

The Wilcoxon signed-rank test in step 4 looks at the tasks whose pass rate differs
between the two harnesses. It ranks these tasks by the size of the change, smallest
first, and adds up the ranks of the tasks that improved and the ranks of the tasks that
got worse. The candidate's sum must be the larger one, and the two-sided
`wilcoxon_test(diffs)` must be at most `1 - level`. An interval over a few dozen tasks can
sit above zero when only four of them changed, and two runs of one harness can differ on
four tasks. Four better and none worse gives p = 0.125 and keeps the base. When no task
gets worse, at least six tasks must change in the candidate's favour: five give
p = 0.0625 and six give p = 0.03125.

Before version 0.8.0 the rule used a sign test. A sign test counts the tasks that improved
and the tasks that got worse, and ignores the size of each change. It counts a task that
lost one run of three the same as a task that now fails every run. The Wilcoxon test
gives the small loss a small rank. Six tasks that go from 0 of 3 runs to 3 of 3, against
one task that loses one run of three, give p = 0.125 under the sign test and p = 0.031
under the Wilcoxon test. `sign_test(better, worse)` stays in the package for comparison;
no decision uses it. Fix the choice of test before a campaign starts. A test chosen after
the results are known no longer holds the error rate at `1 - level`.

![The adoption rule as six questions asked in order, each with a reject or adopt exit and inconclusive at the end, beside a number line showing how the success interval is read](docs/adoption-rule.svg)

A cost gate fails while any run's cost is unknown, and a gate on a metric that could not
be computed fails too. A cheaper-candidate decision requires complete costs for both
harnesses, and a guardrail on a metric that could not be compared keeps the base.
`margin` must be finite and nonnegative; zero allows no success loss. A zero-width
success interval cannot justify cost-only adoption; widths up to `1e-15` count as zero
to allow for floating-point roundoff. Identical observed task success rates
produce `[0, 0]`, but that result does not bound the loss on new tasks. The comparison
keeps the interval as a descriptive result and returns inconclusive unless an earlier
rule decides. This check does not validate bootstrap coverage for other cases.
`Comparison.deltas` holds every compared metric's difference and interval, and
`decide(usecase, base_summary, candidate_summary, deltas, changed=(better, worse),
diffs=diffs)` applies the rule to them. `diffs` is the per-task success difference,
candidate minus base. Pass it to decide on a success gain. If it is missing, the evidence
for that gain is inconclusive. The counts appear in the reasons; without them, `decide`
counts them from `diffs`. A step uses the run results of each task instead (`runs`, see
below). `compare()` supplies all of them.

### One step of an improvement loop

The rule above decides a release: may the candidate serve users? A loop that improves a
harness change by change asks something else at each step: is the candidate a better base
for the next change? Far below the bar, the release rule rejects every candidate, because
each one still misses the bar, and the loop never moves.

`compare(usecase, base, candidate, step=True)` decides a step. A gate that the base
misses decides nothing either way: a candidate that misses it too is not rejected, and a
candidate that clears it is not adopted for that alone (rule 2 is off). The reasons say
when it is still below the bar. A gate that the base clears still rejects a candidate
that misses it, as does an increase in the number of runs with a critical violation. The
minimum of six tasks and the guardrail limits of rule 3 apply as in a release. Decide the
release with the default rule when the loop is done, on tasks it has not used.

A step that tries to raise success then asks two questions, in this order:

1. **Is any task broken?** A task is broken when its own runs show a loss that run noise
   gives in at most `1 - level` of cases. The test is the one-sided Fisher exact test on
   the task's passed and failed runs in the two harnesses. With 3 runs on each side, only
   a fall from 3 of 3 passed runs to 0 of 3 is broken (p = 1/20). A fall from 3 of 3 to
   1 of 3, or from 2 of 3 to 0 of 3, gives p = 0.2 and is not. With 5 runs on each side,
   5 to 0, 5 to 1 and 4 to 0 are broken. One broken task rejects the step.
2. **Is the gain larger than the difference between repeated runs?** If the change does
   nothing, the labels "base" and "candidate" can be swapped between the runs of one
   task. `run_permutation_test(base_runs, candidate_runs)` counts the candidate's passed
   runs over all tasks. The test is one-sided: it computes exactly how often random swaps
   within each task, which is what an edit that changes nothing gives, leave the
   candidate at least as many passed runs as it has. The candidate must pass more runs
   than the mean of those swaps, and p must be at most `1 - level`. Otherwise the step is
   inconclusive. One task that goes from 0 of 3 to 3 of 3 gives p = 1/20, the same value
   at which one task that goes from 3 of 3 to 0 of 3 counts as broken.

A guardrail that may break still makes the step inconclusive. The success interval over
tasks is computed and shown in the reasons, but it does not decide a step. `decide` needs
the pass results of each task's runs for this: `runs=(base_runs, candidate_runs)`, one
list of booleans per task, in the same task order. `compare()` supplies them. Without
them, a success gain in a step is inconclusive.

A step does not count tasks. A release is a claim about new tasks: the candidate will do
better on requests nobody has tried yet. That claim needs many tasks, so a release keeps
the interval and the Wilcoxon test over tasks. A step only needs to know that the gain on
these tasks is real, so that the next change starts from a better harness. The noise to
beat is then the difference between repeated runs of the same tasks. The cases below
use 32 tasks with 3 runs each. The unchanged tasks pass every run or none, except two
that pass 2 and 1 of their 3 runs. In case (h) those two tasks also pass every run.

| Case | Change                                          | Step                     | Release      |
| ---- | ----------------------------------------------- | ------------------------ | ------------ |
| (a)  | 4 tasks go from 0 of 3 to 3 of 3                | adopt, p < 0.001         | inconclusive |
| (b)  | 8 tasks go from 0 of 3 to 3 of 3, 4 from 3 to 0 | reject, 4 broken tasks   | inconclusive |
| (c)  | 12 tasks go from 0 of 3 to 1 of 3               | adopt, p = 0.002         | adopt        |
| (d)  | 6 tasks go from 0 of 3 to 3 of 3, 1 from 3 to 2 | adopt, p < 0.001         | adopt        |
| (e)  | 6 tasks go from 0 of 3 to 3 of 3, 2 from 3 to 0 | reject, 2 broken tasks   | inconclusive |
| (f)  | 1 task goes from 2 of 3 to 3 of 3               | inconclusive, p = 0.500  | inconclusive |
| (g)  | 6 tasks go from 0 of 3 to 3 of 3, 1 from 3 to 1 | adopt, p < 0.001         | adopt        |
| (h)  | 1 task goes from 0 of 3 to 3 of 3               | adopt, p = 0.050         | inconclusive |

The p-value also counts the runs of the tasks that did not change. A task that passes 1
or 2 of its 3 runs in both harnesses adds to the noise. With the two such tasks of the
other cases, the single gain of case (h) gives p = 0.18, and the step is inconclusive.

Two runs of one harness should give inconclusive. In a simulation, two runs of one
harness on 32 tasks with 3 runs per task were compared 1000 times for each setting of the
tasks' pass probabilities:

| Pass probabilities of the 32 tasks                   | Adopted     | Rejected, broken task |
| ---------------------------------------------------- | ----------- | --------------------- |
| drawn once from 0 to 1                               | 31 (3.1%)   | 199 (19.9%)           |
| 12 at 0.05, 14 at 0.95, 3 at 0, 3 at 1               | 20 (2.0%)   | 5 (0.5%)              |
| all 0.5                                              | 33 (3.3%)   | 380 (38.0%)           |

At the default level, the one-sided test adopts noise in at most 5% of pairs; with 3 runs
per task the measured rates are lower. A task with a pass rate near 0.5 sometimes loses
all three runs by chance. Before a
campaign, run the base twice and compare the two runs with the step rule. If the step
rule rejects, add runs per task, or remove tasks that pass about half of their runs.

With the default objective, a step cannot adopt a change for cost alone. Two runs of one
harness can differ in token use by sampling. Run the base twice with fresh samples and
compare them with the step rule. The answer should be inconclusive.

`level` sets the confidence level of the paired intervals, 0.95 by default, and a step's
permutation test must give p at most `1 - level`. For K
proposals, repeat the comparisons at `level=1 - 0.05 / K` to see which decisions still
hold. If earlier validation results influenced later proposals, this stricter threshold
does not establish a 5% error rate across the search. Assess the selected harness on
separate test tasks.

```python
c = compare(USECASE, base, candidate, step=True, level=1 - 0.05 / 8)
```

#### Objectives

By default a step tries to raise success. `objective` names another metric to lower
instead: `cost_per_task`, `latency_p50`, `latency_p95`, `calls_per_task`,
`tokens_per_task`, or a guardrail metric where smaller is better. An objective other
than success applies to steps only; `compare` raises `ValueError` without `step=True`.

```python
c = compare(USECASE, base, candidate, step=True, objective="cost_per_task")
```

The gates, the critical violations and the guardrails apply as before. Success is held,
not raised: the step is rejected if the whole success interval lies below `-margin`, and
inconclusive if only its lower bound does. Equal task success rates give `[0, 0]`, which
counts as held. The step is adopted only if the whole interval of the objective lies
below zero; an unknown cost is inconclusive. A guardrail on the objective itself rejects
when its whole interval is past the limit and otherwise decides nothing. The reasons
name the metric, its interval and the success interval.

Two runs of one harness differ in tokens, cost and latency by sampling alone. Before a
campaign on cost, run the base twice and compare the runs with the same objective. The
answer should be inconclusive; if it is adopt, add tasks or trials.

Latency also changes with the provider's load over the day. Run the base and the
candidate close together in time when the objective is a latency, or the comparison
measures the hour rather than the harness.

## From saved runs

Pass `out="runs/evaluation"` to `run` to save `episodes.jsonl` and `manifest.json`. With
the use case in `my_usecase.py` as `USECASE`, in the folder you run the command from:

```bash
harness-evals summarize runs/evaluation/episodes.jsonl --usecase my_usecase:USECASE
harness-evals compare runs/evaluation/episodes.jsonl --usecase my_usecase:USECASE --base agent --candidate workflow
harness-evals frontier runs/evaluation/episodes.jsonl --usecase my_usecase:USECASE --x latency_p95 > frontier.svg
harness-evals failures runs/evaluation/episodes.jsonl --usecase my_usecase:USECASE > failures.svg
harness-evals digest runs/evaluation/episodes.jsonl --usecase my_usecase:USECASE > failures.md
```

`compare` takes `--step`, `--level 0.99` and `--objective cost_per_task` for a step of an
improvement loop.

`compare` requires the manifest beside each episodes file. It checks the manifests
against each other and against the current use case before grading; the other commands
check manifests when present. For each harness present in a file with a manifest, every
task in the declared split must have exactly one episode for every trial from 0 to
`trials - 1`. Missing, duplicate or extra records and invalid trial numbers are errors.
A file may contain only some harnesses from a run, provided each is complete. Harness
names must be unique across the files you pass: to compare two versions of one harness,
run them under two names, such as `main` and `candidate`.

## What it guards against

- **A changed model or check.** `run` refuses to start without `frozen["model"]`, and
  `comparable(manifest_a, manifest_b)` raises when the frozen setup, the split or the
  task fingerprint differ. Fingerprints include check names and critical flags, and
  built-in check names encode their arguments without ambiguous separators. For custom
  checks and judges, change the check name or `UseCase.version` when their logic changes.
- **Grading the final state only.** Tasks carry checks on actions and replies; a
  harness that does nothing should fail every task.
- **Missing evidence.** A check that returns None fails the run, and a judge that raises
  stores None.
- **Deciding on one metric.** Every comparison reports cost, latency, calls and tokens
  beside success, each with a paired interval, and guardrails stop a gain on one metric
  from hiding a loss on another.
- **Tuning on the tasks you report.** Tasks have a `split`; `run` uses `"dev"` unless you
  ask for another.
- **An unmeasured judge.** `agreement(pairs)` reports accuracy, Cohen's kappa, false
  accepts and false rejects against labels.

## Limits

- The intervals treat your tasks as a sample of the requests the harness will see. With
  a few dozen tasks they are wide; that is information, not a defect.
- With very few tasks the intervals are too narrow as well. One task gives a point. In a
  simulation of two identical harnesses on 5 tasks with 10 trials each, the interval of
  their difference excluded zero in about one evaluation in six instead of one in twenty,
  and came close to 5% only at about 40 tasks. The adoption rule therefore decides nothing
  on an interval from fewer than six tasks; treat a decision on 10 to 20 tasks as weak.
- Equal observed task success rates produce a zero-width paired interval, including
  when both harnesses pass every run. Repeating those tasks does not establish the
  success loss on new task types. The rule blocks cost-only adoption from that interval;
  it does not replace it with a general non-inferiority confidence bound.
- The library trusts the episodes it is given. Build them from records the harness
  cannot edit: the environment's database, a service log, the provider's usage report.

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

MIT licensed.
