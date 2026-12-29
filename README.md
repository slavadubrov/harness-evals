# harness-evals

harness-evals is the earlier version of [heldfixed](https://github.com/slavadubrov/heldfixed). Use heldfixed for new
work.

Both are Python libraries that help you decide whether a new version of an agent should replace the current one. You run
both versions on the same tasks with the same model. The library grades the saved runs and answers adopt, reject or
inconclusive. This repository stays online because two articles and their companion lab use version 0.9.1:

- [Evaluating an agent harness with the model held fixed](https://slavadubrov.com/blog/2026/11/16/evaluating-agent-harnesses/)
- [Closing the loop: a program that improves an agent harness](https://slavadubrov.com/blog/2026/11/26/closing-the-loop-agent-harness/)
- [agent-harness-lab](https://github.com/slavadubrov/agent-harness-lab-public), the support assistant that the articles
  evaluate

## What heldfixed decides differently

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/two-answers.dark.svg">
  <img alt="Two libraries read the same 100 runs of the refund example. harness-evals 0.9.1 adopts the workflow, because the agent made two refunds against the policy and the limit is 0. heldfixed 0.10.1 answers inconclusive, because 5 tasks cannot support a decision." src="docs/diagrams/two-answers.svg" width="840">
</picture>

- heldfixed adopts nothing on fewer than 6 independent tasks. harness-evals adopts on any number of tasks when the old
  version misses a limit and the new one meets all of them.
- In heldfixed, more runs of the same tasks do not lower the chance to adopt a real gain. In harness-evals they can.
- heldfixed adopts a cheaper version only when there are enough tasks to rule out a loss of success above your margin.

heldfixed reads the runs that harness-evals saved. Its
[changelog](https://github.com/slavadubrov/heldfixed/blob/main/CHANGELOG.md) explains each change and lists the new names
of the functions.

## Install 0.9.1

```bash
uv add "harness-evals @ git+https://github.com/slavadubrov/harness-evals@v0.9.1"
```

Install it from Git as shown. The name `harness-evals` on PyPI belongs to another project. The library needs Python 3.12
or later and nothing else.

## Run the example

```bash
git clone --depth 1 --branch v0.9.1 https://github.com/slavadubrov/harness-evals
cd harness-evals
uv run python examples/refund_desk.py out
```

The example takes one second and calls no model: its agent is a simulation that makes random mistakes. It prints a table
of both versions and ends with the decision:

```text
Decision: **adopt**. the base misses the bar: violations = 2, needs <= 0
```

The folder `out/` then has the 100 runs (`episodes.jsonl`), their settings (`manifest.json`), a chart of success against
cost (`frontier.svg`) and a map of the failed checks (`failures.svg`).

## Documentation

The [README of version 0.9.1](https://github.com/slavadubrov/harness-evals/blob/v0.9.1/README.md) is the full manual:
tasks and checks, metrics, the rule that decides, the command line and the limits.

## Development

`make setup` installs the locked tools and `make check` runs Ruff, Pyrefly, Skylos and the tests. New features go into
heldfixed.

[MIT](LICENSE)
