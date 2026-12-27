![Routebench compares the average rewards of four routing policies over 3,000 synthetic support tasks.](docs/cover.png)

# Routebench

A support router can look up an order, search a knowledge base or call a more expensive reasoning tool. **When is the extra cost worth paying?** Routebench gives four routing policies the same requests and measures how quickly they learn which tool fits each job.

## Run the benchmark

With Python 3.10+ and no external dependencies, run

```sh
python routebench.py examples/support.json --rounds 3000 --seed 26 --trace decisions.csv
```

The command prints a JSON summary and creates a decision trace. Pick a fresh filename each time to preserve earlier runs.

| Policy | Success | Mean cost | Mean reward | Mean regret ↓ |
| --- | ---: | ---: | ---: | ---: |
| Cheapest tool | 42.50% | 0.020 | 0.405 | 0.429 |
| Uniform random | 58.27% | 0.101 | 0.482 | 0.350 |
| Global UCB | 66.43% | 0.149 | 0.515 | 0.317 |
| UCB per task type | 89.83% | 0.104 | 0.795 | 0.035 |

[JSON summary](examples/summary.json) · [Scenario](examples/support.json) · [Implementation](routebench.py)

**These are simulated outcomes.** The example deliberately gives each tool a specialty. A single global ranking loses that information. Separating the task types lets the router learn when a cheap lookup is enough.

## Find costly mistakes by task

Which task has the highest mean regret? Add `--by-task` to keep the overall averages and include a `tasks` object under each policy.

```sh
python routebench.py examples/support.json --rounds 3000 --seed 26 --by-task
```

For example, `global-ucb.tasks.order_status` contains

```json
{
  "count": 991,
  "success": 0.51362,
  "cost": 0.14917,
  "reward": 0.36445,
  "regret": 0.61798
}
```

Global UCB succeeded on just 51.36% of the 991 order requests. On those same requests, task UCB succeeded on 95.86% and cut mean cost from 0.14917 to 0.02354.

Each task appears only if sampled. Its `count` is the number of rounds for that task, and all four metrics are averages over those rounds. The report uses a single pass through the same decisions, so combining `--by-task` with `--trace` leaves the CSV unchanged.

## Inside one round

1. Sample a task type uniformly. Draw a potential success or failure for each tool once. All policies that select the same tool in that round receive the same outcome.
2. Each learner tries unseen tools first, then chooses the highest upper confidence bound, `mean reward + sqrt(2 ln(visits) / pulls)`. The contextual variant keeps independent counts per task type.
3. Give the learner only the chosen outcome. **Reward** is 1 for success or 0 for failure, minus tool cost. The evaluator also records **regret**, the gap between the best expected reward for this task and that of the selected tool.

For example, an order lookup has expected reward `0.98 − 0.02 = 0.96`. The reasoning tool yields `0.47 − 0.21 = 0.26`. Choosing it incurs 0.70 regret even on a lucky success.

## Design your own experiment

Edit the JSON cost map and supply a success probability for every task and tool pair. Values must be in [0, 1]. Try making one tool best across all tasks, then decrease the number of rounds. Specializing splits the training data, so it can take longer to learn.

Run several seeds before drawing conclusions. This model assumes stationary outcomes, known task labels and immediate feedback. It makes no network calls and measures no live provider performance.

Run `python -m unittest -v` to check [replay consistency, context isolation and cost accounting](test_routebench.py).
