"""Compare online tool routers against the same synthetic tasks and outcomes."""

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    costs, tasks = data["cost"], data["success"]

    def valid(x):
        return type(x) in (float, int) and 0 <= x <= 1

    if not costs or not tasks or not all(map(valid, costs.values())):
        raise ValueError("Expected tools with unit costs and at least one task")
    for rates in tasks.values():
        if costs.keys() != rates.keys() or not all(map(valid, rates.values())):
            raise ValueError("Provide one probability in [0, 1] per tool and task")
    return costs, tasks


class UCB:
    """One independent upper confidence bound learner per context."""

    def __init__(self, tools):
        self.tools = list(tools)
        self.count = defaultdict(int)
        self.total = defaultdict(float)

    def choose(self, task):
        visits = sum(self.count[task, t] for t in self.tools)

        def index(tool):
            n = self.count[task, tool]
            if not n:
                return math.inf
            return self.total[task, tool] / n + math.sqrt(2 * math.log(visits) / n)

        return max(self.tools, key=index)

    def observe(self, task, tool, reward):
        self.count[task, tool] += 1
        self.total[task, tool] += reward


def simulate(costs, tasks, rounds, seed):
    if rounds < 1:
        raise ValueError("At least one round required")
    world = random.Random(seed)
    policy = random.Random(seed + 1)
    tools = list(costs)
    cheapest = min(tools, key=costs.get)
    shared, contextual = UCB(tools), UCB(tools)
    for turn in range(1, rounds + 1):
        task = world.choice(list(tasks))
        expected = {k: tasks[task][k] - costs[k] for k in tools}
        outcomes = {k: int(world.random() < tasks[task][k]) for k in tools}
        choices = {
            "cheapest": cheapest,
            "random": policy.choice(tools),
            "global-ucb": shared.choose(None),
            "task-ucb": contextual.choose(task),
        }
        for name, tool in choices.items():
            reward = outcomes[tool] - costs[tool]
            if name == "global-ucb":
                shared.observe(None, tool, reward)
            elif name == "task-ucb":
                contextual.observe(task, tool, reward)
            yield dict(
                turn=turn,
                policy=name,
                task=task,
                tool=tool,
                success=outcomes[tool],
                cost=costs[tool],
                reward=reward,
                regret=max(expected.values()) - expected[tool],
            )


def summarize(rows):
    totals = defaultdict(lambda: defaultdict(float))
    for row in rows:
        group = totals[row["policy"]]
        group["n"] += 1
        for key in ("success", "cost", "reward", "regret"):
            group[key] += row[key]
    return {
        name: {
            key: round(value / group["n"], 5)
            for key, value in group.items()
            if key != "n"
        }
        for name, group in totals.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenario", type=Path)
    p.add_argument("--rounds", type=int, default=3000)
    p.add_argument("--seed", type=int, default=26)
    p.add_argument("--trace", type=Path)
    args = p.parse_args()
    try:
        costs, tasks = load(args.scenario)
        rows = simulate(costs, tasks, args.rounds, args.seed)
        if args.trace:
            with args.trace.open("x", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(
                    out,
                    fieldnames="turn policy task tool success cost reward regret".split(),
                )
                writer.writeheader()

                def record(items):
                    for row in items:
                        writer.writerow(row)
                        yield row

                summary = summarize(record(rows))
        else:
            summary = summarize(rows)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        p.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
