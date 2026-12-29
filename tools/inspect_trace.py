"""Inspect the source before choosing a trace transformation."""

import collections
import csv
from statistics import quantiles
from sys import argv

arrivals, durations = [], []
apps, fns = collections.Counter(), collections.Counter()
with open(argv[1], newline="") as f:
    for app, func, end, d in csv.reader(f):
        if app == "app":
            continue
        start = float(end) - float(d)
        arrivals.append(start)
        durations.append(float(d))
        apps[app] += 1
        fns[func] += 1
print(len(arrivals), min(arrivals), max(arrivals), len(fns), len(apps))
print("app sizes", [v for _, v in apps.most_common(12)])
print("duration", quantiles(durations, n=10))
print("reordered", sum(a > b for a, b in zip(arrivals, arrivals[1:])))
print("negative start", sum(t < 0 for t in arrivals), "zero", sum(t <= 0 for t in durations))
for window in [0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8]:
    bins = collections.Counter(int(t / window) for t in arrivals)
    print(window, len(bins), sum(v > 1 for v in bins.values()), max(bins.values()))
