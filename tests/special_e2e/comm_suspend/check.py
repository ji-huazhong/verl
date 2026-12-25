# Copyright 2026 The verl contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Check three-step V1 smoke runs with console and exit status saved to OUT.log."""

import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def verify(path):
    scenario, policy, backend, engine = (path / "case").read_text().split()
    log = Path(f"{path}.log").read_text(errors="replace")
    assert log.rstrip().endswith("\nexit=0"), "missing successful exit"
    assert "Qwen3.5-4B checkpoint" in log, "missing checkpoint validation"
    steps = {}
    for line in log.splitlines():
        match = re.search(r"\bstep:\s*(\d+) - ", line)
        if match and "actor/pg_loss:" in line:
            metrics = dict(re.findall(r"\b(actor/pg_loss|actor/grad_norm|timing_s/step):([^\s]+)", line))
            steps[int(match[1])] = {key: float(value) for key, value in metrics.items()}
    assert set(steps) == {1, 2, 3}, "missing trainer metrics"
    for metrics in steps.values():
        assert math.isfinite(metrics["actor/pg_loss"]), metrics
        assert math.isfinite(metrics["actor/grad_norm"]) and metrics["actor/grad_norm"] > 0, metrics
        assert math.isfinite(metrics["timing_s/step"]) and metrics["timing_s/step"] > 0, metrics
    separate = scenario in ("separate_async", "borrow")
    hybrid = scenario != "separate_async"
    training = hybrid and policy in ("both", "train")
    inference = hybrid and engine == "vllm" and policy in ("both", "infer")
    transfer = separate and policy in ("both", "train") and backend in ("nccl", "delta_sharded")
    group_size = 3 if backend == "delta_sharded" else 4
    if backend == "delta_sharded":
        ratios = [float(s) for s in re.findall(r"checkpoint_engine/changed_ratio:(\S+)", log)]
        assert len(ratios) == 3 and all(0 < r < 1 for r in ratios), ratios
        interval = re.search(r"'verify_every':\s*(\d+)", log)
        if interval and int(interval[1]):
            verified = [int(v) for v in re.findall(r"FULL-VERIFY v=(\d+) done", log)]
            assert verified == list(range(int(interval[1]), 4, int(interval[1]))), verified

    grads = defaultdict(list)
    trainers = defaultdict(list)
    communicators = defaultdict(list)
    ranks = defaultdict(list)
    closed, commits, switches = [], [], []
    requests = Counter()
    for row in sorted((path / "events").read_text().splitlines(), key=lambda line: int(line.split()[0])):
        _, pid, kind, value, *args = row.split()
        if kind == "gradient":
            assert not trainers.get(pid, [0])[-1], "training while suspended"
            grads[pid].append(float(value))
        elif kind == "training":
            assert bool(int(value)) == bool(int(args[0])), "incorrect held group count"
            trainers[pid].append(int(value))
        elif kind == "inference":
            communicators[pid, args[0]].append(int(value))
        elif kind == "transfer":
            rank, size, _ = map(int, args)
            assert size == group_size, f"unexpected group size {size}"
            ranks[rank].append(int(value))
        elif kind == "closed":
            if transfer:
                assert commits == [0, 1, 2, 3] and ranks[int(value)][-1] == 0, (value, commits, ranks)
            closed.append(int(value))
        elif kind == "commit":
            commits.append(int(value))
            if transfer:
                # All ranks must already be idle when the manager completes each version.
                assert len(ranks) == group_size, ranks
                assert all(seq[-1] == 1 and seq.count(1) == len(commits) for seq in ranks.values()), ranks
        elif kind.startswith("switch_to_"):
            switches.append((kind, int(value)))
        elif kind == "generate":
            requests[value, args[0]] += 1

    assert len(grads) == 2 and all(len(g) == 3 for g in grads.values()), grads
    assert all(math.isfinite(g) and g > 0 for seq in grads.values() for g in seq), grads
    expected = ({"HYBRID"} if hybrid else set()) | ({"STANDALONE"} if separate else set())
    assert {mode for mode, _ in requests} == expected, requests
    assert any(version in ("1", "2", "3") for _, version in requests), requests
    if training:
        assert trainers.keys() == grads.keys(), trainers
        for seq in trainers.values():
            assert seq.count(1) >= 2 and seq == [1, 0] * (len(seq) // 2), seq
    else:
        assert not any(1 in seq for seq in trainers.values()), trainers
    if inference:
        assert len({pid for (pid, _), seq in communicators.items() if 1 in seq and 0 in seq[seq.index(1) :]}) >= 2, (
            communicators
        )
    else:
        assert not any(1 in seq for seq in communicators.values()), communicators
    if separate:
        assert commits == [0, 1, 2, 3], commits
        if transfer:
            assert sorted(closed) == list(range(group_size)), closed
            assert sorted(ranks) == sorted(closed), ranks
            for seq in ranks.values():
                assert seq == [0] + [1, 0] * len(commits) or seq == [1, 0] * len(commits), seq
    if not transfer:
        assert not any(1 in seq for seq in ranks.values()), ranks
    if scenario == "borrow":
        assert any(kind == "switch_to_rollout" and step > 0 for kind, step in switches), switches
        for index, (kind, step) in enumerate(switches):
            if kind == "switch_to_rollout":
                assert index + 1 < len(switches) and switches[index + 1] == ("switch_to_trainer", step + 1), switches
                assert requests["HYBRID", str(step)], requests
    else:
        assert not any(kind == "switch_to_rollout" for kind, _ in switches), switches
    print(path, scenario, policy, backend, engine, "PASS", list(grads.values())[0], commits, switches, dict(requests))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run the checker with Python assertions enabled")
    if len(sys.argv) < 2:
        sys.exit("Usage: python check.py OUT [OUT ...]")
    for folder in sys.argv[1:]:
        verify(Path(folder))
