# SPDX-License-Identifier: Apache-2.0
"""Compare calibration matrices with the matching original 3D 45% trajectories."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from results import lines, timed_requests, write


def matrix_trace(root, folder):
    """Locate requests by the 320 Ulysses launches on each selector stream."""
    import sqlite3

    from analyze_trace import analyze_events

    matrix = json.loads((folder / "matrix.json").read_text())
    heads = json.loads((folder / "heads.json").read_text())
    size = len(matrix)
    with sqlite3.connect(
        (root / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        names = dict(db.execute("select id,value from StringIds"))
        streams = dict(
            db.execute(
                """select k.deviceId,k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k
               join StringIds s on s.id=k.shortName where s.value='_select'
               group by 1,2 having count(*)=?""",
                (120 * size,),
            )
        )
        assert set(streams) == set(range(4))
        events = [[] for _ in range(4)]
        comm = [[] for _ in range(4)]
        for gpu, stream, t, u, name in db.execute(
            "select deviceId,streamId,start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start"
        ):
            if streams[gpu] != stream:
                continue
            label = names[name]
            if label.startswith("ncclDevKernel_SendRecv"):
                comm[gpu].append(len(events[gpu]))
            events[gpu].append((t * 1e-6, u * 1e-6, label))
    assert all(len(seq) == 320 * size for seq in comm)
    seen = [set() for _ in range(4)]
    for index, spec in enumerate(matrix):
        trace = analyze_events(
            [
                log[c[320 * index] : c[320 * index + 319] + 1]
                for log, c in zip(events, comm)
            ]
        )
        for row in trace:
            gpu = row["gpu"]
            step = row["step"] - 1
            if not step:
                continue
            table = heads.get(spec["name"])
            capacity = (
                max(table[step][row["layer"]][10 * gpu : 10 * gpu + 10])
                if table
                else int(1182 * spec["settings"]["step_keep"][step])
            )
            key = (bool(table), capacity)
            row["capacity"] = capacity
            row["new_stride"] = int(key not in seen[gpu])
            seen[gpu].add(key)
        if index:
            yield trace


def collect(root, run):
    folder = root / run
    for d in (folder, root / (run + "q")):
        assert (d / "exit").read_text().strip() == "0", d
    quality = {r["name"]: r for r in lines(root / (run + "q") / "video.jsonl")}
    matrix = json.loads((folder / "matrix.json").read_text())
    for row in timed_requests(folder):
        q = quality.pop(row["request"])
        assert row["sha256"] == q["sha256"] and row["variant"] == q["variant"]
        spec = matrix[int(row["request"].split("-")[0])]
        keep = spec["settings"]["step_keep"]
        yield dict(
            **row,
            blocks_2_3_4="/".join(str(int(1182 * p)) for p in keep[1:]),
            **{k: v for k, v in q.items() if isinstance(v, float)},
        )
    assert not quality


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--trace", type=Path)
    p.add_argument("--root", type=Path, default=Path(".local/results/stage1"))
    p.add_argument("--out", type=Path, default=Path("reports/stage1"))
    args = p.parse_args()
    rows = list(collect(args.root, args.run))
    with (args.out / "quality.csv").open() as f:
        gold = {r["case"]: r for r in csv.DictReader(f) if r["run"] == "volume01"}
    variants = dict.fromkeys(r["variant"] for r in rows)
    for r in rows:
        ref = gold[r["sample"]]
        if r["variant"] == "base":
            assert r["sha256"] == ref["sha256"]
        for key in ("lpips", "latent_mse", "ssim_y", "motion_delta"):
            r["delta_" + key] = r[key] - float(ref[key])
    write(args.out / (args.run + ".csv"), rows)
    for v in variants:
        sub = [r for r in rows if r["variant"] == v]
        print(
            v,
            len(sub),
            *[
                round(mean(r[k] for r in sub), 6)
                for k in (
                    "loop_max_ms",
                    "lpips",
                    "latent_mse",
                    "psnr_db",
                    "ssim_y",
                    "motion_delta",
                )
            ],
        )

    if args.trace:
        spans = []
        slow = []
        for item, trace in zip(
            rows, matrix_trace(args.trace, args.root / args.run), strict=True
        ):
            # Long gaps include CPU/JIT stalls. Keep them separate from the
            # measured GPU kernel duration, including on each policy's first call.
            for r in trace:
                if r["attention_gap_ms"] > 100 or r.get("new_stride"):
                    slow.append(
                        dict(variant=item["variant"], sample=item["sample"], **r)
                    )
            for gpu in range(4):
                for step in range(1, 5):
                    group = [r for r in trace if r["gpu"] == gpu and r["step"] == step]
                    assert len(group) == 40
                    assert all(r["select_calls"] == int(step > 1) for r in group)
                    spans.append(
                        dict(
                            variant=item["variant"],
                            sample=item["sample"],
                            gpu=gpu,
                            step=step,
                            **{
                                k: sum(v[k] for v in group)
                                for k in group[0]
                                if k.endswith("_ms")
                            },
                        )
                    )
        write(args.out / (args.run + "_trace.csv"), spans)
        if slow:
            write(args.out / (args.run + "_stalls.csv"), slow)
