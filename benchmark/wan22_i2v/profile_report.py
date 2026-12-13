"""Summarize a warmed Wan I2V Nsight Systems trace. No CUDA dependencies."""

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

MS = 1_000_000


def merged_ns(spans):
    stop = total = 0
    for start, end in sorted(spans):
        total += max(0, end - max(start, stop))
        stop = max(stop, end)
    return total


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_trace(root, index):
    db = sqlite3.connect(
        (root / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    nvtx = db.execute(
        r"""SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value) AS label
           FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
           WHERE n.end > n.start AND (label LIKE 'stage\_%' ESCAPE '\'
           OR label LIKE 'denoising_step_%' OR label LIKE 'wan_request/%'
           OR label IN ('predict_noise', 'scheduler_step', 'denoising_loop'))
           ORDER BY n.start"""
    ).fetchall()
    requests = [r for r in nvtx if r[3].startswith("wan_request/")]
    if not requests:
        raise ValueError(
            "No measured request marker. Check --enable-layerwise-nvtx-marker."
        )
    start, end, _, name = requests[index]
    markers = [
        (a, b, tid, tag)
        for a, b, tid, tag in nvtx
        if start <= a < b <= end and not tag.startswith("wan_request/")
    ]
    if not markers:
        raise ValueError("No pipeline NVTX ranges found")
    events = defaultdict(list)
    processes = {}
    for table, columns in [
        ("KERNEL", "shortName,0"),
        ("MEMCPY", "copyKind,bytes"),
        ("MEMSET", "0,bytes"),
    ]:
        sql = f"""SELECT start, end, deviceId, globalPid, {columns}, streamId
                  FROM CUPTI_ACTIVITY_KIND_{table} WHERE end > ? AND start < ?"""
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name=?",
            ("CUPTI_ACTIVITY_KIND_" + table,),
        ).fetchone():
            continue
        for a, b, gpu, pid, key, size, stream in db.execute(sql, (start, end)):
            processes[pid] = gpu
            if table == "KERNEL":
                label = names[key]
                kind = "nccl" if "nccl" in label.lower() else "compute"
            elif table == "MEMCPY":
                kind = {1: "h2d", 2: "d2h", 8: "d2d", 10: "p2p"}.get(key, "other_copy")
                label = kind
            else:
                label = kind = "memset"
            events[gpu].append((max(start, a), min(end, b), kind, label, size, stream))
    db.close()
    if len(events) != 4:
        raise ValueError(f"Expected 4 GPUs, found {sorted(events)}")
    return start, end, name.split("/", 1)[1], markers, processes, events


def launch_summary(root, name, start, end, markers, processes):
    """Project same-thread NVTX ranges onto kernel launches, without adding barriers."""
    db = sqlite3.connect(
        (root / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    calls = {
        (tid & ~0xFFFFFF, corr): (tid, t)
        for tid, corr, t in db.execute(
            "SELECT globalTid,correlationId,start FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start>=? AND start<?",
            (start, end),
        )
    }
    selected = defaultdict(list)
    n = Counter()
    for pid, gpu, corr, a, b, kernel in db.execute(
        """SELECT k.globalPid,k.deviceId,k.correlationId,k.start,k.end,s.value
           FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
           WHERE k.start>=? AND k.start<?""",
        (start, end),
    ):
        n[gpu] += 1
        if (pid, corr) in calls:
            tid, t = calls[pid, corr]
            selected[tid].append((t, a, b, kernel))
    db.close()
    records = []
    for left, right, tid, tag in markers:
        gpu = processes.get(tid & ~0xFFFFFF)
        if gpu is None:
            continue
        kernels = [(a, b, k) for t, a, b, k in selected[tid] if left <= t < right]
        if not kernels:
            continue
        spans = [(a, b) for a, b, _ in kernels]
        first, last = min(a for a, b in spans), max(b for a, b in spans)
        attn = [(a, b) for a, b, k in kernels if "fp8_attention" in k.lower()]
        records.append(
            dict(
                gpu=gpu,
                nvtx=tag,
                host_start_ms=(left - start) / MS,
                first_gpu_ms=(first - start) / MS,
                last_gpu_ms=(last - start) / MS,
                kernel_span_ms=(last - first) / MS,
                kernel_active_ms=merged_ns(spans) / MS,
                calls=len(spans),
                fp8_attention_calls=len(attn),
                fp8_attention_ms=merged_ns(attn) / MS,
            )
        )
    if records:
        write_csv(root / (name + ".launches.csv"), records)
    for gpu in n:
        matched = sum(
            len(v)
            for tid, v in selected.items()
            if processes.get(tid & ~0xFFFFFF) == gpu
        )
        print(f"GPU {gpu}: {matched}/{n[gpu]} kernels matched to host API")
    return records


def summarize(root, index):
    start, end, name, markers, processes, events = read_trace(root, index)
    launches = launch_summary(root, name, start, end, markers, processes)
    spans = [(gpu, start, end, "generate") for gpu in events]
    for a, b, tid, tag in markers:
        gpu = processes.get(tid & ~0xFFFFFF)
        if gpu is not None:
            spans.append((gpu, a, b, tag))
    rows = []
    kernels = []
    for gpu, left, right, tag in sorted(spans):
        ranges = defaultdict(list)
        sizes, counts, sums = Counter(), Counter(), Counter()
        for a, b, kind, label, size, stream in events[gpu]:
            if b <= left or a >= right:
                continue
            interval = max(a, left), min(b, right)
            ranges[kind].append(interval)
            ranges["busy"].append(interval)
            if "fp8_attention" in label.lower():
                ranges["fp8_attention"].append(interval)
            if kind in ("compute", "nccl"):
                counts[label] += 1
                sums[label] += interval[1] - interval[0]
            elif left <= a < right:
                sizes[kind] += size
        busy = merged_ns(ranges["busy"])
        row = dict(
            gpu=gpu,
            nvtx=tag,
            start_ms=(left - start) / MS,
            wall_ms=(right - left) / MS,
            busy_ms=busy / MS,
            idle_ms=(right - left - busy) / MS,
        )
        for kind in (
            "compute",
            "nccl",
            "h2d",
            "d2h",
            "p2p",
            "d2d",
            "memset",
            "fp8_attention",
        ):
            row[kind + "_ms"] = merged_ns(ranges[kind]) / MS
        for kind in ("h2d", "d2h", "p2p", "d2d"):
            row[kind + "_MiB"] = sizes[kind] / 2**20
        for kind in ("nccl", "h2d"):
            union = merged_ns(ranges["compute"] + ranges[kind])
            row[kind + "_outside_compute_ms"] = (
                union - merged_ns(ranges["compute"])
            ) / MS
        rows.append(row)
        for label, ns in sums.most_common():
            kernels.append(
                dict(
                    gpu=gpu,
                    nvtx=tag,
                    start_ms=row["start_ms"],
                    kernel=label,
                    calls=counts[label],
                    sum_ms=ns / MS,
                )
            )
    prefix = root / name
    write_csv(prefix.with_suffix(".stages.csv"), rows)
    write_csv(prefix.with_suffix(".kernels.csv"), kernels)
    print(name, "generate", round((end - start) / MS, 2), "ms")
    for r in rows:
        if r["gpu"] == 0:
            print(
                r["nvtx"],
                *(
                    round(r[k], 2)
                    for k in (
                        "wall_ms",
                        "compute_ms",
                        "nccl_ms",
                        "h2d_ms",
                        "d2h_ms",
                        "idle_ms",
                    )
                ),
            )
    return name, rows, events, start, end, launches


def render(root, name, rows, events, start, end, launches):
    # Preserve overlap between streams. Each canvas lane samples a union of intervals.
    width = 1600
    lanes = {}
    for gpu, entries in sorted(events.items()):
        tracks = []
        for lane in (
            ("compute",),
            ("nccl",),
            ("h2d",),
            ("d2h", "p2p", "d2d", "memset", "other_copy"),
        ):
            bins = [0.0] * width
            prev = start
            for a, b, kind, *_ in sorted(entries):
                if kind not in lane:
                    continue
                a = max(a, prev)
                if a >= b:
                    continue
                prev = b
                x, y = ((t - start) * width / (end - start) for t in (a, b))
                for i in range(int(x), min(width, int(y) + 1)):
                    bins[i] += min(y, i + 1) - max(x, i)
            tracks.append([round(100 * x) for x in bins])
        lanes[gpu] = tracks
    info = dict(
        launches=launches, name=name, rows=rows, lanes=lanes, total=(end - start) / MS
    )
    template = Path(__file__).with_name("profile_view.html").read_text()
    data = json.dumps(info, separators=(",", ":")).replace("<", r"\u003c")
    (root / (name + ".html")).write_text(template.replace("/*TRACE_DATA*/null", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory with trace.sqlite")
    parser.add_argument(
        "--index", type=int, default=0, help="Measured request, zero-based"
    )
    args = parser.parse_args()
    render(args.run, *summarize(args.run, args.index))
