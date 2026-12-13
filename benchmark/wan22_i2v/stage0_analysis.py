"""Attribute the four-step I2V profile by matching CUDA launches to NVTX scopes."""

import argparse
import json
import re
import sqlite3
from collections import defaultdict, Counter
from pathlib import Path

from profile_report import merged_ns, write_csv, MS


def classify(path, kernel):
    if kernel.startswith("ncclDevKernel_SendRecv"):
        return "a2a"
    if "nccl" in kernel.lower():
        return "other_nccl"
    if "fp8_attention" in kernel or kernel in (
        "_head_amax_qkv",
        "_pack_qkv",
        "_head_scales",
    ):
        return "self_fp8"
    if "flash_fwd" in kernel:
        return "cross_attention"
    match = re.search(r"\.blocks\.\d+\.(.+)", path)
    if match:
        part = match[1]
        if part.startswith("ffn.") or part == "ffn":
            return "ffn"
        if part.split(".")[-1] in ("to_q", "to_k", "to_v", "to_out"):
            return "cross_linear" if part.startswith("attn2.") else "self_linear"
    return "other"


def analyze(root):
    db = sqlite3.connect(
        (root / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    nvtx = db.execute("""SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
            WHERE n.end>n.start ORDER BY n.start""").fetchall()
    ((t0, t1, _, request),) = [
        v for v in nvtx if (v[3] or "").startswith("wan_request/")
    ]
    nvtx = [v for v in nvtx if t0 <= v[0] < v[1] <= t1 and v[3]]
    names = dict(db.execute("SELECT id,value FROM StringIds"))
    by_thread = defaultdict(list)
    for a, b, tid, name in nvtx:
        if name.startswith("denoising_stage.transformer") and " in=" in name:
            by_thread[tid].append((a, b, name.split(" in=")[0]))
    runtime = {}
    frees = []
    for t, e, tid, key, op in db.execute(
        """SELECT start,end,globalTid,correlationId,nameId
            FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start>=? AND start<?""",
        (t0, t1),
    ):
        runtime[tid & ~0xFFFFFF, key] = (tid, t)
        if names[op].startswith("cudaFree_"):
            frees.append((t, e, tid))
    kernels = defaultdict(list)
    gpu_by_pid = {}
    for a, b, gpu, pid, key, n in db.execute(
        """SELECT start,end,deviceId,globalPid,correlationId,shortName
            FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND start<?""",
        (t0, t1),
    ):
        tid, t = runtime[pid, key]
        gpu_by_pid[pid] = gpu
        kernels[tid].append((t, a, b, names[n]))
    scopes = defaultdict(list)
    for a, b, tid, tag in nvtx:
        if tag.startswith(("stage_", "denoising_step_")):
            scopes[tid].append((a, b, tag))
    steps = defaultdict(list)
    groups = defaultdict(lambda: defaultdict(list))
    calls = defaultdict(list)
    details = Counter()
    windows = {}
    for tid, ranges in scopes.items():
        gpu = gpu_by_pid[tid & ~0xFFFFFF]
        modules = by_thread[tid]
        active = []
        i = 0
        for a, b, tag in ranges:
            windows[gpu, tag] = (a, b)
        for t, a, b, k in sorted(kernels[tid]):
            if not any(
                l <= t < r and tag == "stage_denoising_stage" for l, r, tag in ranges
            ):
                continue
            while i < len(modules) and modules[i][0] <= t:
                active.append(modules[i])
                i += 1
            active = [m for m in active if t < m[1]]
            path = active[-1][-1] if active else ""
            tag = next(
                (
                    tag
                    for l, r, tag in ranges
                    if l <= t < r and tag.startswith("denoising_step_")
                ),
                None,
            )
            if tag:
                step = int(tag.split("_")[2])
                steps[step].append((a, b))
                if path:
                    expected = "transformer" if step < 2 else "transformer_2"
                    assert path.split(".")[1] == expected, (path, step)
            family = classify(path, k)
            groups[gpu][family].append((a, b))
            details[gpu, family, k] += b - a
            if family == "a2a":
                calls[gpu].append((a, b))
    assert sum(tag == "ncclAlltoAll" for _, _, _, tag in nvtx) == 1280
    for g in range(4):
        calls[g].sort()
        assert len(calls[g]) == 320
        assert len(groups[g]["self_fp8"]) >= 160 and groups[g]["ffn"]
    totals = {
        g: {k: merged_ns(spans) / MS for k, spans in categories.items()}
        for g, categories in groups.items()
    }
    pairs = []
    for j in range(320):
        starts = [calls[g][j][0] for g in range(4)]
        ends = [calls[g][j][1] for g in range(4)]
        assert min(ends) > max(starts), "Check collective pairing"
        row = dict(
            step=1 + j // 80,
            layer=1 + (j // 2) % 40,
            exchange="QKV" if j % 2 == 0 else "O",
            skew_ms=(max(starts) - min(starts)) / MS,
            common_ms=(min(ends) - max(starts)) / MS,
        )
        for g in range(4):
            row[f"gpu{g}_early_ms"] = (max(starts) - starts[g]) / MS
            row[f"gpu{g}_kernel_ms"] = (ends[g] - starts[g]) / MS
        pairs.append(row)
    write_csv(root / "a2a.csv", pairs)
    write_csv(
        root / "kernel_groups.csv",
        [
            dict(gpu=g, category=family, kernel=k, sum_ms=v / MS)
            for (g, family, k), v in details.most_common()
        ],
    )
    spans = [
        (min(a for a, b in steps[i]), max(b for a, b in steps[i])) for i in range(4)
    ]
    hi0, hi1, lo0, lo1 = spans[0][0], spans[1][1], spans[2][0], spans[3][1]

    def clip_to_gap(items):
        return (
            merged_ns(
                [(max(a, hi1), min(b, lo0)) for a, b in items if a < lo0 and b > hi1]
            )
            / MS
        )

    h2d = db.execute(
        """SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMCPY
                    WHERE start<? AND end>? AND copyKind=1""",
        (lo0, hi1),
    ).fetchall()

    def duration(tag):
        a, b = windows[0, tag]
        return (b - a) / MS

    wall = (t1 - t0) / MS
    denoise = duration("stage_denoising_stage")
    stages = dict(
        text=duration("stage_TextEncodingStage"),
        image=duration("stage_ImageVAEEncodingStage"),
        high=(hi1 - hi0) / MS,
        gap=(lo0 - hi1) / MS,
        low=(lo1 - lo0) / MS,
        decode_write=duration("stage_decoding_stage"),
    )
    stages["other"] = wall - sum(stages.values())
    output = dict(
        request=request,
        wall_ms=wall,
        denoise_ms=denoise,
        stages_ms=stages,
        steps_ms=[(b - a) / MS for a, b in spans],
        gap_h2d_ms=clip_to_gap(h2d),
        gap_cudaFree_ms=clip_to_gap([(a, b) for a, b, _ in frees]),
        free_by_tid_ms={
            str(tid): clip_to_gap([(a, b) for a, b, t in frees if t == tid])
            for tid in set(t for a, b, t in frees if a < lo0 and b > hi1)
        },
        kernel_ms=totals,
        a2a_ms={k: sum(row[k] for row in pairs) for k in pairs[0] if k.endswith("_ms")},
    )
    output["a2a_by_direction"] = {}
    for direction in ("QKV", "O"):
        part = [r for r in pairs if r["exchange"] == direction]
        output["a2a_by_direction"][direction] = {
            "last_arrivals": [
                sum(r[f"gpu{g}_early_ms"] == 0 for r in part) for g in range(4)
            ],
            "common_ms": sum(r["common_ms"] for r in part),
            "skew_ms": sum(r["skew_ms"] for r in part),
        }
    # Sensitivity analysis with a fixed reference rank. Other costs are held constant.
    bounds = []
    for g, tot in totals.items():
        blocks = dict(
            denoise=denoise,
            self_fp8=tot["self_fp8"],
            projections=tot["self_linear"] + tot["cross_linear"],
            ffn=tot["ffn"],
            projections_ffn=tot["self_linear"] + tot["cross_linear"] + tot["ffn"],
            a2a=tot["a2a"],
            gap=stages["gap"],
            decode_write=stages["decode_write"],
        )
        for k, duration_ms in blocks.items():
            inner = k != "decode_write"
            bounds.append(
                dict(
                    gpu=g,
                    component=k,
                    cost_ms=duration_ms,
                    frac_denoise=duration_ms / denoise if inner else None,
                    frac_e2e=duration_ms / wall,
                    denoise_cost_minus25pct=(
                        denoise / (denoise - duration_ms * 0.25) if inner else 1
                    ),
                    e2e_cost_minus25pct=wall / (wall - duration_ms * 0.25),
                    e2e_cost_half=wall / (wall - duration_ms * 0.5),
                    e2e_cost_zero=wall / (wall - duration_ms),
                )
            )
    write_csv(
        root / "amdahl.csv", sorted(bounds, key=lambda x: (x["gpu"], x["component"]))
    )
    print(json.dumps(output, indent=2))
    (root / "stage0.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    analyze(cli.parse_args().run)
