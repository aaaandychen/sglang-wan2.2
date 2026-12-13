"""Test hypotheses against a single four-step, Ulysses-4 Wan I2V Nsight trace."""

import argparse
import csv
import json
import re
import sqlite3
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from profile_report import merged_ns, write_csv, MS


def load(root):
    db = sqlite3.connect(
        (root / "trace.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    nvtx = db.execute("""SELECT n.start,n.end,n.globalTid,coalesce(n.text,s.value)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
            WHERE n.end>n.start ORDER BY n.start""").fetchall()
    ((start, end, _, _),) = [v for v in nvtx if (v[3] or "").startswith("wan_request/")]
    by_thread = defaultdict(list)
    for a, b, tid, name in nvtx:
        if (
            start <= a < b <= end
            and name
            and name.startswith(
                ("ImageVAEEncodingStage.vae.encoder", "decoding_stage.vae.decoder")
            )
        ):
            by_thread[tid].append((a, b, name))
    runtime = {
        (tid & ~0xFFFFFF, key): (tid, t)
        for t, tid, key in db.execute(
            "SELECT start,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start>=? AND start<?",
            (start, end),
        )
    }
    names = dict(db.execute("SELECT id,value FROM StringIds"))
    kernels = defaultdict(list)
    for a, b, gpu, pid, key, n in db.execute(
        """SELECT start,end,deviceId,globalPid,correlationId,shortName
            FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND start<? ORDER BY start""",
        (start, end),
    ):
        tid, t = runtime[pid, key]
        kernels[gpu].append((a, b, names[n], tid, t))
    assert set(kernels) == set(range(4))
    return db, start, end, by_thread, kernels


def analyze(root):
    db, S, E, by_thread, kernels = load(root)
    launch_files = list(root.glob("*.launches.csv"))
    assert len(launch_files) == 1
    with launch_files[0].open() as f:
        denoise = {
            int(x["gpu"]): (
                S + round(float(x["first_gpu_ms"]) * MS),
                S + round(float(x["last_gpu_ms"]) * MS),
            )
            for x in csv.DictReader(f)
            if x["nvtx"] == "stage_denoising_stage"
        }
    data = {}
    for gpu, events in kernels.items():
        left, right = denoise[gpu]
        attn = [
            (a, b)
            for a, b, k, _, _ in events
            if left <= a < right and "fp8_attention" in k
        ]
        comm = [
            (a, b)
            for a, b, k, _, _ in events
            if left <= a < right and k.startswith("ncclDevKernel_SendRecv")
        ]
        assert len(attn) == 160 and len(comm) == 320
        for i, (a, b) in enumerate(attn):
            assert comm[2 * i][1] <= a < b <= comm[2 * i + 1][0]
        data[gpu] = (attn, comm)
    detail = []
    for i in range(160):
        row = {"step": i // 40 + 1, "layer": i % 40}
        for g in range(4):
            attn, comm = data[g]
            a, b = attn[i]
            row[f"qkv_end_{g}"] = (comm[2 * i][1] - S) / MS
            row[f"fa_{g}"] = (b - a) / MS
            row[f"o_start_{g}"] = (comm[2 * i + 1][0] - S) / MS
            row[f"pre_{g}"] = (a - comm[2 * i][1]) / MS
            row[f"post_{g}"] = (comm[2 * i + 1][0] - b) / MS
        row["fa_delta"] = row["fa_0"] - row["fa_1"]
        row["arrival_delta"] = row["o_start_0"] - row["o_start_1"]
        row["residual"] = row["arrival_delta"] - row["fa_delta"]
        row["slowest_fa"] = max(range(4), key=lambda g: row[f"fa_{g}"])
        row["last_o"] = max(range(4), key=lambda g: row[f"o_start_{g}"])
        row["spread"] = max(row[f"fa_{g}"] for g in range(4)) - min(
            row[f"fa_{g}"] for g in range(4)
        )
        orig = max(row[f"o_start_{g}"] for g in range(4))
        for mode in ("fastest", "average", "only0"):
            best = min(row[f"fa_{g}"] for g in range(4))
            target = (
                st.mean(row[f"fa_{g}"] for g in range(4)) if mode == "average" else best
            )
            row[mode + "_advance"] = orig - max(
                (
                    row[f"o_start_{g}"] - row[f"fa_{g}"] + target
                    if mode != "only0" or g == 0
                    else row[f"o_start_{g}"]
                )
                for g in range(4)
            )
        detail.append(row)
    write_csv(root / "layer_pairing.csv", detail)
    result = {}
    for i in range(5):
        subset = [x for x in detail if not i or x["step"] == i]
        vals = lambda k: [r[k] for r in subset]
        result[f"step{i or '_all'}"] = dict(
            fa_ms=[sum(vals(f"fa_{g}")) for g in range(4)],
            slowest=Counter(vals("slowest_fa")),
            last_o=Counter(vals("last_o")),
            matches=sum(r["last_o"] == r["slowest_fa"] for r in subset),
            fa_gap_ms=sum(vals("fa_delta")),
            o_gap_ms=sum(vals("arrival_delta")),
            abs_residual_avg_ms=st.mean(map(abs, vals("residual"))),
            corr=st.correlation(vals("fa_delta"), vals("arrival_delta")),
            advance_ms={
                m: sum(vals(m + "_advance")) for m in ("fastest", "average", "only0")
            },
        )
    # Identify the FP32 parameter payload by matching both byte sizes and counts.
    expected = Counter({4006: 1, 192: 24, 160: 72, 64: 24})
    result["copies"] = {}
    for gpu in range(4):
        copies = list(
            db.execute(
                """SELECT start,end,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
                   WHERE deviceId=? AND start>=? AND start<? ORDER BY start""",
                (gpu, S, denoise[gpu][0]),
            )
        )
        for kind in (1, 2):
            block = [
                (a, b, size)
                for a, b, k, size in copies
                if k == kind and size / 2**20 in expected
            ]
            assert Counter(x[2] / 2**20 for x in block) == expected
            result["copies"][f"gpu{gpu}_{kind}"] = dict(
                first_ms=(block[0][0] - S) / MS,
                last_ms=(block[-1][1] - S) / MS,
                active_ms=merged_ns([(a, b) for a, b, _ in block]) / MS,
                total_mib=sum(s for _, _, s in block) / 2**20,
            )
    # Attribute kernels to the VAE submodule that launched them, rather than CPU time windows.
    groups = defaultdict(list)
    chunkparts = defaultdict(list)
    parts = defaultdict(list)
    examples = {}
    for gpu, events in kernels.items():
        for tid, scopes in by_thread.items():
            idx = 0
            stack = []
            for a, b, k, t in sorted(
                ((a, b, k, t) for a, b, k, worker, t in events if worker == tid),
                key=lambda x: x[3],
            ):
                while idx < len(scopes) and scopes[idx][0] <= t:
                    stack.append(scopes[idx])
                    idx += 1
                stack = [v for v in stack if t < v[1]]
                if not stack:
                    continue
                outer = stack[0][2]
                stage = "encode" if "vae.encoder" in outer else "decode"
                chunk = stack[0][0]
                groups[gpu, stage, chunk].append((a, b, k))
                path = stack[-1][2].split(" in=")[0].split(".")[3:]
                key = (
                    ".".join(
                        path[:2]
                        if path and path[0] in ("up_blocks", "down_blocks")
                        else path[:1]
                    )
                    or "other"
                )
                parts[gpu, stage, key].append((a, b, k))
                chunkparts[gpu, stage, chunk, key].append((a, b, k))
                if "conv" in stack[-1][2]:
                    examples.setdefault((gpu, stage, key), stack[-1][2][:135])

    def summarize(group):
        intervals = [(a, b) for a, b, k in group]
        conv = [(a, b) for a, b, k in group if "xmma_fprop" in k]
        return dict(
            first_ms=(min(a for a, b in intervals) - S) / MS,
            last_ms=(max(b for a, b in intervals) - S) / MS,
            active_ms=merged_ns(intervals) / MS,
            conv_ms=merged_ns(conv) / MS,
            n=len(group),
        )

    chunks = []
    modules = []
    for g in range(4):
        for kind in ("encode", "decode"):
            seq = sorted(k for k in groups if k[0] == g and k[1] == kind)
            assert len(seq) == 21, (g, kind, len(seq))
            chunks.extend(
                dict(gpu=g, stage=kind, chunk=i, **summarize(groups[key]))
                for i, key in enumerate(seq)
            )
            for key in sorted(k for k in parts if k[0] == g and k[1] == kind):
                modules.append(
                    dict(
                        gpu=g,
                        stage=kind,
                        module=key[2],
                        example=examples.get(key, ""),
                        **summarize(parts[key]),
                    )
                )
    prefix = []
    for g in range(4):
        enc = sorted(k[2] for k in groups if k[:2] == (g, "encode"))
        for i, ts in enumerate(enc):
            sub = [
                e
                for name in ("conv_in", *(f"down_blocks.{n}" for n in range(5)))
                for e in chunkparts[g, "encode", ts, name]
            ]
            prefix.append(
                dict(
                    gpu=g,
                    chunk=i,
                    first_frame=max(0, 4 * i - 3),
                    last_frame=4 * i,
                    **summarize(sub),
                )
            )
    write_csv(root / "encoder_prefix.csv", prefix)
    result["prefix_replay_ms"] = [
        sum(x["active_ms"] for x in prefix if x["gpu"] == g and x["chunk"] >= 6)
        for g in range(4)
    ]
    write_csv(root / "vae_chunks.csv", chunks)
    write_csv(root / "vae_modules.csv", modules)
    for kind in ("encode", "decode"):
        ranks = [r for r in chunks if r["stage"] == kind and r["gpu"] == 0]
        result[kind] = dict(
            first_ms=ranks[0]["first_ms"],
            last_ms=ranks[-1]["last_ms"],
            first_active=ranks[0]["active_ms"],
            rest_active=sum(r["active_ms"] for r in ranks[1:]),
            tail_mean=st.mean(r["active_ms"] for r in ranks[1:]),
        )
    baseline = root.parent / "layer-20261213T082154"
    if (baseline / "times.jsonl").exists():
        runs = [
            json.loads(l) for l in (baseline / "times.jsonl").read_text().splitlines()
        ]
        stages = defaultdict(list)
        for s, t in re.findall(
            r"\[(\w+Stage)\] finished in ([0-9.]+) seconds",
            (baseline / "run.log").read_text(errors="replace"),
        ):
            stages[s].append(float(t))
        assert len(stages) == 7
        summary = {}
        for k, times in dict(stages, generate=[r["wall"] for r in runs]).items():
            assert len(times) == len(runs)
            sample = [t for t, r in zip(times, runs) if not r["warmup"]]
            summary[k] = dict(
                n=len(sample),
                mean=st.mean(sample),
                sd=st.stdev(sample),
                lo=min(sample),
                hi=max(sample),
            )
        hot = [i for i,r in enumerate(runs) if not r["warmup"]]
        by_request = [dict(name=runs[i]["name"],wall=runs[i]["wall"],
                           **{s:ts[i] for s,ts in stages.items()}) for i in hot]
        write_csv(root / "baseline_requests.csv",by_request)
        result["unprofiled_seconds"] = summary
    (root / "diagnosis.json").write_text(json.dumps(result, indent=2))
    print(result["step_all"], result["encode"], result["decode"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    analyze(parser.parse_args().run)
