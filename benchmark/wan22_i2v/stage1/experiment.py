# SPDX-License-Identifier: Apache-2.0
"""Run an isolated experimental sweep. Production timing uses bench.py directly."""

import json
import os
from pathlib import Path


def paired_matrix(policy):
    """Compare uniform 45%, a time schedule, and that schedule with head budgets."""
    from itertools import permutations

    baseline = json.loads(Path(__file__).with_name("volume45.json").read_text())
    candidate = json.loads(policy.read_text())
    for cfg in (baseline, candidate):
        assert cfg["wan_tile"] == "volume" and cfg["wan_tile_start_step"] == 1
    uniform = dict(baseline, step_keep=candidate["step_keep"])
    variants = [
        ("headfixed", candidate),
        ("volume45", baseline),
        ("step_only", uniform),
    ]

    def make(i, j):
        name, settings = variants[j]
        return dict(name=name, case=f"i2v-{i:02d}", settings=settings)

    # Prime all three paths. Only bench.py's first request saves trajectories.
    matrix = [make(1, j) for j in range(3)]
    orders = list(permutations(range(3)))
    for repeat in range(2):
        for i in range(1, 11):
            order = orders[(i - 1) % len(orders)]
            if repeat:
                order = order[::-1]
            matrix.extend(make(i, j) for j in order)
    return matrix


def install():
    import msgspec
    import torch
    import torch.distributed as dist
    from sglang.multimodal_gen.runtime.layers.attention.backends import (
        subblock_sparse_attn as sb,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.sparge_sm120_attn import (
        MeanSimSchedule,
        SpargeSM120Backend,
        SpargeSM120Impl,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        get_forward_context,
    )
    from study import study

    out = Path(os.environ["WAN_STUDY"])
    variants = json.loads((out / "matrix.json").read_text())
    plans = []
    head_file = out / "heads.json"
    head_tables = json.loads(head_file.read_text()) if head_file.exists() else {}
    for v in variants:
        settings = dict(v.get("settings", {}))
        if "head_targets" in v:
            settings["head_blocks"] = head_tables[v["name"]]
        plans.append(msgspec.convert(settings, type=MeanSimSchedule))

    pv_rows = []

    class Probe(SpargeSM120Impl):
        def _run_pv(self, query, key, value, plan, *, threshold, counts=None):
            if not self.count_pv:
                return super()._run_pv(query, key, value, plan, threshold=threshold)
            assert plan.counts is None and query.shape[1] == 75600
            count = torch.empty(
                (*plan.index.shape[:3], 4), dtype=torch.int32, device=query.device
            )
            output = super()._run_pv(
                query, key, value, plan, threshold=threshold, counts=count
            )
            # The final Q64 block contains only one live warp.
            pv_rows.append(count.flatten(2)[0, :, :4725])
            if self.layer == 39 and self.last_step:
                assert len(pv_rows) == 120
                totals = torch.stack(pv_rows).sum(-1).cpu().tolist()
                pv_rows.clear()
                rank = dist.get_rank()
                with (out / f"pv-rank{rank}.jsonl").open("a") as f:
                    print(
                        json.dumps(
                            dict(
                                name=self.request_name,
                                rank=rank,
                                per_head_budget=plan.capacity * 4725,
                                per_head_executed=totals,
                            )
                        ),
                        file=f,
                    )
            return output

        def forward(self, query, key, value, attn_metadata):
            ctx = get_forward_context()
            name = Path(ctx.forward_batch.output_file_name).stem
            index = int(name.split("-")[0])
            row = variants[index]
            self.schedule = plans[index]
            step = int(ctx.current_timestep)
            self.count_pv = row.get("measure_pv", False)
            self.last_step = step == 3
            self.request_name = name
            if self.layer == 0:
                print("STUDY", name, row["name"], step, flush=True)
            if row["name"] == "audit":
                return study(
                    out,
                    name,
                    dist.get_rank(),
                    step,
                    self.layer,
                    (query, key, value),
                    self._run,
                )
            keep = self.schedule.budget(step, self.layer)
            if keep == 1.0:
                return super().forward(query, key, value, attn_metadata)
            if row["name"] in ("all-sage", "sage120"):
                g = (key.shape[1] + 63) // 64
                ids = torch.arange(g, device=query.device, dtype=torch.int32)
                table = (
                    ids.view(1, 1, 1, g).expand(1, query.shape[2], g, g).contiguous()
                )
                return sb._sm120_sage_fp8_sparse_attention(
                    query, key, value, table, g, self.softmax_scale
                )
            if row["name"] in ("subblock", "subblock120"):
                router = sb.SubBlockRouter(
                    n_k=4, n_q=4, block_size_k=64, budget_granularity=1
                )
                g = (key.shape[1] + 63) // 64
                budget = max(1, int(g * keep))
                p = router.route(query, key, 1 - (budget - 0.1) / g, self.softmax_scale)
                return sb._sm120_sage_fp8_sparse_attention(
                    query, key, value, p.index, p.topk, self.softmax_scale
                )
            return super().forward(query, key, value, attn_metadata)

    SpargeSM120Backend.get_impl_cls = staticmethod(lambda: Probe)


if __name__ == "__mp_main__":
    install()

if __name__ == "__main__":
    import argparse
    import sys

    from bench import main

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--matrix", type=Path)
    source.add_argument("--pair-heads", type=Path)
    opts, rest = parser.parse_known_args()
    variants = (
        paired_matrix(opts.pair_heads)
        if opts.pair_heads
        else json.loads(opts.matrix.read_text())
    )
    assert len(variants) >= 2 and variants[0]["case"] == variants[1]["case"]
    opts.run_dir.mkdir(parents=True, exist_ok=True)
    (opts.run_dir / "matrix.json").write_text(json.dumps(variants, indent=2))
    if any("head_targets" in v for v in variants):
        from head_budget import read, table

        audit = read(Path("/exp/stage1/study01"))
        targets = {
            v["name"]: v["head_targets"] for v in variants if "head_targets" in v
        }
        heads = {
            name: table(audit, steps)["head_blocks"] for name, steps in targets.items()
        }
        (opts.run_dir / "heads.json").write_text(json.dumps(heads))
    os.environ["WAN_STUDY"] = str(opts.run_dir)
    sys.argv = [
        sys.argv[0],
        "--run-dir",
        str(opts.run_dir),
        "--ids",
        ",".join(v["case"] for v in variants[1:]),
        "--repeat",
        "1",
        *rest,
    ]
    main(expected_self_backend="sparge_sm120")
