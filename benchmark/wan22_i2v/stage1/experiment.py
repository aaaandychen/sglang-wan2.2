# SPDX-License-Identifier: Apache-2.0
"""Run an isolated experimental sweep. Production timing uses bench.py directly."""

import json
import os
from pathlib import Path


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
    plans = [
        msgspec.convert(v.get("settings", {}), type=MeanSimSchedule) for v in variants
    ]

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
    parser.add_argument("--matrix", type=Path, required=True)
    opts, rest = parser.parse_known_args()
    variants = json.loads(opts.matrix.read_text())
    assert len(variants) >= 2 and variants[0]["case"] == variants[1]["case"]
    opts.run_dir.mkdir(parents=True, exist_ok=True)
    (opts.run_dir / "matrix.json").write_text(json.dumps(variants, indent=2))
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
