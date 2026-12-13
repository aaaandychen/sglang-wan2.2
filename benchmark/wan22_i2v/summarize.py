"""Summarize a kevin2 sweep and verify which outputs match the old dense case."""

import json
import re
import statistics
from pathlib import Path

root = Path("/exp/audit")
summary = []
for p in sorted(root.glob("*-20*")):
    if not (p / "run.log").exists():
        continue
    log = (p / "run.log").read_text(errors="replace")
    rows = (
        [json.loads(l) for l in (p / "times.jsonl").read_text().splitlines()]
        if (p / "times.jsonl").exists()
        else []
    )
    times = [r["wall"] for r in rows if not r["warmup"]]
    data = dict(
        run=p.name,
        exit=(p / "exit").read_text().strip() if (p / "exit").exists() else "pending",
        timed_s=times,
    )
    data.update(
        cache_hit_logged="reused request-local text K/V" in log,
        captures=re.findall(r"\[Diffusion BCG\] captured (\d+) segment", log),
        missed="serving signature MISSED" in log,
        fallback="using cuDNN SDPA for these calls" in log,
    )
    if times:
        data["mean_s"] = statistics.mean(times)
        data["max_s"] = max(times)
        data["peak_mb"] = max(r["peak_mb"] for r in rows if not r["warmup"])
        for stage in ["Denoising", "TextEncoding", "ImageVAEEncoding", "Decoding"]:
            samples = [
                float(t)
                for t in re.findall(
                    r"\[" + stage + r"Stage\] finished in ([.0-9]+) seconds", log
                )
            ]
            if len(samples) >= len(times):
                data[stage] = statistics.mean(samples[-len(times) :])
    if (p / "compare.json").exists():
        comp = json.loads((p / "compare.json").read_text())
        data["latent_mse"] = comp.get("latent_mse")
        data["pixel_mse"] = [v["pixel_mse"] for v in comp["videos"].values()]
    summary.append(data)
print(json.dumps(summary, indent=2))
