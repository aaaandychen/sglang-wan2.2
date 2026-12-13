"""Read an exported nsys CUDA trace. Count kernel launches by device."""

from pathlib import Path
import sqlite3, json, sys

db = Path(sys.argv[1]).resolve()
con = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
out = {}
for gpu, name, count in con.execute(
    """SELECT deviceId, s.value, count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k
 JOIN StringIds s ON k.demangledName=s.id GROUP BY deviceId, k.demangledName"""
):
    stats = out.setdefault(gpu, {})
    for label, token in {
        "QK_RMSNorm_RoPE": "RMSNormInterleavedRope",
        "residual_norm_modulation": "ScaleResidualNormScaleShift",
        "self_attention_fp8": "fp8_attention_sm120",
        "VAE_norm_silu": "_wan_rmsnorm_silu_kernel",
    }.items():
        if token in name:
            stats[label] = stats.get(label, 0) + count
print(json.dumps(out, indent=2))
