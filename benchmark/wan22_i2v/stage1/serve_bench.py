# SPDX-License-Identifier: Apache-2.0
"""Use the same harness as the FP8 baseline. No benchmark probe in workers."""

if __name__ == "__main__":
    from bench import main

    main(expected_self_backend="sparge_sm120")
