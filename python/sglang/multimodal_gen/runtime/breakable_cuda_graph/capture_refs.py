# SPDX-License-Identifier: Apache-2.0
"""Keep external CUDA graph operands alive for exactly one capture entry."""

from contextlib import contextmanager
from contextvars import ContextVar

_capture_refs: ContextVar[list | None] = ContextVar("diffusion_capture_refs", default=None)


@contextmanager
def capture_refs_scope(refs: list):
    token = _capture_refs.set(refs)
    try:
        yield
    finally:
        _capture_refs.reset(token)


def retain_capture_inputs(*tensors) -> None:
    refs = _capture_refs.get()
    if refs is not None:
        refs.extend(tensors)
