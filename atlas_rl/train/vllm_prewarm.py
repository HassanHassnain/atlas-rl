"""Fill vLLM's model-info cache before an engine starts.

vLLM inspects a model class in a subprocess that writes into a temporary
directory, then caches the result under VLLM_CACHE_ROOT/modelinfos. On the
NTFS-FUSE disks of the training machine, removing that temporary directory
occasionally fails with "Directory not empty" (a deleted file is still listed
for a moment), and vLLM then reports that the architecture "failed to be
inspected". Inspecting each architecture here, with retries, means the engine
later reads the cache and never takes that path.
"""

# pyright: basic
# Reaches into vLLM's model registry, which ships no usable type information.

from __future__ import annotations

import os
import time


def configure_env() -> None:
    """Settings that must be in place before vLLM is imported.

    The FlashInfer top-p/top-k sampler JIT-compiles with the system nvcc,
    which is CUDA 11.5 on the training machine and fails; vLLM's PyTorch
    sampler is used instead. FlashInfer's JIT workspace defaults to the home
    directory; it is moved into the cache directory of the workspace."""
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    cache = os.environ.get("XDG_CACHE_HOME")
    if cache:
        os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", cache)


def prewarm(model_id: str, attempts: int = 5) -> None:
    from transformers.models.auto.configuration_auto import AutoConfig
    from vllm.model_executor.models.registry import ModelRegistry

    archs = AutoConfig.from_pretrained(model_id).architectures or []
    for arch in archs:
        model = ModelRegistry.models.get(arch)
        if model is None:
            continue
        for i in range(attempts):
            try:
                model.inspect_model_cls()
                break
            except OSError as e:
                print(f"[prewarm] {arch}: attempt {i + 1} failed: {e}")
                time.sleep(2 * (i + 1))
