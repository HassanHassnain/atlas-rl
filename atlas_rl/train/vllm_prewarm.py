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

import time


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
