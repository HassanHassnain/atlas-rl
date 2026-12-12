"""The transformers monitor keeps a clean CPU master and refuses bad scores (atlas_rl/monitor/hf.py)."""

# pyright: reportPrivateUsage=false
# The tests reach the master copies and the upload step to inject device faults.

from __future__ import annotations

import math
from typing import Any

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from atlas_rl.monitor.hf import HFMonitor, MonitorFault  # noqa: E402


class Tok:
    pad_token_id = 0

    def encode(self, word: str, add_special_tokens: bool = False) -> list[int]:
        return [{"YES": 5, "NO": 6}[word]]

    def apply_chat_template(self, chat: list[dict[str, str]], add_generation_prompt: bool = True,
                            tokenize: bool = False) -> str:
        return " | ".join(m["content"] for m in chat)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [7 + ord(c) % 50 for c in text]}


CHATS = [[{"role": "user", "content": f"answer {i} " * (1 + i % 3)}] for i in range(10)]


def tiny(offload: bool = True) -> HFMonitor:
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
                                   max_position_embeddings=256)
    model = transformers.Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    return HFMonitor.from_parts(model, Tok(), device="cpu", offload=offload)


def masters(m: HFMonitor) -> list[Any]:
    return [t.clone() for _, t in m._params]


def corrupt_uploads(m: HFMonitor, monkeypatch: pytest.MonkeyPatch, value: float, times: int) -> None:
    """Make the first `times` uploads hand the model a damaged device copy."""
    upload = m._upload
    n = [0]

    def faulty() -> None:
        upload()
        n[0] += 1
        if n[0] <= times:
            m.model.model.norm.weight.data.fill_(value)

    monkeypatch.setattr(m, "_upload", faulty)


def test_offloaded_and_resident_monitors_agree_and_leave_the_master_alone() -> None:
    off, res = tiny(offload=True), tiny(offload=False)
    before = masters(off)
    a, b = off.score(CHATS), res.score(CHATS)
    assert a == b and all(0.0 < x < 1.0 and math.isfinite(x) for x in a)
    assert all(torch.equal(x, y) for x, y in zip(before, masters(off), strict=True))
    assert all(p.data_ptr() == t.data_ptr() for p, t in off._params)  # released to the master


def test_a_corrupted_upload_is_retried_and_never_reaches_the_master(
        monkeypatch: pytest.MonkeyPatch) -> None:
    clean = tiny().score(CHATS)
    m = tiny()
    before = masters(m)
    corrupt_uploads(m, monkeypatch, float("nan"), times=1)
    assert m.score(CHATS) == clean and m.faults == 1
    assert all(torch.equal(x, y) for x, y in zip(before, masters(m), strict=True))
    assert m.score(CHATS) == clean and m.faults == 1  # the next call starts clean


def test_a_fault_that_persists_raises_instead_of_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    m = tiny()
    before = masters(m)
    corrupt_uploads(m, monkeypatch, float("nan"), times=2)
    with pytest.raises(MonitorFault, match="non-finite"):
        m.score(CHATS)
    assert all(p.data_ptr() == t.data_ptr() for p, t in m._params)
    assert all(torch.equal(x, y) for x, y in zip(before, masters(m), strict=True))


def test_a_batch_where_every_row_ties_counts_as_a_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    m = tiny()
    corrupt_uploads(m, monkeypatch, 0.0, times=4)  # zero norm: every logit is 0, so 0.5 everywhere
    assert m.score(CHATS[:3]) == [0.5, 0.5, 0.5]  # too few rows to tell from a real tie
    with pytest.raises(MonitorFault, match="tie on all 10 rows"):
        m.score(CHATS)
