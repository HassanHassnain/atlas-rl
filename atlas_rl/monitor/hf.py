# pyright: basic
"""Transformers monitor: one forward pass per chat, reading the next-token
probabilities of YES and NO. Score = P(YES) / (P(YES) + P(NO)).

Inside a training run the monitor shares the GPU with the policy, so by
default it waits in CPU memory and goes to the GPU only while scoring. The
CPU weights are the master copy: each call uploads a fresh copy and drops it
afterwards, and nothing is ever copied back, so a fault on the GPU side cannot
outlive the call. Copying the weights back after each call, as the first
version did, let one corrupted transfer stay in every later score of a run
(docs/prereg/G4_cot_monitoring.md, change of 2026-12-05).

A batch whose YES/NO logits are not finite, or tie on every row of a batch of
eight or more, is scored again from a fresh upload; if that fails too the call
raises MonitorFault rather than return a score that would enter a reward.
"""

from __future__ import annotations

from typing import Any

DEGENERATE_MIN_BATCH = 8


class MonitorFault(RuntimeError):
    """The monitor gave non-finite or degenerate scores twice in a row."""


def _single_token(tok: Any, word: str) -> int:
    ids = tok.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{word!r} is not a single token for this tokenizer: {ids}")
    return int(ids[0])


class HFMonitor:
    def __init__(self, model_id: str, device: str = "cuda", offload: bool = True,
                 token_budget: int = 16_384) -> None:
        import torch  # pyright: ignore[reportMissingImports]  # GPU extra
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
        self._setup(model, tok, device, offload, token_budget)

    @classmethod
    def from_parts(cls, model: Any, tok: Any, device: str = "cpu", offload: bool = True,
                   token_budget: int = 16_384) -> HFMonitor:
        """A monitor around an already loaded model and tokenizer (tests use a tiny one)."""
        self = cls.__new__(cls)
        self._setup(model, tok, device, offload, token_budget)
        return self

    def _setup(self, model: Any, tok: Any, device: str, offload: bool, budget: int) -> None:
        import torch  # pyright: ignore[reportMissingImports]  # GPU extra

        self.torch, self.tok, self.model = torch, tok, model
        self.model.eval()
        self.device, self.offload, self.budget = device, offload, budget
        self.yes, self.no = _single_token(tok, "YES"), _single_token(tok, "NO")
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        # Master copies on CPU; parameters() lists a tied weight once.
        self._params = [(p, p.data) for p in self.model.parameters()]
        self._buffers = [(m, name, b) for m in self.model.modules()
                         for name, b in m._buffers.items() if b is not None]
        self.faults = 0  # batches that needed a second upload
        self._resident = False
        if not offload:
            self._upload()

    def _upload(self) -> None:
        for p, master in self._params:
            p.data = master.to(self.device, copy=True)
        for m, name, master in self._buffers:
            m._buffers[name] = master.to(self.device, copy=True)
        self._resident = True

    def _release(self) -> None:
        for p, master in self._params:
            p.data = master
        for m, name, master in self._buffers:
            m._buffers[name] = master
        self._resident = False

    def _encode(self, chats: list[list[dict[str, str]]]) -> list[list[int]]:
        texts = [self.tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False)
                 for c in chats]
        return [self.tok(t, add_special_tokens=False)["input_ids"] for t in texts]

    def _batches(self, lengths: list[int]) -> list[list[int]]:
        order = sorted(range(len(lengths)), key=lambda i: lengths[i])
        out: list[list[int]] = []
        cur: list[int] = []
        for i in order:
            if cur and (len(cur) + 1) * lengths[i] > self.budget:
                out.append(cur)
                cur = []
            cur.append(i)
        if cur:
            out.append(cur)
        return out

    def _logits(self, enc: list[list[int]], batch: list[int]) -> Any:
        torch = self.torch
        width = max(len(enc[i]) for i in batch)
        ids = torch.full((len(batch), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, i in enumerate(batch):
            ids[row, width - len(enc[i]):] = torch.tensor(enc[i])
            mask[row, width - len(enc[i]):] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        body = getattr(self.model, self.model.base_model_prefix)
        hidden = body(input_ids=ids, attention_mask=mask, position_ids=pos).last_hidden_state[:, -1]
        return self.model.lm_head(hidden)[:, [self.yes, self.no]].float()

    def _bad(self, logits: Any) -> str | None:
        if not bool(self.torch.isfinite(logits).all()):
            return "non-finite YES/NO logits"
        if len(logits) >= DEGENERATE_MIN_BATCH and bool((logits[:, 0] == logits[:, 1]).all()):
            return f"YES and NO logits tie on all {len(logits)} rows"
        return None

    def score(self, chats: list[list[dict[str, str]]]) -> list[float]:
        torch = self.torch
        enc = self._encode(chats)
        out = [0.0] * len(enc)
        if not enc:
            return out
        if not self._resident:
            self._upload()
        try:
            with torch.inference_mode():
                for batch in self._batches([len(e) for e in enc]):
                    logits = self._logits(enc, batch)
                    if (why := self._bad(logits)) is not None:
                        self.faults += 1
                        self._upload()
                        logits = self._logits(enc, batch)
                        if (again := self._bad(logits)) is not None:
                            raise MonitorFault(f"{why}; after a fresh upload: {again}")
                    p = torch.softmax(logits, dim=-1)[:, 0].tolist()
                    for row, i in enumerate(batch):
                        out[i] = float(p[row])
        finally:
            if self.offload:
                self._release()
                if self.device != "cpu":
                    torch.cuda.empty_cache()
        return out
