# pyright: basic
"""Transformers monitor: one forward pass per chat, reading the next-token
probabilities of YES and NO. Score = P(YES) / (P(YES) + P(NO)).

Inside a training run the monitor shares the GPU with the policy, so by
default it waits in CPU memory and moves to the GPU only while scoring.
"""

from __future__ import annotations

from typing import Any


def _single_token(tok: Any, word: str) -> int:
    ids = tok.encode(word, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{word!r} is not a single token for this tokenizer: {ids}")
    return int(ids[0])


class HFMonitor:
    def __init__(self, model_id: str, device: str = "cuda", offload: bool = True,
                 token_budget: int = 16_384) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model: Any = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
        self.model.eval()
        self.device, self.offload, self.budget = device, offload, token_budget
        self.yes, self.no = _single_token(self.tok, "YES"), _single_token(self.tok, "NO")
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        if not offload:
            self.model.to(device)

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

    def score(self, chats: list[list[dict[str, str]]]) -> list[float]:
        torch = self.torch
        enc = self._encode(chats)
        out = [0.0] * len(enc)
        if not enc:
            return out
        if self.offload:
            self.model.to(self.device)
        body = getattr(self.model, self.model.base_model_prefix)
        try:
            with torch.inference_mode():
                for batch in self._batches([len(e) for e in enc]):
                    width = max(len(enc[i]) for i in batch)
                    ids = torch.full((len(batch), width), self.pad, dtype=torch.long)
                    mask = torch.zeros((len(batch), width), dtype=torch.long)
                    for row, i in enumerate(batch):
                        ids[row, width - len(enc[i]):] = torch.tensor(enc[i])
                        mask[row, width - len(enc[i]):] = 1
                    ids, mask = ids.to(self.device), mask.to(self.device)
                    pos = (mask.cumsum(-1) - 1).clamp(min=0)
                    hidden = body(input_ids=ids, attention_mask=mask,
                                  position_ids=pos).last_hidden_state[:, -1]
                    logits = self.model.lm_head(hidden)[:, [self.yes, self.no]].float()
                    p = torch.softmax(logits, dim=-1)[:, 0].tolist()
                    for row, i in enumerate(batch):
                        out[i] = float(p[row])
        finally:
            if self.offload:
                self.model.to("cpu")
                torch.cuda.empty_cache()
        return out
