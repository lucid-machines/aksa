"""Self-contained uint16 binary shard sampler for Aksa benchmark scripts."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch


class _DomainBalancedShardSampler:
    """Zero-RAM, zero-page-cache domain-weighted seek+read shard sampler."""

    def __init__(
        self,
        shard_specs: list[str] | str,
        seq_len: int,
        vocab_size: int,
        *,
        seed: int = 42,
        allow_synthetic_fallback: bool = False,
        val_reserve_tokens: int = 65536,
    ) -> None:
        self.seq_len = int(seq_len)
        self.vocab_size = int(vocab_size)
        self.rng = random.Random(int(seed))
        self.val_reserve_tokens = max(0, int(val_reserve_tokens))
        self.shard_lens: dict[Path, int] = {}
        self.domains: list[tuple[str, float, list[Path]]] = []

        raw_specs = [shard_specs] if isinstance(shard_specs, str) else list(shard_specs)
        parsed_entries: list[str] = []
        for item in raw_specs:
            for part in str(item).split(","):
                part_s = part.strip()
                if part_s:
                    parsed_entries.append(part_s)

        for entry in parsed_entries:
            if ":" in entry and not Path(entry).exists():
                dir_str, w_str = entry.rsplit(":", 1)
                try:
                    weight = max(1e-6, float(w_str))
                except ValueError:
                    dir_str, weight = entry, 1.0
            else:
                dir_str, weight = entry, 1.0
            d_path = Path(dir_str.strip())
            if d_path.is_dir():
                found = sorted(d_path.glob("shard_*.bin"))
                if found:
                    self.domains.append((str(d_path), weight, found))

        if not self.domains and not allow_synthetic_fallback:
            raise FileNotFoundError(
                f"No shard_*.bin files found in any configured --shard_dirs: {parsed_entries!r}. "
                "Pass --allow_synthetic_fallback only for synthetic tests."
            )

        total_w = sum(w for _, w, _ in self.domains)
        self.domain_weights = [w / total_w for _, w, _ in self.domains] if total_w > 0 else []

    def _shard_len(self, path: Path) -> int:
        n_tok = self.shard_lens.get(path)
        if n_tok is None:
            n_tok = int(path.stat().st_size // 2)
            self.shard_lens[path] = n_tok
        return n_tok

    @staticmethod
    def _read_window(path: Path, start: int, length: int) -> torch.Tensor:
        with open(path, "rb") as fp:
            fp.seek(int(start) * 2)
            raw = fp.read(int(length) * 2)
        arr = np.frombuffer(raw, dtype=np.uint16).astype(np.int64)
        return torch.from_numpy(arr)

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.domains:
            tokens = torch.randint(0, self.vocab_size, (batch_size, self.seq_len + 1), device=device, dtype=torch.long)
            return tokens[:, :-1], tokens[:, 1:]
        rows = []
        for _ in range(batch_size):
            _, _, shard_list = self.rng.choices(self.domains, weights=self.domain_weights, k=1)[0]
            path = self.rng.choice(shard_list)
            s_len = self._shard_len(path)
            reserve = self.val_reserve_tokens if s_len > (self.val_reserve_tokens + self.seq_len + 1024) else 0
            max_start = max(1, s_len - reserve - (self.seq_len + 1))
            start = self.rng.randint(0, max_start - 1)
            seg = self._read_window(path, start, self.seq_len + 1)
            rows.append(seg.clamp(min=0, max=self.vocab_size - 1))
        batch = torch.stack(rows, dim=0).to(device=device)
        return batch[:, :-1], batch[:, 1:]

    def sample_val_batches(
        self,
        n_batches: int,
        batch_size: int,
        device: torch.device,
        *,
        seed: int = 999,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Build deterministic holdout validation batches from shard tail windows."""
        vrng = random.Random(int(seed))
        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        if not self.domains:
            for _ in range(max(1, int(n_batches))):
                toks = torch.randint(0, self.vocab_size, (batch_size, self.seq_len + 1), device=device, dtype=torch.long)
                batches.append((toks[:, :-1], toks[:, 1:]))
            return batches

        for b_i in range(max(1, int(n_batches))):
            rows = []
            for r_j in range(batch_size):
                dom_idx = (b_i * batch_size + r_j) % len(self.domains)
                _, _, shard_list = self.domains[dom_idx]
                path = shard_list[(b_i + r_j) % len(shard_list)]
                s_len = self._shard_len(path)
                min_tail = max(0, s_len - max(self.val_reserve_tokens, self.seq_len + 2))
                max_tail = max(min_tail, s_len - (self.seq_len + 1))
                start = vrng.randint(min_tail, max_tail) if max_tail > min_tail else 0
                seg = self._read_window(path, start, self.seq_len + 1)
                rows.append(seg.clamp(min=0, max=self.vocab_size - 1))
            batch = torch.stack(rows, dim=0).to(device=device)
            batches.append((batch[:, :-1], batch[:, 1:]))
        return batches
