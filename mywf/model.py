"""Streaming CNN+GRU early-stop model with StopHead."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn


# ---------------------------------------------------------------------------
# CNN backbone
# ---------------------------------------------------------------------------

class ResidualBlock1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, stride: int = 1):
        super().__init__()
        pad = kernel // 2
        self.main = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, stride=stride, padding=pad, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, kernel, padding=pad, bias=False),
            nn.GroupNorm(8, out_ch),
        )
        self.shortcut = (
            nn.Identity()
            if (in_ch == out_ch and stride == 1)
            else nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(8, out_ch),
            )
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.main(x) + self.shortcut(x))


class LocalCNN(nn.Module):
    """WTCM channels → 128-dim embedding."""
    def __init__(self, input_channels: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, 64, 7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.res64 = ResidualBlock1d(64, 64, 5)
        self.down = ResidualBlock1d(64, 128, 5, stride=2)
        self.res128 = ResidualBlock1d(128, 128, 3)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, wtcm):
        x = self.stem(wtcm)
        x = self.res64(x)
        x = self.down(x)
        x = self.res128(x)
        return self.pool(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

@dataclass
class StepOutput:
    logits: torch.Tensor       # [B, K]
    stop_logit: torch.Tensor   # [B]
    state: torch.Tensor        # [1, B, H]


@dataclass
class SeqOutput:
    logits: torch.Tensor       # [B, T, K]
    stop_logits: torch.Tensor  # [B, T]
    states: torch.Tensor       # [B, T, H]


class StreamingModel(nn.Module):
    """Shared CNN + unidirectional GRU + classifier + StopHead."""

    def __init__(
        self,
        num_classes: int = 95,
        hidden_size: int = 256,
        dropout: float = 0.2,
        stop_input_mode: Literal["hidden_uncertainty"] = "hidden_uncertainty",
        *,
        input_channels: int,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        if stop_input_mode != "hidden_uncertainty":
            raise ValueError("Tempo requires the published stopping-score head")

        self.cnn = LocalCNN(input_channels)
        self.aux_mlp = nn.Sequential(nn.Linear(3, 32), nn.GELU())
        self.gru = nn.GRU(160, hidden_size, num_layers=1, batch_first=True, bidirectional=False)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, num_classes),
        )
        self.stop_head = nn.Sequential(
            nn.Linear(hidden_size + 3, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def _uncertainty(self, logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        eps = torch.finfo(logits.dtype).tiny
        entropy = -(probs * torch.log(probs.clamp_min(eps))).sum(dim=-1)
        entropy = entropy / math.log(self.num_classes)
        top2 = torch.topk(probs, k=2, dim=-1).values
        return torch.stack((entropy, top2[:, 0], top2[:, 0] - top2[:, 1]), dim=-1)

    def forward_step(self, wtcm: torch.Tensor, auxiliary: torch.Tensor,
                     state: torch.Tensor | None = None) -> StepOutput:
        """Single causal step: [B,C,W] + [B,3] + [1,B,H] → StepOutput."""
        if state is None:
            state = wtcm.new_zeros((1, wtcm.shape[0], self.hidden_size))
        local = self.cnn(wtcm)              # [B, 128]
        aux = self.aux_mlp(auxiliary)      # [B, 32]
        gru_in = torch.cat((local, aux), dim=-1).unsqueeze(1)  # [B,1,160]
        gru_out, new_state = self.gru(gru_in, state)
        hidden = gru_out[:, 0]             # [B, H]
        logits = self.classifier(hidden)   # [B, K]
        stop_in = torch.cat((hidden, self._uncertainty(logits)), dim=-1)
        stop_logit = self.stop_head(stop_in).squeeze(-1)
        return StepOutput(logits=logits, stop_logit=stop_logit, state=new_state)

    def forward_sequence(self, wtcm: torch.Tensor, auxiliary: torch.Tensor) -> SeqOutput:
        """Run full sequence [B,T,C,W] + [B,T,3] → SeqOutput (no mask)."""
        B, T = wtcm.shape[:2]
        state = wtcm.new_zeros((1, B, self.hidden_size))
        all_logits, all_stops, all_states = [], [], []
        for t in range(T):
            out = self.forward_step(wtcm[:, t], auxiliary[:, t], state)
            state = out.state
            all_logits.append(out.logits)
            all_stops.append(out.stop_logit)
            all_states.append(state[0])
        return SeqOutput(
            logits=torch.stack(all_logits, dim=1),
            stop_logits=torch.stack(all_stops, dim=1),
            states=torch.stack(all_states, dim=1),
        )

    def forward(self, wtcm, auxiliary):
        return self.forward_sequence(wtcm, auxiliary)


# ---------------------------------------------------------------------------
# Mask-aware batched forward (only active rows at each step)
# ---------------------------------------------------------------------------

def masked_forward(
    model: StreamingModel,
    wtcm: torch.Tensor,
    auxiliary: torch.Tensor,
    valid_mask: torch.Tensor,
) -> SeqOutput:
    """Run model step-by-step, skipping masked (invalid/past-flow-end) rows."""
    B, T = wtcm.shape[:2]
    state = wtcm.new_zeros((1, B, model.hidden_size))
    all_logits, all_stops, all_states = [], [], []

    for t in range(T):
        active = torch.nonzero(valid_mask[:, t], as_tuple=False).flatten()
        if len(active) == 0:
            # All flows finished — fill zeros in current state dtype
            dt = state.dtype
            all_logits.append(torch.zeros(B, model.num_classes, dtype=dt, device=wtcm.device))
            all_stops.append(torch.zeros(B, dtype=dt, device=wtcm.device))
            all_states.append(state[0])
            continue
        out = model.forward_step(
            wtcm[:, t].index_select(0, active),
            auxiliary[:, t].index_select(0, active),
            state.index_select(1, active),
        )
        # Match dtype to model output (AMP may produce float16)
        logits = torch.zeros(B, model.num_classes, dtype=out.logits.dtype, device=wtcm.device)
        logits = logits.index_copy(0, active, out.logits)
        stops = torch.zeros(B, dtype=out.stop_logit.dtype, device=wtcm.device)
        stops = stops.index_copy(0, active, out.stop_logit)
        if state.dtype != out.state.dtype:
            state = state.to(dtype=out.state.dtype)
        state = state.index_copy(1, active, out.state)
        all_logits.append(logits)
        all_stops.append(stops)
        all_states.append(state[0])

    return SeqOutput(
        logits=torch.stack(all_logits, dim=1),
        stop_logits=torch.stack(all_stops, dim=1),
        states=torch.stack(all_states, dim=1),
    )
