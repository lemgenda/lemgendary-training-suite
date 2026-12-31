"""Separate Buyer and Commander GRU actor-critic models for LemNet Admiral."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from training.envs.admiral_gym_env import (
    BUYER_BASKET_DIM,
    BUYER_BUY_CHOICES,
    BUYER_STATE_DIM,
    COMMANDER_STATE_DIM,
    NUM_ATTACKS,
    NUM_STRATEGIES,
    TRACK_COLS,
    TRACK_ROWS,
    UNIT_COLS,
    UNIT_ROWS,
)

MASK_NEG_INF = -1e9


@dataclass(frozen=True)
class AdmiralBuyerConfig:
    """Dimensions for :class:`AdmiralBuyerGRU`."""

    state_dim: int = BUYER_STATE_DIM
    basket_dim: int = BUYER_BASKET_DIM
    track_rows: int = TRACK_ROWS
    track_cols: int = TRACK_COLS
    num_strategies: int = NUM_STRATEGIES
    buy_choices: int = BUYER_BUY_CHOICES
    embed_dim: int = 128
    hidden_dim: int = 128


@dataclass(frozen=True)
class AdmiralCommanderConfig:
    """Dimensions for :class:`AdmiralCommanderGRU`."""

    state_dim: int = COMMANDER_STATE_DIM
    unit_rows: int = UNIT_ROWS
    unit_cols: int = UNIT_COLS
    num_attacks: int = NUM_ATTACKS
    track_rows: int = TRACK_ROWS
    track_cols: int = TRACK_COLS
    embed_dim: int = 128
    hidden_dim: int = 192


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mask invalid choices to ``-1e9`` while preserving gradient flow on valid entries."""
    return logits.masked_fill(mask <= 0.5, MASK_NEG_INF)


class TrackEncoder(nn.Module):
    """Encodes the ``[16, 12]`` 4-second player telemetry window into a fixed vector."""

    def __init__(self, track_cols: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(track_cols, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(out_dim, out_dim, batch_first=True)

    def forward(self, track: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, R, C]`` track tensor -> ``[B, out_dim]``."""
        feat = self.proj(track)
        _, h_last = self.gru(feat)
        return h_last.squeeze(0)


class AdmiralBuyerGRU(nn.Module):
    """Recurrent actor-critic for the LemNet Admiral Buyer (strategy + unit basket)."""

    def __init__(self, cfg: AdmiralBuyerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AdmiralBuyerConfig()
        c = self.cfg
        self.track_enc = TrackEncoder(c.track_cols, c.embed_dim // 2)
        self.state_enc = nn.Sequential(
            nn.Linear(c.state_dim + c.basket_dim, c.embed_dim),
            nn.LayerNorm(c.embed_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(c.embed_dim + c.embed_dim // 2, c.hidden_dim, batch_first=True)
        self.strategy_head = nn.Linear(c.hidden_dim, c.num_strategies)
        self.buy_head = nn.Linear(c.hidden_dim, c.buy_choices)
        self.value_head = nn.Linear(c.hidden_dim, 1)

    def forward(
        self,
        state: torch.Tensor,
        basket: torch.Tensor,
        track: torch.Tensor,
        h_in: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run ``[B, T, ...]`` sequences -> strategy/buy logits, value, and ``h_out``."""
        bsz, seq = state.shape[0], state.shape[1]
        if h_in is None:
            h_in = torch.zeros(1, bsz, self.cfg.hidden_dim, device=state.device, dtype=state.dtype)
        s_in = torch.cat([state, basket], dim=-1)
        s_emb = self.state_enc(s_in)
        t_flat = track.reshape(bsz * seq, self.cfg.track_rows, self.cfg.track_cols)
        t_emb = self.track_enc(t_flat).reshape(bsz, seq, -1)
        x = torch.cat([s_emb, t_emb], dim=-1)
        out, h_out = self.gru(x, h_in)
        return {
            "strategy_logits": self.strategy_head(out),
            "buy_logits": self.buy_head(out),
            "value": self.value_head(out).squeeze(-1),
            "h_out": h_out,
        }


class AdmiralBuyerOnnxWrapper(nn.Module):
    """Single-step stateless ONNX wrapper (batch size 1) for :class:`AdmiralBuyerGRU`."""

    def __init__(self, agent: AdmiralBuyerGRU) -> None:
        super().__init__()
        self.agent = agent

    def forward(
        self,
        state: torch.Tensor,
        basket: torch.Tensor,
        track: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Export contract: ``(state[1,31], basket[1,38], track[1,16,12], h_in[1,1,H])``."""
        out = self.agent(
            state.unsqueeze(1),
            basket.unsqueeze(1),
            track.unsqueeze(1),
            h_in=h_in,
        )
        return (
            out["strategy_logits"].squeeze(1),
            out["buy_logits"].squeeze(1),
            out["value"],
            out["h_out"],
        )


class AdmiralCommanderGRU(nn.Module):
    """Recurrent actor-critic for the LemNet Admiral Commander (per-unit orders + reserve)."""

    def __init__(self, cfg: AdmiralCommanderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AdmiralCommanderConfig()
        c = self.cfg
        self.track_enc = TrackEncoder(c.track_cols, c.embed_dim // 2)
        self.state_enc = nn.Sequential(
            nn.Linear(c.state_dim, c.embed_dim),
            nn.LayerNorm(c.embed_dim),
            nn.SiLU(),
        )
        self.unit_enc = nn.Sequential(
            nn.Linear(c.unit_cols, c.embed_dim),
            nn.LayerNorm(c.embed_dim),
            nn.SiLU(),
            nn.Linear(c.embed_dim, c.embed_dim),
            nn.LayerNorm(c.embed_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(c.embed_dim * 2 + c.embed_dim // 2, c.hidden_dim, batch_first=True)
        # Per-unit decoder fuses unit embedding + recurrent global context
        dec_in = c.unit_cols + c.embed_dim + c.hidden_dim
        self.unit_dec = nn.Sequential(
            nn.Linear(dec_in, c.embed_dim),
            nn.LayerNorm(c.embed_dim),
            nn.SiLU(),
        )
        self.go_head = nn.Linear(c.embed_dim, 1)
        self.xy_head = nn.Linear(c.embed_dim, 2)
        self.hold_head = nn.Linear(c.embed_dim, 1)
        self.attack_head = nn.Linear(c.embed_dim, c.num_attacks)
        self.reserve_head = nn.Linear(c.hidden_dim, 1)
        self.value_head = nn.Linear(c.hidden_dim, 1)

    def forward(
        self,
        state: torch.Tensor,
        units: torch.Tensor,
        unit_mask: torch.Tensor,
        track: torch.Tensor,
        h_in: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run ``[B, T, ...]`` sequences -> per-unit order heads, reserve, value, ``h_out``."""
        bsz, seq = state.shape[0], state.shape[1]
        if h_in is None:
            h_in = torch.zeros(1, bsz, self.cfg.hidden_dim, device=state.device, dtype=state.dtype)
        u_emb = self.unit_enc(units)  # [B, T, 15, E]
        u_pool = (u_emb * unit_mask.unsqueeze(-1)).sum(dim=2) / (
            unit_mask.unsqueeze(-1).sum(dim=2).clamp(min=1.0)
        )
        t_emb = self.track_enc(
            track.reshape(bsz * seq, self.cfg.track_rows, self.cfg.track_cols)
        ).reshape(bsz, seq, -1)

        ctx, h_out = self.gru(torch.cat([self.state_enc(state), u_pool, t_emb], dim=-1), h_in)
        dec_feat = self.unit_dec(
            torch.cat(
                [units, u_emb, ctx.unsqueeze(2).expand(-1, -1, self.cfg.unit_rows, -1)],
                dim=-1,
            )
        )
        return {
            "go_logit": self.go_head(dec_feat).squeeze(-1),
            "xy": torch.tanh(self.xy_head(dec_feat)),
            "hold_logit": self.hold_head(dec_feat).squeeze(-1),
            "attack_logits": self.attack_head(dec_feat),
            "reserve_logit": self.reserve_head(ctx).squeeze(-1),
            "value": self.value_head(ctx).squeeze(-1),
            "h_out": h_out,
        }


class AdmiralCommanderOnnxWrapper(nn.Module):
    """Single-step stateless ONNX wrapper (batch size 1) for :class:`AdmiralCommanderGRU`."""

    def __init__(self, agent: AdmiralCommanderGRU) -> None:
        super().__init__()
        self.agent = agent

    def forward(
        self,
        state: torch.Tensor,
        units: torch.Tensor,
        unit_mask: torch.Tensor,
        track: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Export contract for one commander decision (0.25s game tick)."""
        out = self.agent(
            state.unsqueeze(1),
            units.unsqueeze(1),
            unit_mask.unsqueeze(1),
            track.unsqueeze(1),
            h_in=h_in,
        )
        return (
            out["go_logit"].squeeze(1),
            out["xy"].squeeze(1),
            out["hold_logit"].squeeze(1),
            out["attack_logits"].squeeze(1),
            out["reserve_logit"],
            out["value"],
            out["h_out"],
        )


class LemNetAdmiralModel(nn.Module):
    """Combined Buyer + Commander bundle for registry factory and parameter accounting."""

    def __init__(
        self,
        buyer_cfg: AdmiralBuyerConfig | None = None,
        commander_cfg: AdmiralCommanderConfig | None = None,
    ) -> None:
        super().__init__()
        self.buyer = AdmiralBuyerGRU(buyer_cfg)
        self.commander = AdmiralCommanderGRU(commander_cfg)

    def forward(self, *args: object, **kwargs: object) -> None:
        """Reject direct calls; invoke ``self.buyer`` or ``self.commander`` explicitly."""
        raise NotImplementedError("Use LemNetAdmiralModel.buyer or .commander directly.")
