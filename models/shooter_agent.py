"""Recurrent Actor-Critic agent (Encoder + GRU) for StarEaterRetro top-down shooter."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

SHOOTER_ROLES: tuple[str, ...] = (
    "campaign",
    "autopilot",
    "shepherd",
    "ant",
    "hunter",
    "assassin",
    "admiral",
)
ROLE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(SHOOTER_ROLES)}


@dataclass(frozen=True)
class ShooterAgentConfig:
    """Dimensions and head configuration for :class:`ShooterAgentGRU`."""

    ego_dim: int = 16
    entity_dim: int = 8
    max_entities: int = 32
    embed_dim: int = 128
    hidden_dim: int = 256
    num_move_actions: int = 9
    num_roles: int = len(SHOOTER_ROLES)
    role_emb_dim: int = 16
    num_admiral_orders: int = 6


class ShooterAgentGRU(nn.Module):
    """Entity-set encoder + 1-layer GRU temporal memory + multi-head Actor-Critic.

    Accepts player-relative ego features ``ego [B, T, ego_dim]`` and entity sets
    ``entities [B, T, K, entity_dim]`` with optional ``entity_mask [B, T, K]``
    and episode boundary ``done [B, T]``. Returns multi-head policy outputs,
    state value, and next GRU hidden state ``h_out [1, B, hidden_dim]``.
    """

    def __init__(self, cfg: ShooterAgentConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ShooterAgentConfig()
        c = self.cfg

        self.role_emb = nn.Embedding(c.num_roles, c.role_emb_dim)
        self.ego_encoder = nn.Sequential(
            nn.Linear(c.ego_dim + c.role_emb_dim, c.embed_dim),
            nn.LayerNorm(c.embed_dim),
            nn.SiLU(),
        )
        self.entity_encoder = nn.Sequential(
            nn.Linear(c.entity_dim, c.embed_dim),
            nn.LayerNorm(c.embed_dim),
            nn.SiLU(),
            nn.Linear(c.embed_dim, c.embed_dim),
            nn.SiLU(),
        )
        self.entity_attn = nn.Linear(c.embed_dim, 1)
        self.fusion = nn.Sequential(
            nn.Linear(c.embed_dim * 2, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=c.hidden_dim,
            hidden_size=c.hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.move_head = nn.Linear(c.hidden_dim, c.num_move_actions)
        self.aim_head = nn.Linear(c.hidden_dim, 2)
        self.fire_head = nn.Linear(c.hidden_dim, 1)
        self.dash_head = nn.Linear(c.hidden_dim, 1)
        self.admiral_head = nn.Linear(c.hidden_dim, c.num_admiral_orders)
        self.value_head = nn.Linear(c.hidden_dim, 1)
        self._init_orthogonal()

    def _init_orthogonal(self) -> None:
        """Apply PPO orthogonal initialization with 0.01 policy-head scaling."""
        for module in (self.ego_encoder, self.entity_encoder, self.fusion):
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
                    nn.init.constant_(layer.bias, 0.0)
        for head in (
            self.move_head,
            self.aim_head,
            self.fire_head,
            self.dash_head,
            self.admiral_head,
        ):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.constant_(head.bias, 0.0)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.constant_(self.value_head.bias, 0.0)

    def _encode_step(
        self,
        ego: torch.Tensor,
        entities: torch.Tensor,
        entity_mask: torch.Tensor | None = None,
        role_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode role-conditioned ego + attention-pooled entity set into ``[B, T, H]``."""
        if role_id is None:
            role_id = torch.zeros(ego.shape[:2], dtype=torch.long, device=ego.device)
        r_emb = self.role_emb(role_id.clamp(0, self.cfg.num_roles - 1))
        ego_feat = self.ego_encoder(torch.cat([ego, r_emb], dim=-1))  # [B, T, E]
        ent_feat = self.entity_encoder(entities)  # [B, T, K, E]
        attn_logits = self.entity_attn(ent_feat).squeeze(-1)  # [B, T, K]
        if entity_mask is not None:
            valid = entity_mask > 0.5
            attn_logits = attn_logits.masked_fill(~valid, -1e9)
            weights = torch.softmax(attn_logits, dim=-1) * valid.to(dtype=ent_feat.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        else:
            weights = torch.softmax(attn_logits, dim=-1)
        pooled = (ent_feat * weights.unsqueeze(-1)).sum(dim=2)
        return self.fusion(torch.cat([ego_feat, pooled], dim=-1))

    def _run_masked_gru(
        self,
        fused: torch.Tensor,
        h_in: torch.Tensor,
        done: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step the GRU sequentially while zeroing hidden state at done boundaries."""
        bsz, seq_len, _ = fused.shape
        outputs: list[torch.Tensor] = []
        h_cur = h_in
        for t in range(seq_len):
            reset = (1.0 - done[:, t].to(dtype=h_cur.dtype)).view(1, bsz, 1)
            step_out, h_cur = self.gru(fused[:, t : t + 1, :], h_cur * reset)
            outputs.append(step_out)
        return torch.cat(outputs, dim=1), h_cur

    def forward(
        self,
        ego: torch.Tensor,
        entities: torch.Tensor,
        h_in: torch.Tensor | None = None,
        **opts: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Run encoder + GRU temporal memory + multi-role Actor-Critic heads."""
        entity_mask = opts.get("entity_mask")
        done = opts.get("done")
        role_id = opts.get("role_id")
        if h_in is None:
            h_in = torch.zeros(
                1, ego.shape[0], self.cfg.hidden_dim, device=ego.device, dtype=ego.dtype
            )
        fused = self._encode_step(ego, entities, entity_mask, role_id)
        if done is None:
            gru_out, h_out = self.gru(fused, h_in)
        else:
            gru_out, h_out = self._run_masked_gru(fused, h_in, done)

        return {
            "move_logits": self.move_head(gru_out),
            "aim_xy": torch.tanh(self.aim_head(gru_out)),
            "fire_logit": self.fire_head(gru_out).squeeze(-1),
            "dash_logit": self.dash_head(gru_out).squeeze(-1),
            "admiral_logits": self.admiral_head(gru_out),
            "value": self.value_head(gru_out).squeeze(-1),
            "h_out": h_out,
        }


class ShooterAgentOnnxWrapper(nn.Module):
    """Single-step stateless ONNX wrapper: ``(ego, entities, h_in) -> tuple``."""

    def __init__(self, agent: ShooterAgentGRU) -> None:
        super().__init__()
        self.agent = agent

    def forward(
        self,
        ego: torch.Tensor,
        entities: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-tick inference for onnxruntime / onnxruntime-web."""
        out = self.agent(ego.unsqueeze(1), entities.unsqueeze(1), h_in=h_in)
        return (
            out["move_logits"].squeeze(1),
            out["aim_xy"].squeeze(1),
            out["fire_logit"].squeeze(1),
            out["dash_logit"].squeeze(1),
            out["value"].squeeze(1),
            out["h_out"],
        )
