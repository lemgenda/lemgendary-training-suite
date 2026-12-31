"""Recurrent Actor-Critic agent (Encoder + GRU) for StarEaterRetro top-down shooter."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

PILOT_ROLES: tuple[str, ...] = (
    "campaign",
    "autopilot",
    "shepherd",
    "ant",
    "hunter",
    "assassin",
)
WINGMAN_ROLES: tuple[str, ...] = (
    "berserker",
    "sentinel",
    "pirate",
)
PLAYER_AUTOPILOT_ROLES: tuple[str, ...] = (
    "player_berserker",
    "player_sentinel",
    "player_pirate",
)
SHOOTER_ROLES: tuple[str, ...] = (
    *PILOT_ROLES,
    "admiral",
    *WINGMAN_ROLES,
    *PLAYER_AUTOPILOT_ROLES,
)
ROLE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(SHOOTER_ROLES)}
WINGMAN_ROLE_IDS: frozenset[int] = frozenset(ROLE_TO_ID[r] for r in WINGMAN_ROLES)
PLAYER_AUTOPILOT_ROLE_IDS: frozenset[int] = frozenset(
    ROLE_TO_ID[r] for r in PLAYER_AUTOPILOT_ROLES
)


@dataclass(frozen=True)
class ShooterAgentConfig:
    """Dimensions and head configuration for :class:`ShooterAgentGRU`."""

    ego_dim: int = 16
    entity_dim: int = 8
    max_entities: int = 32
    status_dim: int = 21
    embed_dim: int = 128
    hidden_dim: int = 256
    num_move_actions: int = 9
    num_roles: int = len(SHOOTER_ROLES)
    role_emb_dim: int = 16


def compute_action_masks(
    ego: torch.Tensor,
    status: torch.Tensor,
    role_id: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Return boolean availability masks for fire, dash (shield), ion, and beam.

    Wingman roles (7=berserker, 8=sentinel, 9=pirate) have no Shield (dash=False).
    Sentinel and pirate also have no Ion Pulse or Nose Beam (ion=False, beam=False).
    """
    fire_avail = (status[..., 6] > 0.5) & (ego[..., 11] > 1e-6) & (ego[..., 8] <= 1e-6)
    dash_avail = status[..., 0] > 0.5
    ion_avail = status[..., 2] > 0.5
    beam_avail = (status[..., 7] > 0.5) | (status[..., 8] > 0.5)
    if role_id is not None:
        is_wingman = (role_id >= 7) & (role_id <= 9)
        is_sent_or_pirate = (role_id == 8) | (role_id == 9)
        is_berserker_recharging = (role_id == 7) & (ego[..., 9] > 0.5)
        fire_avail = fire_avail & ~is_berserker_recharging
        dash_avail = dash_avail & ~is_wingman
        ion_avail = ion_avail & ~is_sent_or_pirate & ~is_berserker_recharging
        beam_avail = beam_avail & ~is_sent_or_pirate & ~is_berserker_recharging
    return {
        "fire": fire_avail,
        "dash": dash_avail,
        "ion": ion_avail,
        "beam": beam_avail,
    }


def compute_aim_active_mask(
    move_a: torch.Tensor,
    fire_a: torch.Tensor,
    role_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return float mask (0/1) for steps where ``aim_xy`` affects the ship.

    Player roles (0..6): only when ``move_dir == 0`` and ``fire == 1``.
    Wingman roles (7..9): every step, including in flight and without ``fire``.
    """
    player_active = (move_a == 0) & (fire_a > 0.5)
    if role_id is not None:
        is_wingman = (role_id >= 7) & (role_id <= 9)
        return (player_active | is_wingman).float()
    return player_active.float()


def load_shooter_checkpoint(
    model: ShooterAgentGRU,
    state_dict: dict[str, torch.Tensor],
) -> None:
    """Load a 7-role, 10-role, or 13-role checkpoint strictly into ``model``.

    When expanding from 7 or 10 rows to 13 rows, existing rows are copied
    verbatim; wingmen rows 7..9 start from the mean of 0..6, and player
    autopilot rows 10..12 start from the mean of pilot rows 0..5.
    """
    sd = dict(state_dict)
    emb_key = "role_emb.weight"
    if emb_key in sd:
        old_emb = sd[emb_key]
        old_n = old_emb.shape[0]
        target_n = model.role_emb.weight.shape[0]
        if old_n < target_n and old_n in (7, 10):
            parts = [old_emb]
            if old_n == 7 and target_n >= 10:
                parts.append(old_emb.mean(dim=0, keepdim=True).repeat(3, 1))
            if target_n == 13:
                parts.append(old_emb[:6].mean(dim=0, keepdim=True).repeat(3, 1))
            sd[emb_key] = torch.cat(parts, dim=0)
    model.load_state_dict(sd, strict=True)


class ShooterAgentGRU(nn.Module):
    """Entity-set encoder + 1-layer GRU temporal memory + multi-head Actor-Critic.

    Accepts player-relative ego features ``ego [B, T, 16]``, entity sets
    ``entities [B, T, 32, 8]``, optional ``status [B, T, 21]``, optional
    ``entity_mask [B, T, 32]``, optional ``role_id [B, T]``, and episode boundary
    ``done [B, T]``. Returns multi-head policy outputs, state value, and next
    GRU hidden state ``h_out [1, B, hidden_dim]``.
    """

    def __init__(self, cfg: ShooterAgentConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ShooterAgentConfig()
        c = self.cfg

        self.role_emb = nn.Embedding(c.num_roles, c.role_emb_dim)
        self.ego_encoder = nn.Sequential(
            nn.Linear(c.ego_dim + c.status_dim + c.role_emb_dim, c.embed_dim),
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
        self.ion_head = nn.Linear(c.hidden_dim, 1)
        self.beam_head = nn.Linear(c.hidden_dim, 1)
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
            self.ion_head,
            self.beam_head,
        ):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.constant_(head.bias, 0.0)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.constant_(self.value_head.bias, 0.0)

    def _scale_ego(self, ego: torch.Tensor) -> torch.Tensor:
        """Apply stateless bounded scaling to unbounded ego columns (level/10, counts)."""
        # ego[..., 12] = level / 10 (can reach 7.5+ in late campaign/Survival).
        # ego[..., 14:16] = enemy/collectable counts (can exceed 1.0 in crowded waves).
        prefix = ego[..., :12]
        level_scaled = torch.tanh(ego[..., 12:13] * 0.1)
        clock = ego[..., 13:14]
        counts = torch.tanh(ego[..., 14:16])
        return torch.cat([prefix, level_scaled, clock, counts], dim=-1)

    def _encode_step(
        self,
        ego: torch.Tensor,
        entities: torch.Tensor,
        status: torch.Tensor | None = None,
        entity_mask: torch.Tensor | None = None,
        role_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode role-conditioned ego + status + attention-pooled entity set into ``[B, T, H]``."""
        if status is None:
            status = torch.zeros(
                (*ego.shape[:2], self.cfg.status_dim),
                dtype=ego.dtype,
                device=ego.device,
            )
        if role_id is None:
            role_id = torch.zeros(ego.shape[:2], dtype=torch.long, device=ego.device)
        r_emb = self.role_emb(role_id.clamp(0, self.cfg.num_roles - 1))
        ego_scaled = self._scale_ego(ego)
        ego_feat = self.ego_encoder(torch.cat([ego_scaled, status, r_emb], dim=-1))
        ent_feat = self.entity_encoder(entities)  # [B, T, K, E]
        attn_logits = self.entity_attn(ent_feat).squeeze(-1)  # [B, T, K]
        if entity_mask is not None:
            valid = entity_mask > 0.5
        else:
            valid = entities.abs().sum(dim=-1) > 0.0
        attn_logits = attn_logits.masked_fill(~valid, -1e9)
        weights = torch.softmax(attn_logits, dim=-1) * valid.to(dtype=ent_feat.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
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
        status = opts.get("status")
        entity_mask = opts.get("entity_mask")
        done = opts.get("done")
        role_id = opts.get("role_id")
        if h_in is None:
            h_in = torch.zeros(
                1, ego.shape[0], self.cfg.hidden_dim, device=ego.device, dtype=ego.dtype
            )
        fused = self._encode_step(ego, entities, status, entity_mask, role_id)
        if done is None:
            gru_out, h_out = self.gru(fused, h_in)
        else:
            gru_out, h_out = self._run_masked_gru(fused, h_in, done)

        return {
            "move_logits": self.move_head(gru_out),
            "aim_xy": torch.tanh(self.aim_head(gru_out)),
            "fire_logit": self.fire_head(gru_out).squeeze(-1),
            "dash_logit": self.dash_head(gru_out).squeeze(-1),
            "ion_logit": self.ion_head(gru_out).squeeze(-1),
            "beam_logit": self.beam_head(gru_out).squeeze(-1),
            "value": self.value_head(gru_out).squeeze(-1),
            "h_out": h_out,
        }


class ShooterAgentOnnxWrapper(nn.Module):
    """Single-step stateless ONNX wrapper (v2 contract).

    Inputs:
      - ``ego``: ``float32 [1, 16]``
      - ``entities``: ``float32 [1, 32, 8]``
      - ``status``: ``float32 [1, 21]``
      - ``role_id``: ``int64 [1]``
      - ``h_in``: ``float32 [1, 1, 256]``
    Outputs:
      - ``move_logits``: ``float32 [1, 9]``
      - ``aim_xy``: ``float32 [1, 2]``
      - ``fire_logit``: ``float32 [1, 1]``
      - ``dash_logit``: ``float32 [1, 1]``
      - ``ion_logit``: ``float32 [1, 1]``
      - ``beam_logit``: ``float32 [1, 1]``
      - ``value``: ``float32 [1, 1]``
      - ``h_out``: ``float32 [1, 1, 256]``
    """

    def __init__(self, agent: ShooterAgentGRU) -> None:
        super().__init__()
        self.agent = agent

    def forward(
        self,
        ego: torch.Tensor,
        entities: torch.Tensor,
        status: torch.Tensor,
        role_id: torch.Tensor,
        h_in: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Single-tick inference for onnxruntime / onnxruntime-web."""
        out = self.agent(
            ego.unsqueeze(1),
            entities.unsqueeze(1),
            h_in=h_in,
            status=status.unsqueeze(1),
            role_id=role_id.unsqueeze(1),
        )
        return (
            out["move_logits"].squeeze(1),
            out["aim_xy"].squeeze(1),
            out["fire_logit"],
            out["dash_logit"],
            out["ion_logit"],
            out["beam_logit"],
            out["value"],
            out["h_out"],
        )
