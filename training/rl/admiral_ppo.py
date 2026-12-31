"""Recurrent PPO, rules evaluator, and ONNX exporter for LemNet Admiral."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical, Normal

from models.admiral_agent import (
    AdmiralBuyerGRU,
    AdmiralBuyerOnnxWrapper,
    AdmiralCommanderGRU,
    AdmiralCommanderOnnxWrapper,
    masked_logits,
)
from training.envs.admiral_gym_env import (
    ADMIRAL_HELDOUT_SEEDS,
    BUYER_BUY_CHOICES,
    NUM_ATTACKS,
    NUM_STRATEGIES,
    UNIT_ROWS,
    AdmiralGymEnv,
    format_commander_action,
)


@dataclass(frozen=True)
class AdmiralPPOConfig:
    """Hyperparameters for decoupled Buyer and Commander Recurrent PPO."""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    ppo_epochs: int = 4
    xy_std: float = 0.3


def compute_scalar_gae(
    rewards: list[float],
    values: list[float],
    dones: list[bool],
    last_value: float = 0.0,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and returns for one variable-length decision trajectory."""
    n = len(rewards)
    adv = torch.zeros(n, dtype=torch.float32)
    val_t = torch.tensor(values, dtype=torch.float32)
    gae = 0.0
    next_val = last_value
    for t in reversed(range(n)):
        non_term = 0.0 if dones[t] else 1.0
        delta = rewards[t] + gamma * next_val * non_term - values[t]
        gae = delta + gamma * gae_lambda * non_term * gae
        adv[t] = gae
        next_val = values[t]
    return adv, adv + val_t


def _pad_buyer_mask(mask: np.ndarray) -> np.ndarray:
    """Pad strategy mask (7) or buy mask (39) to fixed length 39 for batching."""
    if mask.shape[0] == BUYER_BUY_CHOICES:
        return mask
    out = np.zeros(BUYER_BUY_CHOICES, dtype=np.float32)
    out[:NUM_STRATEGIES] = mask
    return out


def buyer_step_action(
    model: AdmiralBuyerGRU,
    obs: dict[str, np.ndarray],
    h_in: torch.Tensor,
    device: torch.device,
    greedy: bool = False,
) -> tuple[int, float, float, torch.Tensor]:
    """Sample or greedily pick one legal Buyer choice and return ``(choice, logp, val, h_out)``."""
    st_t = torch.from_numpy(obs["state"]).to(device).view(1, 1, -1)
    bk_t = torch.from_numpy(obs["basket"]).to(device).view(1, 1, -1)
    tr_t = torch.from_numpy(obs["track"]).to(device).unsqueeze(0).unsqueeze(0)
    mask_t = torch.from_numpy(obs["mask"]).to(device)
    is_strat = bool(obs["is_strategy"][0] > 0.5)
    with torch.no_grad():
        out = model(st_t, bk_t, tr_t, h_in=h_in)
        raw_logits = out["strategy_logits"] if is_strat else out["buy_logits"]
        logits = masked_logits(raw_logits.squeeze(0).squeeze(0), mask_t)
        dist = Categorical(logits=logits)
        choice_t = logits.argmax() if greedy else dist.sample()
        logp = float(dist.log_prob(choice_t).item())
        val = float(out["value"].item())
    return int(choice_t.item()), logp, val, out["h_out"]


def commander_step_action(
    model: AdmiralCommanderGRU,
    obs: dict[str, np.ndarray],
    h_in: torch.Tensor,
    device: torch.device,
    xy_std: float = 0.3,
    greedy: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray], float, float, torch.Tensor]:
    """Pick legal per-unit Commander orders and return ``(json_act, arrays, logp, val, h_out)``."""
    st_t = torch.from_numpy(obs["state"]).to(device).view(1, 1, -1)
    un_t = torch.from_numpy(obs["units"]).to(device).unsqueeze(0).unsqueeze(0)
    um_t = torch.from_numpy(obs["unit_mask"]).to(device).view(1, 1, -1)
    tr_t = torch.from_numpy(obs["track"]).to(device).unsqueeze(0).unsqueeze(0)
    am_t = torch.from_numpy(obs["attack_mask"]).to(device)  # [15, 17]
    um_1d = um_t.view(UNIT_ROWS)

    with torch.no_grad():
        out = model(st_t, un_t, um_t, tr_t, h_in=h_in)
        go_l = out["go_logit"].squeeze(0).squeeze(0)
        xy_mu = out["xy"].squeeze(0).squeeze(0)
        hold_l = out["hold_logit"].squeeze(0).squeeze(0)
        atk_l = masked_logits(out["attack_logits"].squeeze(0).squeeze(0), am_t)
        res_l = out["reserve_logit"].squeeze(0).squeeze(0)

        go_d = Bernoulli(logits=go_l)
        hold_d = Bernoulli(logits=hold_l)
        atk_d = Categorical(logits=atk_l)
        res_d = Bernoulli(logits=res_l)
        xy_d = Normal(xy_mu, xy_std)

        if greedy:
            go_a = (go_l > 0.0).float()
            hold_a = (hold_l > 0.0).float()
            atk_a = atk_l.argmax(dim=-1)
            res_a = (res_l > 0.0).float()
            xy_a = xy_mu.clamp(-1.0, 1.0)
        else:
            go_a = go_d.sample()
            hold_a = hold_d.sample()
            atk_a = atk_d.sample()
            res_a = res_d.sample()
            xy_a = xy_d.sample().clamp(-1.0, 1.0)

        # Ship rows (0..9) ignore attack head; boss rows (10..14) ignore hold head.
        atk_active = um_1d * (am_t.sum(dim=-1) > 1.5).float()
        ship_active = um_1d.clone()
        ship_active[10:] = 0.0

        logp_t = (
            (go_d.log_prob(go_a) * um_1d).sum()
            + (xy_d.log_prob(xy_a).sum(dim=-1) * um_1d * go_a).sum()
            + (hold_d.log_prob(hold_a) * ship_active).sum()
            + (atk_d.log_prob(atk_a) * atk_active).sum()
            + res_d.log_prob(res_a)
        )
        val = float(out["value"].item())

    go_np = go_a.cpu().numpy()
    xy_np = xy_a.cpu().numpy()
    hold_np = hold_a.cpu().numpy()
    atk_np = atk_a.cpu().numpy()
    res_int = int(res_a.item() > 0.5)
    arrays = {
        "go": go_np,
        "xy": xy_np,
        "hold": hold_np,
        "attack": atk_np,
        "reserve": np.asarray(res_int, dtype=np.float32),
    }
    json_act = format_commander_action(go_np, xy_np, hold_np, atk_np, res_int)
    return json_act, arrays, float(logp_t.item()), val, out["h_out"]


def ppo_update_buyer(
    model: AdmiralBuyerGRU,
    optimizer: torch.optim.Optimizer,
    trajectories: list[dict[str, Any]],
    cfg: AdmiralPPOConfig,
    device: torch.device,
) -> dict[str, float]:
    """Run clipped Recurrent PPO over Buyer trajectories."""
    if not trajectories:
        return {"kl": 0.0, "vloss": 0.0, "ent": 0.0}
    model.to(device).train()
    all_adv = torch.cat([t["adv"] for t in trajectories])
    all_adv = (all_adv - all_adv.mean()) / (all_adv.std() + 1e-8)
    offset = 0
    for tr in trajectories:
        k = tr["adv"].shape[0]
        tr["norm_adv"] = all_adv[offset : offset + k].to(device)
        offset += k

    kl_vals: list[float] = []
    last_vl = 0.0
    last_ent = 0.0
    stopped = False
    for _ in range(cfg.ppo_epochs):
        if stopped:
            break
        for tr in trajectories:
            st = torch.from_numpy(np.stack(tr["state"])).to(device).unsqueeze(0)
            bk = torch.from_numpy(np.stack(tr["basket"])).to(device).unsqueeze(0)
            tk = torch.from_numpy(np.stack(tr["track"])).to(device).unsqueeze(0)
            is_s = torch.from_numpy(np.stack(tr["is_strategy"])).to(device).view(-1) > 0.5
            masks_np = np.stack([_pad_buyer_mask(m) for m in tr["mask"]])
            masks_t = torch.from_numpy(masks_np).to(device)
            acts_t = torch.tensor(tr["action"], dtype=torch.long, device=device)
            old_lp = torch.tensor(tr["logp"], dtype=torch.float32, device=device)
            ret_t = tr["ret"].to(device)
            adv_t = tr["norm_adv"]

            out = model(st, bk, tk)
            strat_l = out["strategy_logits"].squeeze(0)
            buy_l = out["buy_logits"].squeeze(0)
            v_pred = out["value"].squeeze(0)

            new_lp_list = []
            ent_list = []
            for t in range(acts_t.shape[0]):
                if bool(is_s[t].item()):
                    lg = masked_logits(strat_l[t], masks_t[t, :NUM_STRATEGIES])
                else:
                    lg = masked_logits(buy_l[t], masks_t[t])
                d = Categorical(logits=lg)
                new_lp_list.append(d.log_prob(acts_t[t]))
                ent_list.append(d.entropy())
            new_lp = torch.stack(new_lp_list)
            ent = torch.stack(ent_list).mean()

            log_ratio = new_lp - old_lp
            ratio = log_ratio.exp()
            kl = float(((ratio - 1.0) - log_ratio).mean().item())
            kl_vals.append(kl)
            if kl > cfg.target_kl:
                stopped = True
                break
            p_loss = -torch.min(
                ratio * adv_t, ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t
            ).mean()
            v_loss = F.smooth_l1_loss(v_pred, ret_t)
            loss = p_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            last_vl = float(v_loss.item())
            last_ent = float(ent.item())
    return {
        "kl": sum(kl_vals) / max(1, len(kl_vals)),
        "vloss": last_vl,
        "ent": last_ent,
    }


def ppo_update_commander(
    model: AdmiralCommanderGRU,
    optimizer: torch.optim.Optimizer,
    trajectories: list[dict[str, Any]],
    cfg: AdmiralPPOConfig,
    device: torch.device,
) -> dict[str, float]:
    """Run clipped Recurrent PPO over Commander trajectories (respects unit & attack masks)."""
    if not trajectories:
        return {"kl": 0.0, "vloss": 0.0, "ent": 0.0}
    model.to(device).train()
    all_adv = torch.cat([t["adv"] for t in trajectories])
    all_adv = (all_adv - all_adv.mean()) / (all_adv.std() + 1e-8)
    offset = 0
    for tr in trajectories:
        k = tr["adv"].shape[0]
        tr["norm_adv"] = all_adv[offset : offset + k].to(device)
        offset += k

    kl_vals: list[float] = []
    last_vl = 0.0
    last_ent = 0.0
    stopped = False
    for _ in range(cfg.ppo_epochs):
        if stopped:
            break
        for tr in trajectories:
            st = torch.from_numpy(np.stack(tr["state"])).to(device).unsqueeze(0)
            un = torch.from_numpy(np.stack(tr["units"])).to(device).unsqueeze(0)
            um = torch.from_numpy(np.stack(tr["unit_mask"])).to(device).unsqueeze(0)
            tk = torch.from_numpy(np.stack(tr["track"])).to(device).unsqueeze(0)
            am = torch.from_numpy(np.stack(tr["attack_mask"])).to(device)  # [T, 15, 17]
            go_t = torch.from_numpy(np.stack(tr["go"])).to(device)
            xy_t = torch.from_numpy(np.stack(tr["xy"])).to(device)
            hold_t = torch.from_numpy(np.stack(tr["hold"])).to(device)
            atk_t = torch.from_numpy(np.stack(tr["attack"])).to(device).long()
            res_t = torch.from_numpy(np.stack(tr["reserve"])).to(device)
            old_lp = torch.tensor(tr["logp"], dtype=torch.float32, device=device)
            ret_t = tr["ret"].to(device)
            adv_t = tr["norm_adv"]

            out = model(st, un, um, tk)
            um_2d = um.squeeze(0)  # [T, 15]
            ship_m = um_2d.clone()
            ship_m[:, 10:] = 0.0
            atk_m = um_2d * (am.sum(dim=-1) > 1.5).float()

            go_d = Bernoulli(logits=out["go_logit"].squeeze(0))
            xy_d = Normal(out["xy"].squeeze(0), cfg.xy_std)
            hold_d = Bernoulli(logits=out["hold_logit"].squeeze(0))
            atk_l = masked_logits(out["attack_logits"].squeeze(0), am)
            atk_d = Categorical(logits=atk_l)
            res_d = Bernoulli(logits=out["reserve_logit"].squeeze(0))

            new_lp = (
                (go_d.log_prob(go_t) * um_2d).sum(dim=-1)
                + (xy_d.log_prob(xy_t).sum(dim=-1) * um_2d * go_t).sum(dim=-1)
                + (hold_d.log_prob(hold_t) * ship_m).sum(dim=-1)
                + (atk_d.log_prob(atk_t) * atk_m).sum(dim=-1)
                + res_d.log_prob(res_t)
            )
            ent = (
                (go_d.entropy() * um_2d).sum(dim=-1)
                + (hold_d.entropy() * ship_m).sum(dim=-1)
                + (atk_d.entropy() * atk_m).sum(dim=-1)
                + res_d.entropy()
            ).mean()

            log_ratio = new_lp - old_lp
            ratio = log_ratio.exp()
            kl = float(((ratio - 1.0) - log_ratio).mean().item())
            kl_vals.append(kl)
            if kl > cfg.target_kl:
                stopped = True
                break
            p_loss = -torch.min(
                ratio * adv_t, ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t
            ).mean()
            v_loss = F.smooth_l1_loss(out["value"].squeeze(0), ret_t)
            loss = p_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            last_vl = float(v_loss.item())
            last_ent = float(ent.item())
    return {
        "kl": sum(kl_vals) / max(1, len(kl_vals)),
        "vloss": last_vl,
        "ent": last_ent,
    }


def eval_admiral(
    env: AdmiralGymEnv,
    buyer_model: AdmiralBuyerGRU | None = None,
    commander_model: AdmiralCommanderGRU | None = None,
    seeds: tuple[int, ...] = ADMIRAL_HELDOUT_SEEDS,
    rounds: int = 10,
    device: torch.device | None = None,
    greedy: bool = False,
) -> dict[str, Any]:
    """Evaluate Admiral (model or ``rules`` when ``None``) against the test pilot bot."""
    dev = device or torch.device("cpu")
    if buyer_model is not None:
        buyer_model.to(dev).eval()
    if commander_model is not None:
        commander_model.to(dev).eval()

    wins: list[float] = []
    buyer_rews: list[float] = []
    cmd_rews: list[float] = []
    rounds_list: list[float] = []
    damages: list[float] = []
    saved_shares: list[float] = []

    for sd in seeds:
        resp = env.reset(
            seed=sd,
            buyer="model" if buyer_model is not None else "rules",
            commander="model" if commander_model is not None else "rules",
            opponent="bot",
            rounds=rounds,
        )
        hb = (
            torch.zeros(1, 1, buyer_model.cfg.hidden_dim, device=dev)
            if buyer_model is not None
            else None
        )
        hc = (
            torch.zeros(1, 1, commander_model.cfg.hidden_dim, device=dev)
            if commander_model is not None
            else None
        )
        ep_b = resp["rewards"]["buyer"]
        ep_c = resp["rewards"]["commander"]
        ep_saved: list[float] = []
        ep_dmg: list[float] = []
        last_info = resp["info"]
        if resp["turn"] == "over" and last_info.get("damage") is not None:
            ep_dmg.append(float(last_info.get("damage", 0.0)))
            budget = max(1e-6, float(last_info.get("budget", 1.0)))
            spent = float(last_info.get("spent", budget))
            ep_saved.append(max(0.0, 1.0 - spent / budget))
        while resp["turn"] != "over":
            turn = resp["turn"]
            if turn == "buyer" and buyer_model is not None and hb is not None:
                ch, _, _, hb = buyer_step_action(buyer_model, resp["buyer"], hb, dev, greedy=greedy)
                resp = env.step({"choice": ch})
            elif turn == "commander" and commander_model is not None and hc is not None:
                act, _, _, _, hc = commander_step_action(
                    commander_model, resp["commander"], hc, dev, greedy=greedy
                )
                resp = env.step(act)
            else:
                raise RuntimeError(f"Unexpected turn {turn!r} in eval_admiral")
            ep_b += resp["rewards"]["buyer"]
            ep_c += resp["rewards"]["commander"]
            last_info = resp["info"]
            if resp["rewards"]["buyer"] > 0.0:
                budget = max(1e-6, float(last_info.get("budget", 1.0)))
                spent = float(last_info.get("spent", budget))
                ep_saved.append(max(0.0, 1.0 - spent / budget))
                ep_dmg.append(float(last_info.get("damage", 0.0)))

        wins.append(1.0 if last_info.get("playerLost") else 0.0)
        buyer_rews.append(ep_b)
        cmd_rews.append(ep_c)
        rounds_list.append(float(last_info.get("round", 0)))
        damages.extend(ep_dmg)
        saved_shares.extend(ep_saved)

    return {
        "n_episodes": len(seeds),
        "win_rate_pct": round(100.0 * float(statistics.mean(wins)), 2),
        "buyer_mean_reward": round(float(statistics.mean(buyer_rews)), 4),
        "commander_mean_reward": round(float(statistics.mean(cmd_rews)), 4),
        "mean_end_round": round(float(statistics.mean(rounds_list)), 2),
        "mean_damage_per_round": round(float(statistics.mean(damages)) if damages else 0.0, 4),
        "mean_budget_saved_pct": round(
            100.0 * float(statistics.mean(saved_shares)) if saved_shares else 0.0, 2
        ),
    }


def export_admiral_onnx(
    buyer: AdmiralBuyerGRU,
    commander: AdmiralCommanderGRU,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Export separate batch-1 ONNX graphs for Buyer and Commander."""
    out_dir.mkdir(parents=True, exist_ok=True)
    b_copy = AdmiralBuyerGRU(buyer.cfg).eval()
    b_copy.load_state_dict({k: v.detach().cpu() for k, v in buyer.state_dict().items()})
    b_wrap = AdmiralBuyerOnnxWrapper(b_copy).eval()
    bc = buyer.cfg
    b_path = out_dir / "admiral_buyer.onnx"
    torch.onnx.export(
        b_wrap,
        (
            torch.zeros(1, bc.state_dim),
            torch.zeros(1, bc.basket_dim),
            torch.zeros(1, bc.track_rows, bc.track_cols),
            torch.zeros(1, 1, bc.hidden_dim),
        ),
        str(b_path),
        input_names=["state", "basket", "track", "h_in"],
        output_names=["strategy_logits", "buy_logits", "value", "h_out"],
        opset_version=18,
        external_data=False,
    )

    c_copy = AdmiralCommanderGRU(commander.cfg).eval()
    c_copy.load_state_dict({k: v.detach().cpu() for k, v in commander.state_dict().items()})
    c_wrap = AdmiralCommanderOnnxWrapper(c_copy).eval()
    cc = commander.cfg
    c_path = out_dir / "admiral_commander.onnx"
    torch.onnx.export(
        c_wrap,
        (
            torch.zeros(1, cc.state_dim),
            torch.zeros(1, cc.unit_rows, cc.unit_cols),
            torch.zeros(1, cc.unit_rows),
            torch.zeros(1, cc.track_rows, cc.track_cols),
            torch.zeros(1, 1, cc.hidden_dim),
        ),
        str(c_path),
        input_names=["state", "units", "unit_mask", "track", "h_in"],
        output_names=[
            "go_logit",
            "xy",
            "hold_logit",
            "attack_logits",
            "reserve_logit",
            "value",
            "h_out",
        ],
        opset_version=18,
        external_data=False,
    )
    assert c_copy.cfg.num_attacks == NUM_ATTACKS
    return b_path, c_path
