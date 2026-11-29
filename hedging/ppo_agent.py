"""PPO with Monte Carlo returns (no GAE), written from scratch in PyTorch.

Algorithm (one iteration):
    4. Rollout  : theta_old <- theta; run N paths to maturity with pi_theta_old,
                  store (s_t, a_t, R_t, log pi_old(a_t|s_t), V_old(s_t)).
    5. Backward : Q_T = 0, Q_t = R_t + gamma Q_{t+1};  A_t = Q_t - V_old(s_t);
                  normalise A.  Q and A are fixed during the update.
    6. Update   : K epochs x minibatches of
                      r     = exp(log pi_theta(a|s) - log pi_old)
                      L_clip= mean(min(r A, clip(r, 1-eps, 1+eps) A))
                      L_V   = mean((V_phi(s) - Q)^2)
                      loss  = -L_clip + c1 L_V - c2 entropy
                  Adam step with gradient-norm clipping; stop the epochs early
                  when approx_KL = mean((r - 1) - log r) exceeds target_kl.
    8. Discard the data and repeat.

Actor: Gaussian policy N(mu_theta(s), sigma^2) with a state-independent
log sigma. The raw sample a_t is stored for log-probabilities; the
environment clips it to [-1, 1]. Actor and critic are separate MLPs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


def mlp(in_dim: int, hidden: list[int], out_dim: int) -> nn.Sequential:
    layers, last = [], in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.Tanh()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden: list[int], init_action_std: float):
        super().__init__()
        self.actor = mlp(obs_dim, hidden, 1)
        self.critic = mlp(obs_dim, hidden, 1)
        self.log_std = nn.Parameter(torch.full((1,), math.log(init_action_std)))
        # Small last actor layer: mu(s) ~ 0 at start, i.e. start at the analytical Delta.
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def mean(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs).squeeze(-1)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def log_prob(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        mu = self.mean(obs)
        std = self.log_std.exp()
        return -((action - mu) ** 2) / (2 * std**2) - self.log_std - 0.5 * math.log(2 * math.pi)

    def entropy(self) -> torch.Tensor:
        return self.log_std + 0.5 * math.log(2 * math.pi * math.e)


@dataclass
class PPOConfig:
    hidden_sizes: list
    init_action_std: float = 0.2
    learning_rate: float = 3e-4
    lr_schedule: str = "linear"   # "linear" decay to 0, or "constant"
    gamma: float = 1.0
    epochs: int = 10
    minibatch_size: int = 4096
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float = 0.02


@dataclass
class Rollout:
    obs: np.ndarray        # (T, n, obs_dim)
    actions: np.ndarray    # (T, n) raw Gaussian samples
    rewards: np.ndarray    # (T, n) shaped rewards
    log_probs: np.ndarray  # (T, n) log pi_old
    values: np.ndarray     # (T, n) V_old


class PPO:
    def __init__(self, obs_dim: int, cfg: PPOConfig, seed: int = 0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.cfg = cfg
        self.net = ActorCritic(obs_dim, list(cfg.hidden_sizes), cfg.init_action_std)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.learning_rate)

    # ---- acting -----------------------------------------------------------
    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False):
        o = torch.as_tensor(obs)
        mu = self.net.mean(o)
        if deterministic:
            return mu.numpy().astype(np.float64), None, None
        std = self.net.log_std.exp()
        a = mu + std * torch.randn_like(mu)
        logp = self.net.log_prob(o, a)
        v = self.net.value(o)
        return a.numpy().astype(np.float64), logp.numpy(), v.numpy()

    def collect(self, env, batch) -> tuple[Rollout, dict]:
        """Step 4: run every path of `batch` to maturity with the current policy."""
        obs = env.reset(batch)
        n, T = obs.shape[0], env.N
        buf = Rollout(np.empty((T, n, obs.shape[1]), np.float32), np.empty((T, n), np.float32),
                      np.empty((T, n), np.float32), np.empty((T, n), np.float32),
                      np.empty((T, n), np.float32))
        for t in range(T):
            a, logp, v = self.act(obs)
            buf.obs[t], buf.actions[t], buf.log_probs[t], buf.values[t] = obs, a, logp, v
            obs, shaped, _, _ = env.step(a)
            buf.rewards[t] = shaped
        info = {"train_pnl_mean": float(env.raw_pnl.mean()),
                "train_pnl_std": float(env.raw_pnl.std()),
                "train_shaped_return": float(buf.rewards.sum(axis=0).mean()),
                "train_turnover": float(env.turnover.mean())}
        return buf, info

    # ---- learning ---------------------------------------------------------
    def returns_and_advantages(self, buf: Rollout):
        """Step 5: backward pass Q_t = R_t + gamma Q_{t+1}, A_t = Q_t - V_old."""
        T = buf.rewards.shape[0]
        Q = np.zeros_like(buf.rewards)
        running = np.zeros(buf.rewards.shape[1], np.float32)
        for t in range(T - 1, -1, -1):
            running = buf.rewards[t] + self.cfg.gamma * running
            Q[t] = running
        A = Q - buf.values
        A = (A - A.mean()) / (A.std() + 1e-8)
        return Q, A

    def update(self, buf: Rollout, progress: float) -> dict:
        """Step 6: K epochs of minibatch updates of actor and critic together."""
        cfg = self.cfg
        lr = cfg.learning_rate * (1.0 - progress if cfg.lr_schedule == "linear" else 1.0)
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        Q, A = self.returns_and_advantages(buf)
        flat = lambda x: torch.as_tensor(x.reshape(-1, *x.shape[2:]))
        obs, act, logp_old = flat(buf.obs), flat(buf.actions), flat(buf.log_probs)
        Q_t, A_t = flat(Q), flat(A)
        size = obs.shape[0]

        stats = {"policy_loss": [], "value_loss": [], "approx_kl": [], "clip_frac": []}
        epochs_run, stop = 0, False
        for _ in range(cfg.epochs):
            perm = torch.as_tensor(self.rng.permutation(size))
            for start in range(0, size, cfg.minibatch_size):
                idx = perm[start:start + cfg.minibatch_size]
                logp = self.net.log_prob(obs[idx], act[idx])
                log_ratio = logp - logp_old[idx]
                ratio = log_ratio.exp()
                adv = A_t[idx]
                l_clip = torch.min(ratio * adv,
                                   ratio.clamp(1 - cfg.clip_epsilon, 1 + cfg.clip_epsilon) * adv).mean()
                l_v = ((self.net.value(obs[idx]) - Q_t[idx]) ** 2).mean()
                loss = -l_clip + cfg.value_coef * l_v - cfg.entropy_coef * self.net.entropy().sum()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                    stats["policy_loss"].append(-l_clip.item())
                    stats["value_loss"].append(l_v.item())
                    stats["approx_kl"].append(approx_kl)
                    stats["clip_frac"].append(((ratio - 1).abs() > cfg.clip_epsilon).float().mean().item())
                if cfg.target_kl is not None and approx_kl > cfg.target_kl:
                    stop = True
                    break
            epochs_run += 1
            if stop:
                break

        out = {k: float(np.mean(v)) for k, v in stats.items()}
        out.update(epochs_run=epochs_run, learning_rate=lr,
                   action_std=float(self.net.log_std.exp().item()))
        return out

    # ---- evaluation / io --------------------------------------------------
    def run_deterministic(self, env, batch):
        """Deterministic policy a = mu(s); returns the env after the episode."""
        obs = env.reset(batch)
        done = False
        while not done:
            a, _, _ = self.act(obs, deterministic=True)
            obs, _, _, done = env.step(a)
        return env

    def save(self, path, extra: dict | None = None) -> None:
        torch.save({"state_dict": self.net.state_dict(), "config": self.cfg.__dict__,
                    **(extra or {})}, path)

    @classmethod
    def load(cls, path, obs_dim: int):
        ckpt = torch.load(path, weights_only=False)
        agent = cls(obs_dim, PPOConfig(**ckpt["config"]))
        agent.net.load_state_dict(ckpt["state_dict"])
        return agent, ckpt
