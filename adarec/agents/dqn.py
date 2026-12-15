"""Double DQN over candidate items.

The action space changes every step (different candidates, items come and go
with churn), so the network scores (state, item) pairs instead of having one
output per item. Q(s, a) = MLP(phi(s, a)).

phi(s, a) = [user profile, session click mean, session vector, item feats,
             profile * item emb, session mean * item emb]

The user profile is an exponential moving average of the item embeddings the
user clicked, kept by the agent across sessions. Nothing hidden from the
environment is used.

There is a second head that predicts the click itself. It is trained with
BCE next to the TD loss. It helps a bit with learning speed, and the
drift-aware version uses its error as the signal for the Page-Hinkley test.
"""
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import Agent
from .drift import PageHinkley


class QNet(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.q = nn.Linear(hidden, 1)
        self.click = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.q(h).squeeze(-1), self.click(h).squeeze(-1)


class DQNAgent(Agent):
    def __init__(self, emb_dim, feat_dim, session_dim, gamma=0.8, lr=3e-4, hidden=64,
                 buffer_size=20000, batch_size=64, train_every=2, warmup=500,
                 target_every=500, eps_start=0.3, eps_end=0.02, eps_steps=3000,
                 profile_rate=0.1, aux_weight=0.5, drift_aware=False,
                 ph_delta=0.03, ph_threshold=15.0, name=None, seed=0):
        super().__init__(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self.e = emb_dim
        self.in_dim = 2 * emb_dim + session_dim + feat_dim + 2 * emb_dim
        self.gamma = gamma
        self.net = QNet(self.in_dim, hidden)
        self.target = QNet(self.in_dim, hidden)
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.buf = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.train_every = train_every
        self.warmup = warmup
        self.target_every = target_every
        self.eps_start, self.eps_end, self.eps_steps = eps_start, eps_end, eps_steps
        self.eps_anchor = 0          # step the epsilon schedule restarts from
        self._eps_from, self._eps_len = eps_start, eps_steps
        self.profile_rate = profile_rate
        self.aux_weight = aux_weight
        self.detector = PageHinkley(delta=ph_delta, threshold=ph_threshold) if drift_aware else None
        self.alarms = []
        self.profile = {}
        self.sess_sum = np.zeros(emb_dim)
        self.sess_clicks = 0
        self.t = 0
        self.losses = []
        if name:
            self.name = name
        else:
            self.name = "PH-DQN" if drift_aware else "DQN"
            if gamma == 0:
                self.name += " (gamma=0)"

    # -------------------------------------------------------------- features
    def _phi(self, obs, profile=None, sess_mean=None):
        if profile is None:
            profile = self.profile.get(obs.user, np.zeros(self.e))
        if sess_mean is None:
            sess_mean = self._sess_mean()
        z = obs.feats[:, :self.e]
        k = len(z)
        return np.hstack([np.tile(profile, (k, 1)), np.tile(sess_mean, (k, 1)),
                          np.tile(obs.session, (k, 1)), obs.feats,
                          z * profile, z * sess_mean]).astype(np.float32)

    def _sess_mean(self):
        if self.sess_clicks == 0:
            return np.zeros(self.e)
        return self.sess_sum / self.sess_clicks

    def _eps(self):
        frac = min(1.0, (self.t - self.eps_anchor) / self._eps_len)
        return self._eps_from + frac * (self.eps_end - self._eps_from)

    # ------------------------------------------------------------------- act
    def act(self, obs):
        if obs.new_session:
            self.sess_sum[:] = 0
            self.sess_clicks = 0
        self._last_phi = self._phi(obs)
        if self.rng.random() < self._eps():
            return int(self.rng.integers(len(obs.cand_ids)))
        with torch.no_grad():
            q, _ = self.net(torch.from_numpy(self._last_phi))
        return self._argmax(q.numpy())

    # ---------------------------------------------------------------- update
    def update(self, obs, action, reward, next_obs, done):
        phi_a = self._last_phi[action]

        if self.detector is not None:
            with torch.no_grad():
                _, logit = self.net(torch.from_numpy(phi_a))
            p = float(torch.sigmoid(logit))
            if self.detector.update(p - reward):
                self._on_drift()

        if reward > 0:
            z = obs.feats[action, :self.e]
            prof = self.profile.get(obs.user, np.zeros(self.e))
            self.profile[obs.user] = (1 - self.profile_rate) * prof + self.profile_rate * z
            self.sess_sum += z
            self.sess_clicks += 1

        if done:
            next_phi = None
        else:
            # next state is the same user, same session, with the profile we just updated
            next_phi = self._phi(next_obs)
        self.buf.append((phi_a, float(reward), next_phi))

        self.t += 1
        if self.t >= self.warmup and self.t % self.train_every == 0:
            self._train()
        if self.t % self.target_every == 0:
            self.target.load_state_dict(self.net.state_dict())

    def _on_drift(self):
        self.alarms.append(self.t)
        # re-open exploration and forget most of the stale replay data
        self.eps_anchor = self.t
        self._eps_from, self._eps_len = 0.15, 1500
        keep = list(self.buf)[-2000:]
        self.buf.clear()
        self.buf.extend(keep)

    def _train(self):
        n = len(self.buf)
        if n < self.batch_size:
            return
        idx = self.rng.integers(n, size=self.batch_size)
        batch = [self.buf[i] for i in idx]
        x = torch.from_numpy(np.stack([b[0] for b in batch]))
        r = torch.tensor([b[1] for b in batch], dtype=torch.float32)

        target = r.clone()
        if self.gamma > 0:
            live = [i for i, b in enumerate(batch) if b[2] is not None]
            if live:
                nxt = [batch[i][2] for i in live]
                sizes = [len(a) for a in nxt]
                flat = torch.from_numpy(np.concatenate(nxt))
                with torch.no_grad():
                    q_on, _ = self.net(flat)
                    q_tg, _ = self.target(flat)
                    boot = []
                    start = 0
                    for s in sizes:
                        a = int(torch.argmax(q_on[start:start + s]))   # double DQN
                        boot.append(q_tg[start + a])
                        start += s
                target[live] += self.gamma * torch.stack(boot)

        q, logit = self.net(x)
        loss = F.smooth_l1_loss(q, target) + self.aux_weight * F.binary_cross_entropy_with_logits(logit, r)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
        self.opt.step()
        if self.t % 100 == 0:
            self.losses.append(loss.item())
