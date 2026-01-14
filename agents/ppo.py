import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


class PPOAgent:
    def __init__(self, config, policy_network, value_network, optimizer, env, action_generator):
        self.config = config
        self.env = env
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.policy_network = policy_network.to(self.device)
        self.value_network = value_network.to(self.device)
        self.optimizer = optimizer
        self.action_generator = action_generator

        self.values_list = []
        self.rewards_list = []
        self.actions_list = []
        self.pi_dists_old_list = []
        self.dones_list = []
        self._state_patches = []

        self._t0 = self.env.dataset_t0

        self._actor_losses = []
        self._critic_losses = []

        self.entropy_catselect_buffer = []
        self.entropy_masknf_buffer = []
        self.entropy_dropedge_buffer = []

        self._curr_entropy_catselect = torch.tensor([0.0], device=self.device)
        self._curr_entropy_masknf = torch.tensor([0.0], device=self.device)
        self._curr_entropy_dropedge = torch.tensor([0.0], device=self.device)

        self.num_action_categories = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}

        self._values = None
        self._rewards = None
        self._actions = None
        self._states_list = None
        self._pi_dists_old = None
        self._returns = None
        self._advantages = None

        self._last_approx_kl = 0.0
        self._current_episode = 0

    @property
    def epsilon(self): return getattr(self.config, "epsilon", 0.2)
    @property
    def gamma(self): return getattr(self.config, "gamma", 0.99)
    @property
    def gae_lambda(self): return getattr(self.config, "gae_lambda", 0.95)
    @property
    def value_coef(self): return getattr(self.config, "value_coef", 0.5)
    @property
    def entropy_coef(self): return getattr(self.config, "entropy_coef", 0.0)
    @property
    def value_clip_epsilon(self): return getattr(self.config, "value_clip_epsilon")
    @property
    def rollout_horizon(self): return range(getattr(self.config, "rollout_horizon", 128))
    @property
    def update_epochs(self): return range(getattr(self.config, "update_epochs", 4))
    @property
    def kl_limit(self): return getattr(self.config, "kl_limit", 0.03)

    @property
    def values(self):
        if self._values is None:
            self._values = torch.stack([v.squeeze() for v in self.values_list]).float().to(self.device)
        return self._values

    @property
    def rewards(self):
        if self._rewards is None:
            self._rewards = torch.stack([r.squeeze() for r in self.rewards_list]).float().to(self.device)
        return self._rewards

    @property
    def actions(self):
        if self._actions is None:
            self._actions = torch.stack(self.actions_list).long().to(self.device)
        return self._actions

    @property
    def pi_dists_old(self):
        if self._pi_dists_old is None:
            self._pi_dists_old = torch.stack(self.pi_dists_old_list).float().to(self.device)
        return self._pi_dists_old

    @property
    def dones(self):
        return torch.stack(self.dones_list).bool().to(self.device)

    @property
    def states(self):
        if self._states_list is None:
            self._states_list = StatesList(self._t0, self._state_patches, self.config)
        return self._states_list

    def _compute_gae(self, rewards, values, dones, gamma, lam):
        T = rewards.shape[0]
        vals = torch.cat([values.view(-1), values[-1:].detach()], dim=0).to(self.device)

        adv = torch.zeros(T, dtype=torch.float32, device=self.device)
        gae = 0.0
        for t in reversed(range(T)):
            nonterminal = 1.0 - dones[t].float()
            delta = rewards[t] + gamma * vals[t+1] * nonterminal - vals[t]
            gae = delta + gamma * lam * nonterminal * gae
            adv[t] = gae

        rets = adv + values.view(-1)
        return adv, rets

    @property
    def returns(self):
        if self._returns is None:
            adv, rets = self._compute_gae(self.rewards, self.values, self.dones,
                                          self.gamma, self.gae_lambda)
            self._advantages = adv
            self._returns = rets
        return self._returns

    def calc_advantage(self):
        if self._advantages is None:
            _ = self.returns
        adv = self._advantages
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        return adv.float().to(self.device)

    def select_action(self, state):
        dist = self.policy_network(state.to(self.device))
        action = dist.sample()

        log_probs = dist.log_prob(action)
        entropy = dist.entropy()

        ent_cat = torch.tensor(0.0, device=self.device)
        ent_masknf = torch.tensor(0.0, device=self.device)
        ent_dropedge = torch.tensor(0.0, device=self.device)

        if hasattr(dist, "dist_c"):
            ent_cat = dist.dist_c.entropy().detach()
        if hasattr(dist, "dist_m"):
            ent_masknf = dist.dist_m.entropy().detach()
            if ent_masknf.ndim > 0:
                ent_masknf = ent_masknf.mean()
        if hasattr(dist, "dist_d"):
            ent_dropedge = dist.dist_d.entropy().detach()
            if ent_dropedge.ndim > 0:
                ent_dropedge = ent_dropedge.mean()

        self.entropy_catselect_buffer.append(ent_cat)
        self.entropy_masknf_buffer.append(ent_masknf)
        self.entropy_dropedge_buffer.append(ent_dropedge)

        return dist, action, log_probs, entropy

    def estimate_value(self, state):
        return self.value_network(state.to(self.device))

    def collect_rollout(self, state):
        print(f"Optimizer Active LRs:\n{[pg['lr'] for pg in self.optimizer.param_groups]}")
        state.reset_state()

        self.values_list.clear()
        self.rewards_list.clear()
        self.actions_list.clear()
        self.pi_dists_old_list.clear()
        self.dones_list.clear()
        self._state_patches.clear()

        self.num_action_categories = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}

        for _ in tqdm(self.rollout_horizon, desc="Collecting rollout", leave=True):
            dist, action, log_probs, _ = self.select_action(state)
            v = self.estimate_value(state)

            nst, reward, finished, _ = self.env.step(action, state)

            self._state_patches.append(nst._adjustments_per_step[-1])

            self.rewards_list.append(torch.as_tensor(reward, dtype=torch.float32, device=self.device))
            self.actions_list.append(action.to(self.device))
            self.pi_dists_old_list.append(log_probs.detach().float().to(self.device))
            self.values_list.append(v.float().to(self.device))
            self.dones_list.append(torch.as_tensor(finished, dtype=torch.bool, device=self.device))

            category = action[0].item()
            if category in self.num_action_categories:
                self.num_action_categories[category] += 1

            state = nst

        self._current_episode += 1
        state.revert_adjustments()

    def rollout_phase(self):
        dataset = RolloutDataset(
            states=self.states,
            actions=self.actions,
            old_log_probs=self.pi_dists_old,
            advs=self.calc_advantage(),
            rets=self.returns,
        )
        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=lambda b: rollout_collate_fn(b, device=self.device),
        )

        losses = []
        for _ in tqdm(self.update_epochs, desc="Optimizing PPO", leave=True):
            for batch_states, batch_actions, old_logp, adv, ret in tqdm(loader, desc="Batch"):
                new_logps = []
                values = []
                entropies = []

                for s, a in zip(batch_states, batch_actions):
                    dist = self.policy_network(s.to(self.device))
                    new_logps.append(dist.log_prob(a))
                    entropies.append(dist.entropy())
                    values.append(self.estimate_value(s))

                new_logps = torch.stack(new_logps).float()
                entropies = torch.stack(entropies).float()
                values = torch.stack(values).float()

                self._curr_new_log_probs = new_logps
                self._curr_old_log_probs = old_logp.detach()
                self._curr_adv = adv.detach()
                self._curr_ret = ret.detach()
                self._curr_values = values
                self._curr_entropy = entropies.mean()

                loss = self.update_policy()
                losses.append(loss)

                if torch.tensor(self._last_approx_kl) > self.kl_limit:
                    tqdm.write(f"⚠ KL triggered {self._last_approx_kl:.4f} > {self.kl_limit:.4f}")
                    break

        self._aggregate_head_entropies()

        avg = float(torch.tensor(losses, device=self.device).mean())
        tqdm.write(f"Average PPO loss: {avg:.6f}")
        return avg

    def _aggregate_head_entropies(self):
        def avg(buf):
            return torch.stack(buf).mean().unsqueeze(0) if buf else torch.tensor([0.0], device=self.device)

        self._curr_entropy_catselect = avg(self.entropy_catselect_buffer)
        self._curr_entropy_masknf = avg(self.entropy_masknf_buffer)
        self._curr_entropy_dropedge = avg(self.entropy_dropedge_buffer)

        self.entropy_catselect_buffer.clear()
        self.entropy_masknf_buffer.clear()
        self.entropy_dropedge_buffer.clear()

    def calc_ratios(self):
        return torch.exp(self._curr_new_log_probs - self._curr_old_log_probs)

    def surrogate_loss(self):
        ratios = self.calc_ratios()
        adv = (self._curr_adv - self._curr_adv.mean()) / (self._curr_adv.std(unbiased=False) + 1e-8)
        pg = torch.min(
            ratios * adv,
            torch.clamp(ratios, 1 - self.epsilon, 1 + self.epsilon) * adv
        ).mean()
        return -(pg + self.entropy_coef * self._curr_entropy)

    def update_policy(self):
        actor_loss = self.surrogate_loss()

        vpred = self._curr_values.view(-1)
        vtarget = self._curr_ret.view(-1)

        if self.value_clip_epsilon is not None:
            vpred_old = vpred.detach()
            vpred_clipped = torch.clamp(vpred, vpred_old - self.value_clip_epsilon, vpred_old + self.value_clip_epsilon)
            vloss1 = F.smooth_l1_loss(vpred, vtarget, reduction="none")
            vloss2 = F.smooth_l1_loss(vpred_clipped, vtarget, reduction="none")
            critic_loss = torch.max(vloss1, vloss2).mean()
        else:
            critic_loss = F.smooth_l1_loss(vpred, vtarget)

        self._actor_losses.append(actor_loss.item())
        self._critic_losses.append(critic_loss.item())

        loss = actor_loss + self.value_coef * critic_loss

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.policy_network.parameters()) + list(self.value_network.parameters()),
            max_norm=0.5,
        )

        with torch.no_grad():
            log_ratio = self._curr_new_log_probs - self._curr_old_log_probs
            approx_kl = (torch.exp(log_ratio) - 1.0 - log_ratio).mean().item()
            self._last_approx_kl = approx_kl

        if self._last_approx_kl <= self.kl_limit:
            self.optimizer.step()
        else:
            tqdm.write(f"[KL-stop] KL={self._last_approx_kl:.4f} > {self.kl_limit:.4f} → skipping step")

        return loss.item()

    def reset_new(self):
        self._values = None
        self._rewards = None
        self._states_list = None
        self._actions = None
        self._pi_dists_old = None
        self._returns = None
        self._advantages = None

        self._state_patches.clear()
        self._actor_losses.clear()
        self._critic_losses.clear()

    def load_state_dicts(self, optimizer_state_dict, policy_state_dict, value_state_dict):
        self.optimizer.load_state_dict(optimizer_state_dict)
        self.policy_network.load_state_dict(policy_state_dict)
        self.value_network.load_state_dict(value_state_dict)


class RolloutDataset(Dataset):
    def __init__(self, states, actions, old_log_probs, advs, rets):
        assert len(states) == len(actions) == len(old_log_probs) == len(advs) == len(rets)
        self._states = states
        self._actions = actions
        self._old_log_probs = old_log_probs
        self._advs = advs
        self._rets = rets

    def __len__(self): return self._actions.size(0)

    def __getitem__(self, idx):
        return (
            self._states[idx],
            self._actions[idx, :],
            self._old_log_probs[idx],
            self._advs[idx],
            self._rets[idx],
        )


class StatesList:
    def __init__(self, t0, state_patches, config):
        self.t0 = t0
        self.state_patches = state_patches
        self.config = config

    def __getitem__(self, idx):
        self.t0._batch_mode = True
        self.t0.revert_adjustments()
        t = self.t0

        for i in range(len(self.state_patches)):
            t._refresh_state()
            action, pointer_a, pointer_b, _ = self.state_patches[i]
            if action == "drop_edge":
                t.drop_edge(pointer_a, pointer_b)
            elif action == "mask_nf":
                t.mask_nf(pointer_a, pointer_b)
            elif action == "skip":
                t.skip()
            elif action == "pick":
                t.pick_parallel_embedding(pointer_a)
            if i == idx:
                return t

        return t

    def __len__(self):
        return len(self.state_patches)


def rollout_collate_fn(batch, device=None):
    states = [b[0] for b in batch]
    actions = torch.stack([b[1] for b in batch]).long()
    old_logp = torch.stack([b[2] for b in batch]).float()
    adv = torch.stack([b[3] for b in batch]).float()
    ret = torch.stack([b[4] for b in batch]).float().view(-1)

    if device:
        actions, old_logp, adv, ret = [x.to(device) for x in (actions, old_logp, adv, ret)]
    return states, actions, old_logp, adv, ret
