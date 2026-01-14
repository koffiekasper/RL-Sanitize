import torch
import torch.nn.functional as F


class ReinforceAgent:
    def __init__(self, config, policy_network, value_network, optimizer):
        self.policy_network = policy_network
        self.value_network = value_network
        self.optimizer = optimizer
        self.config = config
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.old_log_probs = []
        self.policy_losses = []
        self.value_losses = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_action_categories = {0: 0, 1: 0, 2: 0, 3:0, 4:0}
        self._entropies_dropedge = []
        self.reset()

    @property
    def entropies_dropedge(self):
        return torch.tensor(self._entropies_dropedge)

    def reset(self):
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.old_log_probs = []
        self.policy_losses = []
        self.value_losses = []
        self.num_action_categories = {0: 0, 1: 0, 2: 0, 3:0, 4:0}
        self._entropies_dropedge.clear()

    def select_action(self, state):
        dist = self.policy_network(state)
        action = dist.sample()
        logp_a = dist.log_prob(action)

        self.log_probs.append(logp_a)

        self.old_log_probs.append(logp_a.detach())

        category, _ = action
        if category == 1:
            ent_d = dist.dist_d.entropy().detach()
            self._entropies_dropedge.append(ent_d)

        self.num_action_categories[category.item()] += 1
        return action

    def estimate_value(self, state):
        return self.value_network(state)

    def learn(self):
        total_loss = self.calc_loss()
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        return total_loss.item()

    def calc_loss(self):
        returns = []
        discounted_return = 0
        for r in reversed(self.rewards):
            discounted_return = r + self.gamma * discounted_return
            returns.insert(0, discounted_return)

        returns = torch.tensor(returns, dtype=torch.float32).to(self.device)

        log_probs_new = torch.stack(self.log_probs)
        log_probs_old = torch.stack(self.old_log_probs)

        values = torch.stack(self.values).squeeze()
        advantages = (returns - values.detach()).to(self.device)

        eps = self.config.epsilon
        ratios = torch.exp(log_probs_new - log_probs_old)

        unclipped = ratios * advantages
        clipped = torch.clamp(ratios, 1 - eps, 1 + eps) * advantages

        policy_loss = -torch.mean(torch.min(unclipped, clipped))

        value_loss = F.mse_loss(values, returns)

        loss = policy_loss + 0.5 * value_loss

        self.policy_losses.append(policy_loss.item())
        self.value_losses.append(value_loss.item())

        return loss

    def load_state_dicts(self, optimizer_state_dict, policy_state_dict, value_state_dict):
        self.optimizer.load_state_dict(optimizer_state_dict)
        self.policy_network.load_state_dict(policy_state_dict)
        self.value_network.load_state_dict(value_state_dict)

    @property
    def gamma(self):
        return self.config.gamma
