import torch

class ReinforceAgent:
    def __init__(self, config, policy_network, optimizer):
        self.policy_network = policy_network
        self.optimizer = optimizer
        self.config = config
        self.rewards = []
        self.log_probs = []
        self.num_action_categories = {0: 0, 1: 0, 2: 0, 3:0, 4:0}
        self.reset()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def reset(self):
        self.rewards = []
        self.log_probs = []
        self.num_action_categories = {0: 0, 1: 0, 2: 0, 3:0, 4:0}
        
    def select_action(self, state):
        dist = self.policy_network(state)
        action = dist.sample()
        logp_a = dist.log_prob(action)
        self.log_probs.append(logp_a)
        category, _ = action
        self.num_action_categories[category.item()] += 1
        return action
        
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
        log_probs = torch.stack(self.log_probs)

        total_loss = torch.sum(-returns * log_probs)
        
        return total_loss
    
    def load_state_dicts(self, optimizer_state_dict, policy_state_dict, value_dict):
        self.optimizer.load_state_dict(optimizer_state_dict)
        self.policy_network.load_state_dict(policy_state_dict)
    
    @property
    def gamma(self):
        return self.config.gamma
