import torch
from torch.distributions import Categorical, Bernoulli

class ActionDist:
    def __init__(self, logits_c, logits_m, logits_d, config=None):
        self.device = (
            logits_m.device 
            if torch.is_tensor(logits_m) 
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        logits_c = logits_c.to(self.device)
        logits_m = logits_m.to(self.device)
        logits_d = logits_d.to(self.device)
        self.config = config
        self.dist_c = Categorical(logits=logits_c)
        logits_m_flat = logits_m.flatten()
        logits_d_flat = logits_d.flatten()
        self.dist_m = Categorical(logits=logits_m_flat)
        self.dist_d = Categorical(logits=logits_d_flat)
        self.logits_m = logits_m
        self.logits_d = logits_d


    def sample(self):
        c = self.dist_c.sample()
        if c != 2:
            if getattr(self.config, "isolate_action", None) == "DropEdge":
                c = torch.tensor(1, device=self.device)

        if c == 0:
            return torch.stack((c,self.dist_m.sample())).to(self.device)
        elif c == 1:
            return torch.stack((c,self.dist_d.sample())).to(self.device)
        elif c == 2:
            return torch.stack((c,torch.tensor(0).to(self.device))).to(self.device)

    def log_prob(self, action):
        c, action = action[0], action[1]

        if c == 0:
            logp_c = self.dist_c.log_prob(c)
            logp_a = self.dist_m.log_prob(action)
        elif c == 1:
            logp_c = self.dist_c.log_prob(c)
            logp_a = self.dist_d.log_prob(action)
        elif c == 2:
            logp_c = self.dist_c.log_prob(c)
            logp_a = torch.tensor(0)

        return logp_c + logp_a


    def entropy(self, action=None):
        ent_c = self.dist_c.entropy()
        if action is None:
            return ent_c + (self.dist_m.entropy().mean() + self.dist_d.entropy().mean()) / 2
    
        c = action[0].item() if torch.is_tensor(action[0]) else int(action[0])
        if c == 0:
            return ent_c + self.dist_m.entropy().mean()
        elif c == 1:
            return ent_c + self.dist_d.entropy().mean()
        else:
            return ent_c

class ActionDistTravelingNoMask:
    def __init__(self, logits_c, logits_m, logits_d, config=None):
        self.device = (
            logits_d.device 
            if torch.is_tensor(logits_m) 
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        logits_c = logits_c.to(self.device)
        logits_d = logits_d.to(self.device)
        self.config = config
        self.dist_c = Categorical(logits=logits_c)
        logits_d_flat = logits_d.flatten()
        self.dist_d = Categorical(logits=logits_d_flat)
        self.logits_d = logits_d

    def sample(self):
        c = self.dist_c.sample()

        if c == 0:
            return torch.stack((c,self.dist_d.sample())).to(self.device)
        elif c == 1:
            return torch.stack((c,torch.tensor(0).to(self.device))).to(self.device)

    def log_prob(self, action):
        c, action = action[0], action[1]

        if c == 0:
            logp_c = self.dist_c.log_prob(c)
            logp_a = self.dist_d.log_prob(action)
        elif c == 1:
            logp_c = self.dist_c.log_prob(c)
            logp_a = torch.tensor(0)

        return logp_c + logp_a


    def entropy(self, action=None):
        ent_c = self.dist_c.entropy()
        if action is None:
            return ent_c + self.dist_d.entropy().mean()
    
        c = action[0].item() if torch.is_tensor(action[0]) else int(action[0])
        if c == 0:
            return ent_c + self.dist_d.entropy().mean()
        else:
            return ent_c

class ActionDistFull:
    def __init__(self, probs_c, logits_m, logits_d, config=None):
        device = (
            logits_m.device 
            if torch.is_tensor(logits_m) 
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        probs_c = probs_c.to(device)
        logits_m = logits_m.to(device)
        logits_d = logits_d.to(device)

        self.device = device
        self.config = config

        self.dist_c = Categorical(probs=probs_c)

        logits_m_flat = logits_m.flatten()
        logits_d_flat = logits_d.flatten()

        self.dist_m = Bernoulli(logits=logits_m_flat)
        self.dist_d = Bernoulli(logits=logits_d_flat)

        self.logits_m = logits_m
        self.logits_d = logits_d

    def sample(self):
        c = self.dist_c.sample()

        if getattr(self.config, "isolate_action", None) == "DropEdge":
            c = torch.tensor(1, device=self.device)

        if c == 0:
            return c, self.dist_m.sample().to(self.device)
        else:
            return c, self.dist_d.sample().to(self.device)

    def log_prob(self, action):
        cat, action = action
        cat, action = cat.to(self.device), action.to(self.device)
        if cat == 0:
            logp_c = self.dist_c.log_prob(torch.tensor(0, device=self.device))
            logp_a = self.dist_m.log_prob(action).sum()
        elif cat == 1:
            logp_c = self.dist_c.log_prob(torch.tensor(1, device=self.device))
            logp_a = self.dist_d.log_prob(action).sum()

        return logp_c + logp_a
        
    def entropy(self, action=None):
        ent_c = self.dist_c.entropy()
        if action is None:
            return ent_c + (self.dist_m.entropy().mean() + self.dist_d.entropy().mean()) / 2
    
        c = action[0].item() if torch.is_tensor(action[0]) else int(action[0])
        if c == 0:
            return ent_c + self.dist_m.entropy().mean()
        elif c == 1:
            return ent_c + self.dist_d.entropy().mean()
        else:
            return ent_c

class ActionDistParallel:
    def __init__(self, logits_c, logits_m, logits_d, logits_p, logits_r, config=None):
        self.device = (
            logits_m.device 
            if torch.is_tensor(logits_m) 
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        # move to device
        logits_c = logits_c.to(self.device)
        logits_m = logits_m.to(self.device)
        logits_d = logits_d.to(self.device)
        logits_p = logits_p.to(self.device)

        self.config = config
        self.dist_c = Categorical(logits=logits_c)
        logits_m_flat = logits_m.flatten()
        logits_d_flat = logits_d.flatten()
        logits_p_flat = logits_p.flatten()
        
        self.dist_m = Categorical(logits=logits_m_flat)
        self.dist_d = Categorical(logits=logits_d_flat)
        self.dist_p = Categorical(logits=logits_p_flat)
        self.logits_m = logits_m
        self.logits_d = logits_d
        self.logits_p = logits_p

    def sample(self):
        c = self.dist_c.sample()
        if c not in [2,3,4]:
            if getattr(self.config, "isolate_action", None) == "DropEdge":
                c = torch.tensor(1, device=self.device)

        if c == 0:
            return torch.stack((c,self.dist_m.sample())).to(self.device)
        elif c == 1:
            return torch.stack((c,self.dist_d.sample())).to(self.device)
        elif c == 2:
            return torch.stack((c,torch.tensor(0).to(self.device))).to(self.device)
        elif c == 3:
            return torch.stack((c,self.dist_p.sample())).to(self.device)

    def log_prob(self, action):
        c, action = action[0], action[1]

        if c == 0:
            logp_c = self.dist_c.log_prob(c)
            logp_a = self.dist_m.log_prob(action)
        elif c == 1:
            logp_c = self.dist_c.log_prob(c)
            logp_a = self.dist_d.log_prob(action)
        elif c == 2:
            logp_c = self.dist_c.log_prob(c)
            logp_a = torch.tensor(0)
        elif c == 3:
            logp_c = self.dist_c.log_prob(c)
            logp_a = self.dist_p.log_prob(action)

        return logp_c + logp_a


    def entropy(self, action=None):
        ent_c = self.dist_c.entropy()
        if action is None:
            return ent_c + (self.dist_m.entropy().mean() + self.dist_d.entropy().mean()) / 2
    
        c = action[0].item() if torch.is_tensor(action[0]) else int(action[0])
        if c == 0:
            return ent_c + self.dist_m.entropy().mean()
        elif c == 1:
            return ent_c + self.dist_d.entropy().mean()
        elif c == 2:
            return ent_c
        elif c == 3:
            return ent_c + self.dist_p.entropy().mean()