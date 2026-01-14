import os
import gc
import csv
import torch
from tqdm import tqdm
from utils.traintest import eval


class Orchestrator:
    def __init__(
        self,
        data,
        baseline_model,
        config,
        agent,
        pi,
        env,
        action_generator,
        mlflow_logger,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.data = data.to(self.device)

        self.baseline_model = baseline_model.to(self.device)
        self.baseline_model.eval()
        for p in self.baseline_model.parameters():
            p.requires_grad = False

        self.lr = config.lr
        self.episodes = config.episodes
        self.pi = pi
        self.env = env
        self.config = config
        self.agent = agent
        self.action_generator = action_generator
        self.mlflow_logger = mlflow_logger
        
    def _terminal_states_from_rollout(self):
        actions_tensor = self.agent.actions
        T = int(actions_tensor.size(0)) if actions_tensor is not None else 0
        if T == 0:
            return [self.data.clone()]

        dones = getattr(
            self.agent, "dones", torch.zeros(T, dtype=torch.bool, device=self.device)
        ).to(self.device)
        done_idxs = torch.nonzero(dones).view(-1).tolist()
        target_idxs = [t + 1 for t in done_idxs] or [T]

        action_ids = actions_tensor.tolist()
        transforms = [self.action_generator.generate_action(a) for a in action_ids]

        states = []
        current = self.data.clone()
        if hasattr(current, "_skip_states"):
            current._restructuring = True
        current.revert_adjustments()
        cap = set(target_idxs)
        for k in range(0, max(target_idxs) + 1):
            current._refresh_state()
            if k > 0:
                current = transforms[k - 1](current)
            if k in cap:
                states.append(current)
        for state in states:
            if hasattr(state, "_skip_states"):
                current._restructuring = False
                current._skip_states.clear()
        return states

    def fit(
        self,
        episode=-1,
        policy_network_state_dict=None,
        value_state_dict=None,
        optimizer_state_dict=None,
        mlflow_run_id=None,
        checkpoint_reader_writer=None,
        dbx=None,
        logging_orchestrator=None,
    ):

        with self.mlflow_logger.mlflow.start_run(run_id=mlflow_run_id) as run:
            if mlflow_run_id is None:
                self.mlflow_logger.log_params()

            if policy_network_state_dict and optimizer_state_dict and value_state_dict:
                self.agent.load_state_dicts(
                    optimizer_state_dict, policy_network_state_dict, value_state_dict
                )

            tqdm.write(f"Learning rate: {self.lr}")
            bar = tqdm(
                range(episode + 1, self.episodes + 1),
                leave=True,
                position=0,
                desc="Training Episodes",
                initial=episode + 1,
                total=self.episodes,
            )

            acc_before_train = eval(
                self.baseline_model, self.data, self.data.train_mask
            )
            acc_before_val = eval(self.baseline_model, self.data, self.data.val_mask)

            for ep in bar:
                self.data.revert_adjustments()
                self.agent.collect_rollout(self.data)
                self.data._batch_mode = True
                average_loss = self.agent.rollout_phase()
                self.data._batch_mode = False
                rewards = self.agent.rewards
                reward_sum = float(rewards.sum().item()) if rewards.numel() > 0 else 0.0
                reward_mean = (
                    float(rewards.mean().item()) if rewards.numel() > 0 else 0.0
                )
                if self.agent._advantages is not None:
                    adv_all = self.agent._advantages.detach()
                    adv_mean = float(adv_all.mean().item())
                    adv_std = float(adv_all.std().item())
                    adv_min = float(adv_all.min().item())
                    adv_max = float(adv_all.max().item())
                else:
                    adv_mean = adv_std = adv_min = adv_max = 0.0
                ent = (
                    float(self.agent._curr_entropy.mean().item())
                    if self.agent._curr_entropy is not None
                    else 0.0
                )
                approx_kl = getattr(self.agent, "_last_approx_kl", 0.0)
                mean_actor_loss = float(
                    sum(self.agent._actor_losses)
                    / max(1, len(self.agent._actor_losses))
                )
                mean_critic_loss = float(
                    sum(self.agent._critic_losses)
                    / max(1, len(self.agent._critic_losses))
                )

                with torch.no_grad():
                    terminal_states = self._terminal_states_from_rollout()
                    train_accs = [
                        eval(self.baseline_model, s, self.data.train_mask)
                        for s in terminal_states
                    ]
                    val_accs = [
                        eval(self.baseline_model, s, self.data.val_mask)
                        for s in terminal_states
                    ]
                    acc = float(torch.tensor(train_accs).mean().item())
                    val_acc = float(torch.tensor(val_accs).mean().item())

                    print(acc)

                kwargs = {
                    "metrics": {
                        "Loss_Mean": average_loss,
                        "Acc_Train_Before": acc_before_train,
                        "Acc_Train_After": acc,
                        "Acc_Val_Before": acc_before_val,
                        "Acc_Val_After": val_acc,
                        "Reward_Sum": reward_sum,
                        "Reward_Mean": reward_mean,
                        "Loss_Actor_Mean": mean_actor_loss,
                        "Loss_Critic_Mean": mean_critic_loss,
                        "approx_kl": approx_kl,
                        "Entropy_Total": ent,
                        "Entropy_MaskNF": self.agent._curr_entropy_masknf.item(),
                        "Entropy_DropEdge": self.agent._curr_entropy_dropedge.item(),
                        "Entropy_Category": self.agent._curr_entropy_catselect.item(),
                        "Num_MaskNF": self.agent.num_action_categories[0],
                        "Num_Drop_Edge": self.agent.num_action_categories[1],
                        "Num_Skip": self.agent.num_action_categories[2],
                        "Advantage_Mean": adv_mean,
                        "Advantage_std": adv_std,
                    },
                    "checkpoint": {
                        "policy_network": self.agent.policy_network,
                        "value_network": self.agent.value_network,
                        "optimizer": self.agent.optimizer,
                        "score": reward_sum,
                        "logger_orchestrator_metrics_list": logging_orchestrator.metrics_list,
                    },
                    "step": ep,
                }

                if logging_orchestrator:
                    logging_orchestrator.log(**kwargs)

                self.agent.reset_new()
                self.data.reset_state()
                self.env.reset()
                gc.collect()

    def evaluate(self, mask, verbose=True):
        def toggle_params(value):
            for network in [self.agent.policy_network, self.agent.value_network]:
                network.eval()
                if hasattr(network, "cat_select"):
                    network.cat_select.eval()
                    for p in network.cat_select.parameters():
                        p.requires_grad = value
                else:
                    if verbose:
                        print("No cat select found")

                if hasattr(network, "drop_edge"):
                    network.drop_edge.eval()
                    for p in network.drop_edge.parameters():
                        p.requires_grad = value
                else:
                    if verbose:
                        print("No drop edge found")

                if hasattr(network, "mask_nf"):
                    network.mask_nf.eval()
                    for p in network.mask_nf.parameters():
                        p.requires_grad = value
                else:
                    if verbose:
                        print("No masknf found")

        toggle_params(False)
        self.data.revert_adjustments()
        with torch.no_grad():
            def graph_fingerprint(data):
                return {
                    "x_sum": float(data.x.sum()),
                    "x_norm": float(data.x.norm()),
                    "edge_index_sum": int(data.edge_index.sum()),
                    "edge_index_shape": tuple(data.edge_index.shape),
                    "edge_weight_sum": float(data._edge_weights.sum()),
                    "edge_weight_nnz": int((data._edge_weights != 0).sum()),
                    "train_mask_sum": int(data.train_mask.sum()),
                    "val_mask_sum": int(data.val_mask.sum()),
                    "test_mask_sum": int(data.test_mask.sum()),
                    "_state_i": getattr(data, "_state_i", None),
                }
            fingerprint = graph_fingerprint(self.data)
            scores_before = eval(self.baseline_model, self.data, mask, True)
            self.agent.collect_rollout(self.data)
            terminal_states = self._terminal_states_from_rollout()
            sT = terminal_states[-1] if len(terminal_states) > 0 else self.data

            scores_after = eval(self.baseline_model, sT, mask, True)

        toggle_params(True)
        self.data.revert_adjustments()
        self.data.reset_state()

        print(
            f"--- SCORES BEFORE RL-Sanitize ---\n"
            f"Acc: {scores_before['acc']:.4f} | "
            f"Precision: {scores_before['precision']:.4f} | "
            f"Recall: {scores_before['recall']:.4f} | "
            f"F1: {scores_before['f1']:.4f} | "
            f"AUC: {scores_before['auc']:.4f}"
        )

        print(
            f"--- SCORES AFTER RL-Sanitize ---\n"
            f"Acc: {scores_after['acc']:.4f} | "
            f"Precision: {scores_after['precision']:.4f} | "
            f"Recall: {scores_after['recall']:.4f} | "
            f"F1: {scores_after['f1']:.4f} | "
            f"AUC: {scores_after['auc']:.4f}"
        )
        toggle_params(True)
        self.agent.reset_new()

        scores_after["san_graph"] = sT.clone()

        return scores_after
