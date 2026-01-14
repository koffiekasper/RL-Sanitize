import configparser
from typing import Optional
import json


class ConfigReader:
    def __init__(self, config_path: str):
        self.load_config(config_path)

    def load_san_graph(self, san_graph):
        self.D = san_graph.num_node_features

    def _get_optional_float(self, section: str, option: str) -> Optional[float]:
        if self.config.has_option(section, option):
            raw = self.config.get(section, option).strip()
            if raw != "":
                return float(raw)
        return None

    def _get_bool_multi(self, section: str, keys, fallback: bool = False) -> bool:
        for k in keys:
            if self.config.has_option(section, k):
                return self.config.getboolean(section, k)
        return fallback

    def load_config(self, config_path: str):
        self.config = configparser.ConfigParser()
        self.config.read(config_path)

        self.neurons_masknf = self.config.getint('MODEL', 'NeuronsMaskNF')
        self.neurons_dropedge = self.config.getint('MODEL', 'NeuronsDropEdge')
        self.neurons_category = self.config.getint('MODEL', 'NeuronsCategory')
        self.layers_mask_nf = self.config.getint('MODEL', 'LayersMaskNF')
        self.layers_drop_edge = self.config.getint('MODEL', 'LayersDropEdge')

        self.agent = self.config.get('EXPERIMENT', 'Agent')
        self.algorithm = self.config.get('EXPERIMENT', 'Algorithm')
        self.dataset = self.config.get('EXPERIMENT', 'Dataset')
        self.baseline = self.config.get('EXPERIMENT', 'Baseline')
        self.steps_multiplier = self.config.getfloat('EXPERIMENT', 'StepsMultiplier', fallback=None)
        self.random_seed = self.config.getint('EXPERIMENT', 'Seed', fallback=None)

        self.dropout_prob = self.config.getfloat('HYPERPARAMS', 'DropoutProb')
        self.optimizer = self.config.get('HYPERPARAMS', 'Optimizer')
        self.reward_func = self.config.get('HYPERPARAMS', 'RewardFunc')
        self.episodes = self.config.getint('HYPERPARAMS', 'Episodes')
        self.total_steps = self.config.getint('HYPERPARAMS', 'TotalSteps')
        self.lr = self.config.getfloat('HYPERPARAMS', 'LearningRate')
        self.value_lr_coef = self.config.getfloat('HYPERPARAMS', 'ValueLrCoef')
        self.weight_decay = self.config.getfloat('HYPERPARAMS', "WeightDecay") 
        self.gamma = self.config.getfloat('HYPERPARAMS', 'Gamma')
        self.z_dim = self.config.getint('HYPERPARAMS', 'NodeRepDimensionality')
        self.reward_every_step = self.config.getboolean('HYPERPARAMS', 'RewardEveryStep')
        self.reward_scale = self.config.getint('HYPERPARAMS', 'RewardScale', fallback=True)
        self.context_dim = self.config.getint('HYPERPARAMS', 'ContextDim')
        self.category_lr_coef = self.config.getfloat('HYPERPARAMS', 'CategoryLrCoef', fallback=1)
        self.drop_edge_lr_coef = self.config.getfloat('HYPERPARAMS', 'DropEdgeLrCoef', fallback=1)
        self.mask_nf_lr_coef = self.config.getfloat('HYPERPARAMS', 'MaskNfLrCoef', fallback=1)
        self.batch_size = self.config.getint('HYPERPARAMS', 'BatchSize', fallback=1)

        if self.config.has_section('PPO'):
            self.rollout_horizon = self.config.getint('PPO', 'RolloutHorizon')
            self.update_epochs = self.config.getint('PPO', 'UpdateEpochs')
            self.epsilon = self.config.getfloat('PPO', 'Epsilon')
            self.gae_lambda = self.config.getfloat('PPO', 'GaeLambda')
            self.value_coef = self.config.getfloat('PPO', 'ValueCoef')
            self.value_clip_epsilon = self._get_optional_float('PPO', 'ValueClipEpsilon')
            self.kl_limit = self.config.getfloat('PPO', 'KlLimit')
            self.entropy_coef = self.config.getfloat('PPO', 'EntropyCoef')
            
        self.sampled_n = self.config.getint('SampledAlgorithm', 'N')
        
        self.traveling_n_state = self.config.getint('TravelingAgent', 'N_State')
        self.traveling_n_hop = self.config.getint('TravelingAgent', 'N_Hop')
        self.traveling_path = self.config.get('TravelingAgent', 'Path')
        
        self.parallel_n_state = self.config.getint("ParallelUniverse", "N_State", fallback=None)
        self.parallel_n_horizon = self.config.getint("ParallelUniverse", "N_Horizon", fallback=None)
        
        self.use_cluster = self.config.getboolean('TrainTestSplit', 'UseCluster')
        
        self.message_array_length = self.config.getint('MessageExtracting', 'MessageArrayLength')
        self.message_array_offsets = json.loads(self.config.get('MessageExtracting', 'MessageArrayOffsets'))

        self.isolate_action = self.config.get('DEBUG', 'IsolateAction', fallback='')
        self.per_step_accuracy = self.config.getboolean('DEBUG', 'PerStepAccuracy', fallback=False)
        self.per_step_accuracy_amount = self.config.getint('DEBUG', 'PerStepAccuracyAmount', fallback=0)

        self.mlflow_uri = self.config.get('MLFLOW', 'MLFlowUri')
        self.mlflow_experiment_name = self.config.get('MLFLOW', 'ExperimentName')
        self.mlflow_email = self.config.get("MLFLOW", "UserEmail", fallback=None)
        self.token = self.config.get('MLFLOW', 'Token', fallback=None)
        self.log_artifacts_per_step = self.config.getint('MLFLOW', 'LogArtifactsPerStep', fallback=50)
        if not self.token:
            try:
                with open('.token', 'r') as f:
                    self.token = f.readline().strip()
            except FileNotFoundError:
                self.token = ""

        self.checkpoint_keep_every_n = self.config.getint('CHECKPOINT', 'KeepEvery')
        self.checkpoint_keep_newest_n = self.config.getint('CHECKPOINT', 'KeepNewest')
        self.checkpoint_keep_best_n = self.config.getint('CHECKPOINT', 'KeepBestN')
        
        self.dropbox_token_file = self.config.get("DROPBOX", "TokenFile")
        self.dropbox_eps_per_write = self.config.getint("DROPBOX", "EpsPerWrite")
        self.dropbox_enabled = self.config.getboolean("DROPBOX", "Enabled")
        
        self.logger_mlflow_enabled = self.config.getboolean('LOGGINGORCHESTRATOR', 'MlFlowLoggingEnabled')
        self.logger_csv_logging_enabled = self.config.getboolean('LOGGINGORCHESTRATOR', 'CsvLoggingEnabled')
        self.logger_csv_logging_frequency = self.config.getint('LOGGINGORCHESTRATOR', 'CsvLoggingFrequency')