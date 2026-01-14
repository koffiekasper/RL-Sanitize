import numpy as np
import random
import argparse
import torch
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid, WikiCS
from torch_geometric.utils import index_sort, narrow, select, sort_edge_index
from torch_geometric.utils.map import map_index
from pyg_lib.partition import metis
from torch_geometric.index import index2ptr, ptr2index
import pickle
import sys, os

# Local imports
# --- EXPERIMENTAL
from utils.predict_correct_incorrect import MLP3Layer as MLP_Correct_Incorrect, TrainTester as Correctness_TrainTester
# --- Env import
from env import RLSanitizeEnv
# --- Agents import
from agents.ppo import PPOAgent
from agents.reinforce import ReinforceAgent
from agents.reinforce_baseline import ReinforceAgent as ReinforceAgentBaseline
# --- Orchestrators import
from orchestrators.orchestrator_ppo import Orchestrator as OrchestratorPPO
from orchestrators.orchestrator import Orchestrator as OrchestratorREINFORCE
from orchestrators.orchestrator_reinforce_baseline import Orchestrator as OrchestratorREINFORCEBaseline
# --- Algorithms import
from algorithms.singular_action_full_graph import PolicyNetwork as PolicyNetworkSingleton
from algorithms.full import PolicyNetwork as PolicyNetworkFull
from algorithms.sampled import PolicyNetwork as PolicyNetworkSampled
from algorithms.traveling_agent import PolicyNetwork as PolicyNetworkTravelingAgent
from algorithms.traveling_agent_no_masknf_context_encoder import PolicyNetwork as PolicyNetworkTravelingAgentNoMaskNFContextEncoder
from algorithms.traveling_agent_no_masknf import PolicyNetwork as PolicyNetworkTravelingAgentNoMaskNF
from algorithms.traveling_agent_no_masknf_context_encoder_attention import PolicyNetwork as PolicyNetworkTravelingAgentNoMaskNFContextEncoderAttention 
from algorithms.traveling_agent_context_encoder import PolicyNetwork as PolicyNetworkTravelingAgentContextEncoder
from algorithms.traveling_agent_context_encoder_message_extracted import PolicyNetwork as PolicyNetworkTravelingAgentContextEncoderMessageExtracted
from algorithms.parallel_universe import PolicyNetwork as PolicyNetworkParallelUniverse
# --- Utils import
from utils.traintest import train, eval
from utils.SanitationGraphData import SanitationGraph, SanitationGraphSampled, SanitationGraphTravelingAgent, SanitationGraphParallelUniverse
from utils.config_reader import ConfigReader
from utils.generate_action import ActionGeneratorGlobal as ActionGenerator
from utils.checkpoint import CheckpointReaderWriter
from utils.per_step_accuracy import PerStepAccuracy
from utils.dropbox_handler import DropboxHandler
from utils.logger_orchestrator import LoggerOrchestrator
# --- Baselines import
from baselines.gcn import GCN, GCN_Extract_Msg, GCN_Parallel_Universe
# --- MLFlow logger import
from utils.mlflow_logger import MLFLow_Logger
# --- TwiBot-20 Imports
from baselines.BotRGCN.Dataset import Twibot20
from baselines.BotRGCN.model import BotRGCN

parser = argparse.ArgumentParser(description="Run RL-Sanitize experiment")
parser.add_argument("--config", type=str, required=True, help="Path to config.ini file")
parser.add_argument("--checkpoint-folder", type=str, required=False, help="Path to write the checkpoints to.")
parser.add_argument("--eval-mode", action='store_true', help="Evaluation mode.")
parser.add_argument("--verbose", action='store_true', help="Verbosity.")
parser.add_argument("--eval-network-file", type=str, required=False, help="For eval mode: What file to load from.")
parser.add_argument("--override-steps", type=int, required=False, help="When evaluating a model, override the nubmer of steps for it to take.")
parser.add_argument("--override-seed", type=int, required=False, help="When evaluating a model, override the random seed.")
parser.add_argument("--num-evals", type=int, required=False, help="When evaluating a model, number of evaluation runs.")
parser.add_argument("--import-baseline", type=str, required=False, help="Bsaeline model to import.")
parser.add_argument("--export-baseline", action='store_true', required=False, help="Whether to export the baseline to pickled_folder.")
parser.add_argument("--eval-export-g-prime", action='store_true', required=False, help="If set, will export G' after the first evaluation run to the pickled_files folder.")
parser.add_argument("--eval-train-gcn-network-on", action='store_true', required=False, help="If set, will read ./pickled_files/san_graph and train it using the GCN setup.")
parser.add_argument("--quiet", action="store_true", required=False, help="If set, will redirect the stdout to /dev/null")
args = parser.parse_args()

if args.quiet:
    sys.stdout = open(os.devnull, 'w')
    sys.stderr = open(os.devnull, 'w')

config = ConfigReader(args.config)
mlflow_logger = MLFLow_Logger(config)
checkpoint_folder = args.checkpoint_folder
override_steps = args.override_steps
override_seed = args.override_seed
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
val_test_ratio = 0.5
karate_train_val_switch = True

# --- Set up Dropbox
dbx = DropboxHandler(config)

random.seed(config.random_seed)
np.random.seed(config.random_seed)
torch.manual_seed(config.random_seed)

# --- Set GPU seed
if torch.cuda.is_available():
    torch.cuda.manual_seed(config.random_seed)
    torch.cuda.manual_seed_all(config.random_seed) 
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False    

# --- Initialize Dataset
transform = T.NormalizeFeatures()
if config.dataset == 'TwiBot-20':
    dataset = Twibot20('./baselines/BotRGCN/Data/processed_data/', 'cuda', process=False)
    des_tensor,tweets_tensor,num_prop,category_prop,edge_index,edge_type,labels,train_idx,val_idx,test_idx=dataset.dataloader()
    embedding_size,dropout,lr,weight_decay=128,0.3,1e-3,5e-3
    san_graph = SanitationGraphTravelingAgent(
        edge_index = edge_index,
        edge_types = edge_type,
        node_labels = labels,
        node_features = {
            "des": des_tensor, #des,tweet,num_prop,cat_prop,edge_index,edge_type
            "tweet": tweets_tensor,
            "num_prop": num_prop,
            "cat_prop": category_prop
        },
        train_mask = train_idx,
        val_mask = val_idx,
        test_mask = test_idx,
        model_forward_parameters = {"des":"des", "tweet":"tweet", "num_prop" : "num_prop", "cat_prop" : "cat_prop", "edge_index" : "edge_index", "edge_types" : "edge_types", "edge_weight" : "_edge_weights" },
        N_state = config.traveling_n_state, N_hop = config.traveling_n_hop,
        path = 'bfs',
        config = config
    ).to(device)

elif config.dataset == 'TwiBot-22':
    raise NotImplementedError
else:
    if config.dataset == 'PubMed':
        dataset = Planetoid(root='/tmp/PubMed', name='PubMed', transform = transform)
    elif config.dataset == 'Cora':
        dataset = Planetoid(root='/tmp/Cora', transform = transform, name='Cora')
    elif config.dataset == 'CiteSeer':
        dataset = Planetoid(root='/tmp/CiteSeer', transform = transform, name='CiteSeer')
    elif config.dataset == 'WikiCS':
        dataset = WikiCS(transform = transform, root="/tmp/WikiCS")
        dataset.train_mask = dataset.train_mask[:,0]
        dataset.val_mask = dataset.val_mask[:,0]
        dataset.data.train_mask = dataset.data.train_mask[:,0]
        dataset.data.val_mask = dataset.data.val_mask[:,0]
    else:
        raise ValueError("Please provide a valid dataset")
    if not hasattr(dataset._data, "edge_types"):
        dataset._data.edge_types = torch.ones((dataset.data.edge_index.shape[1]))
    elif config.algorithm == 'TravelingAgent':
        raise NotImplementedError
    san_graph = SanitationGraph(node_features = {"x": dataset.data.x}, 
                            node_labels = dataset.data.y, 
                            edge_index = dataset.data.edge_index,
                            edge_types = dataset._data.edge_types,
                            edge_attr = dataset._data.edge_attr,
                            train_mask = dataset.data.train_mask,
                            test_mask = dataset.data.test_mask,
                            val_mask = dataset.data.val_mask,
                            model_forward_parameters = {"x" : "x", "edge_index" : "edge_index", "edge_weights" : "_edge_weights"})
# --- Load graph to config
config.load_san_graph(san_graph)



# --- Initialize baseline model
if config.baseline == "GCN":
    if config.algorithm == 'TravelingAgentContextEncoder_Msg' or config.algorithm == 'ParallelUniverse':
        if config.algorithm == "ParallelUniverse":
            baseline = GCN_Parallel_Universe(config.z_dim, san_graph, 1)
        else:
            baseline= GCN_Extract_Msg(config.z_dim, san_graph, 1, config)
        if args.import_baseline:
            baseline_state_dict = torch.load(args.import_baseline, map_location=device, weights_only=False)
            baseline.load_state_dict(baseline_state_dict)
        else:
            optimizer = torch.optim.Adam(baseline.parameters(), lr=0.01, weight_decay=5e-4)
            
            if args.eval_train_gcn_network_on:
                san_graph = pickle.loads("./pickled_files/san_graph.pt") 
                
            baseline = train(baseline, san_graph, optimizer, 10)
            baseline.eval()
            for p in baseline.parameters():
                p.requires_grad = False 
            if args.export_baseline:
                torch.save(baseline.state_dict(), './pickled_files/baseline_state_dict.pt')
            
            if args.eval_train_gcn_network_on:
                quit()
            

    else:
        baseline= GCN(config.z_dim, san_graph, 1)
        if args.import_baseline:
            baseline_state_dict = torch.load(args.import_baseline, map_location=device, weights_only=False)
            baseline.load_state_dict(baseline_state_dict)
        else:
            optimizer = torch.optim.Adam(baseline.parameters(), lr=0.01, weight_decay=5e-4)
            if args.eval_train_gcn_network_on:
                with open("./pickled_files/san_graph.pt", "rb") as f:
                    san_graph = pickle.load(f) 
            baseline = train(baseline, san_graph, optimizer, 10)
            baseline.eval()
            for p in baseline.parameters():
                p.requires_grad = False 
            if args.export_baseline:
                torch.save(baseline.state_dict(), './pickled_files/baseline_state_dict.pt')
            if args.eval_train_gcn_network_on:
                quit()
elif config.baseline == 'BotRGCN':
    baseline = BotRGCN(num_prop_size=5,cat_prop_size=3,embedding_dimension=embedding_size).to(device)
    baseline_state_dict = torch.load('./baselines/BotRGCN/BotRGCN.pt', map_location=device, weights_only=False)
    baseline.load_state_dict(baseline_state_dict)
elif config.baseline == 'BotRGT':
    raise NotImplementedError
elif config.baseline == 'TMTM':
    raise NotImplementedError


if override_seed:
    config.random_seed = override_seed
    random.seed(config.random_seed)
    np.random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)

    # --- Set GPU seed
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.random_seed)
        torch.cuda.manual_seed_all(config.random_seed) 
        
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False    

# --- Per Step Accuracy debugger
per_step_accuracy = None
if config.per_step_accuracy:
    per_step_accuracy = PerStepAccuracy(baseline, san_graph.clone(), mlflow_logger, config)

# --- Initialize policy network
if config.algorithm == 'Singleton':
    pi = PolicyNetworkSingleton(config = config, n_dim = san_graph.num_features, 
                    num_y = san_graph.num_classes, baseline_model = baseline,
                    mode = 'actor')
elif config.algorithm == 'Full':
    pi = PolicyNetworkFull(config = config, n_dim = san_graph.num_features, 
                    num_y = san_graph.num_classes, baseline_model = baseline,
                    mode = 'actor')
elif config.algorithm == 'Sampled':
    san_graph = SanitationGraphSampled(node_features = {"x": dataset.data.x}, 
                                node_labels = dataset.data.y, 
                                edge_index = dataset.data.edge_index,
                                edge_types = dataset._data.edge_types,
                                edge_attr = dataset._data.edge_attr,
                                train_mask = dataset.data.train_mask,
                                test_mask = dataset.data.test_mask,
                                val_mask = dataset.data.val_mask,
                                model_forward_parameters = {"x" : "x", "edge_index" : "edge_index", "edge_weights" : "_edge_weights"},
                                N = config.sampled_n, config=config) 
    pi = PolicyNetworkSampled(config = config, n_dim = san_graph.num_features, 
                    num_y = san_graph.num_classes, baseline_model = baseline,
                    mode = 'actor')
    v = PolicyNetworkSampled(config = config, n_dim = san_graph.num_features, 
                    num_y = san_graph.num_classes, baseline_model = baseline,
                    mode = 'critic')
    
elif config.algorithm == 'TravelingAgent':
    san_graph = SanitationGraphTravelingAgent(node_features = {"x": dataset.data.x}, 
                                node_labels = dataset.data.y, 
                                edge_index = dataset.data.edge_index,
                                edge_types = dataset._data.edge_types,
                                edge_attr = dataset._data.edge_attr,
                                train_mask = dataset.data.train_mask,
                                test_mask = dataset.data.test_mask,
                                val_mask = dataset.data.val_mask,
                                model_forward_parameters = {"x" : "x", "edge_index" : "edge_index", "edge_weights" : "_edge_weights"},
                                N_state = config.traveling_n_state, N_hop = config.traveling_n_hop,
                                path = config.traveling_path, config=config) 
    pi = PolicyNetworkTravelingAgent(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'actor')
    v = PolicyNetworkTravelingAgent(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'critic')
elif config.algorithm == 'TravelingAgentContextEncoder':
    if config.dataset != "TwiBot-20":
        san_graph = SanitationGraphTravelingAgent(node_features = {"x": dataset.data.x}, 
                                    node_labels = dataset.data.y, 
                                    edge_index = dataset.data.edge_index,
                                    edge_types = dataset._data.edge_types,
                                    edge_attr = dataset._data.edge_attr,
                                    train_mask = dataset.data.train_mask,
                                    test_mask = dataset.data.test_mask,
                                    val_mask = dataset.data.val_mask,
                                    model_forward_parameters = {"x" : "x", "edge_index" : "edge_index", "edge_weights" : "_edge_weights"},
                                    N_state = config.traveling_n_state, N_hop = config.traveling_n_hop,
                                    path = config.traveling_path) 
    pi = PolicyNetworkTravelingAgentContextEncoder(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'actor')
    v = PolicyNetworkTravelingAgentContextEncoder(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'critic')
elif config.algorithm == 'TravelingAgentContextEncoder_Msg':
    san_graph = SanitationGraphTravelingAgent(node_features = {"x": dataset.data.x}, 
                                node_labels = dataset.data.y, 
                                edge_index = dataset.data.edge_index,
                                edge_types = dataset._data.edge_types,
                                edge_attr = dataset._data.edge_attr,
                                train_mask = dataset.data.train_mask,
                                test_mask = dataset.data.test_mask,
                                val_mask = dataset.data.val_mask,
                                model_forward_parameters = {"x" : "x", "edge_index" : "edge_index", "edge_weights" : "_edge_weights"},
                                N_state = config.traveling_n_state, N_hop = config.traveling_n_hop,
                                path = config.traveling_path, config = config) 
    pi = PolicyNetworkTravelingAgentContextEncoderMessageExtracted(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'actor')
    v = PolicyNetworkTravelingAgentContextEncoderMessageExtracted(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'critic')
elif config.algorithm == 'TravelingAgentNoMaskNF':
    san_graph = SanitationGraphTravelingAgent(node_features = {"x": dataset.data.x}, 
                                node_labels = dataset.data.y, 
                                edge_index = dataset.data.edge_index,
                                edge_types = dataset._data.edge_types,
                                edge_attr = dataset._data.edge_attr,
                                train_mask = dataset.data.train_mask,
                                test_mask = dataset.data.test_mask,
                                val_mask = dataset.data.val_mask,
                                model_forward_parameters = {"x" : "x", "edge_index" : "edge_index"},
                                N_state = config.traveling_n_state, N_hop = config.traveling_n_hop,
                                path = config.traveling_path) 
    pi = PolicyNetworkTravelingAgentNoMaskNF(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'actor')
    v = PolicyNetworkTravelingAgentNoMaskNF(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'critic')
elif config.algorithm == 'TravelingAgentNoMaskNFContextEncoder':
    san_graph = SanitationGraphTravelingAgent(node_features = {"x": dataset.data.x}, 
                                node_labels = dataset.data.y, 
                                edge_index = dataset.data.edge_index,
                                edge_types = dataset._data.edge_types,
                                edge_attr = dataset._data.edge_attr,
                                train_mask = dataset.data.train_mask,
                                test_mask = dataset.data.test_mask,
                                val_mask = dataset.data.val_mask,
                                model_forward_parameters = {"x" : "x", "edge_index" : "edge_index"},
                                N_state = config.traveling_n_state, N_hop = config.traveling_n_hop,
                                path = config.traveling_path) 
    pi = PolicyNetworkTravelingAgentNoMaskNFContextEncoder(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'actor')
    v = PolicyNetworkTravelingAgentNoMaskNFContextEncoder(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'critic')
elif config.algorithm == 'TravelingAgentNoMaskNFContextEncoderAttention':
    san_graph = SanitationGraphTravelingAgent(node_features = {"x": dataset.data.x}, 
                                node_labels = dataset.data.y, 
                                edge_index = dataset.data.edge_index,
                                edge_types = dataset._data.edge_types,
                                edge_attr = dataset._data.edge_attr,
                                train_mask = dataset.data.train_mask,
                                test_mask = dataset.data.test_mask,
                                val_mask = dataset.data.val_mask,
                                model_forward_parameters = {"x" : "x", "edge_index" : "edge_index"},
                                N_state = config.traveling_n_state, N_hop = config.traveling_n_hop,
                                path = config.traveling_path) 
    pi = PolicyNetworkTravelingAgentNoMaskNFContextEncoderAttention(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'actor')
    v = PolicyNetworkTravelingAgentNoMaskNFContextEncoderAttention(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'critic')
elif config.algorithm == 'ParallelUniverse':
    san_graph = SanitationGraphParallelUniverse(node_features = {"x": dataset.data.x}, 
                                node_labels = dataset.data.y, 
                                edge_index = dataset.data.edge_index,
                                edge_types = dataset._data.edge_types,
                                edge_attr = dataset._data.edge_attr,
                                train_mask = dataset.data.train_mask,
                                test_mask = dataset.data.test_mask,
                                val_mask = dataset.data.val_mask,
                                model_forward_parameters = {"x" : "x", "edge_index" : "edge_index", "edge_weights" : "_edge_weights", "parallel_mappings": "_parallel_representations"},
                                config = config, baseline=baseline)  
    san_graph.state
    pi = PolicyNetworkParallelUniverse(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'actor')
    v = PolicyNetworkParallelUniverse(config = config, n_dim = san_graph.num_features,
                                     num_y = san_graph.num_classes, baseline_model = baseline,
                                     mode = 'critic')


# --- Override train / test splits if set (EXPERIMENTAL FEATURE)
if config.use_cluster:
    row, index = sort_edge_index(san_graph.edge_index, num_nodes=san_graph.num_nodes)
    indptr = index2ptr(row, size=san_graph.num_nodes)
    cluster = metis(
        indptr.cpu(),
        index.cpu(),
        3,
        recursive = False
    ).to(san_graph.device)
    train_edge_mask = (cluster == 0) | (cluster == 1)
    test_edge_mask = cluster == 2
    
    src, dst = san_graph.edge_index
    edge_index_clusters = torch.where(
        cluster[src] == cluster[dst],
        cluster[src],
        torch.tensor(-1)
    )
    
    edge_index_clusters[edge_index_clusters == 1] = 0
    edge_index_clusters[edge_index_clusters == 2] = 1
    
    # --- Set up edge index, override train and test and val masks
    if args.eval_mode:
        san_graph.set_clusters(
            edge_index_clusters == 1
        )
        san_graph.train_mask = torch.zeros(san_graph.edge_index.size(1), dtype=int)[(edge_index_clusters == 1).cpu()]
        san_graph.val_mask = torch.zeros(san_graph.edge_index.size(1), dtype=int)
        san_graph.test_mask = torch.zeros(san_graph.edge_index.size(1), dtype=int)
    else:    
        print(type(san_graph))
        san_graph.set_clusters(
            edge_index_clusters == 0
        )
        san_graph.train_mask = train_edge_mask # set to test_edge_mask for smaller cluster in train
        san_graph.val_mask = torch.zeros(san_graph.edge_index.size(1), dtype=int)
        san_graph.test_mask = torch.zeros(san_graph.edge_index.size(1), dtype=int)

san_graph.feat_extractor = baseline
action_generator = ActionGenerator(san_graph, config)
    
    
# --- Initialize environment
kwargs = {}
if per_step_accuracy != None:
    kwargs["per_step_accuracy"] = per_step_accuracy

env = RLSanitizeEnv(baseline_model = baseline,
                    dataset = san_graph,
                    config = config,
                    action_generator=action_generator,
                    **kwargs)

# --- Agent-specific initializations
if config.agent == 'REINFORCE':
    optimizer = torch.optim.Adam([
        {"params": list(pi.mask_nf.parameters()), "lr": config.lr * config.mask_nf_lr_coef, "weight_decay": config.weight_decay},
        {"params": list(pi.drop_edge.parameters()), "lr": config.lr * config.drop_edge_lr_coef, "weight_decay": config.weight_decay},
        {"params": list(pi.cat_select.parameters()), "lr": config.lr * config.category_lr_coef, "weight_decay": config.weight_decay},
    ])
    agent = ReinforceAgent(config = config,
                           policy_network = pi,
                           optimizer = optimizer)
    orch = OrchestratorREINFORCE(data = san_graph, baseline_model = baseline,
                                 config = config, agent = agent,
                                 pi = pi, env = env, mlflow_logger=mlflow_logger)
elif config.agent == 'REINFORCE_Baseline':
    optimizer = torch.optim.Adam([
        {"params": list(pi.mask_nf.parameters()), "lr": config.lr * config.mask_nf_lr_coef, "weight_decay": config.weight_decay},
        {"params": list(pi.drop_edge.parameters()), "lr": config.lr * config.drop_edge_lr_coef, "weight_decay": config.weight_decay},
        {"params": list(pi.cat_select.parameters()), "lr": config.lr * config.category_lr_coef, "weight_decay": config.weight_decay},
        {"params": list(v.parameters()), "lr": config.lr * config.value_lr_coef, "weight_decay": config.weight_decay}
    ])
    agent = ReinforceAgentBaseline(config = config,
                           policy_network = pi,
                           value_network = v,
                           optimizer = optimizer)
    orch = OrchestratorREINFORCEBaseline(data = san_graph, baseline_model = baseline,
                                 config = config, agent = agent,
                                 pi = pi, env = env, mlflow_logger=mlflow_logger)
 
elif config.agent == 'PPO':
    if config.agent == 'ParallelUniverse':
        optimizer = torch.optim.Adam([
            {"params": list(pi.mask_nf.parameters()), "lr": config.lr * config.mask_nf_lr_coef, "weight_decay": config.weight_decay},
            {"params": list(pi.drop_edge.parameters()), "lr": config.lr * config.drop_edge_lr_coef, "weight_decay": config.weight_decay},
            {"params": list(pi.cat_select.parameters()), "lr": config.lr * config.category_lr_coef, "weight_decay": config.weight_decay},
            {"params": list(v.parameters()), "lr": config.lr * config.value_lr_coef, "weight_decay": config.weight_decay},
            {"params": list(pi.pick.parameters()), "lr" : config.lr, "weight_decay": config.weight_decay},
            {"params": list(pi.edge_encoder.parameters()), "lr": config.lr, "weight_decay": config.weight_decay},
            
        ])
    else:
        if hasattr(pi, "edge_encoder"):
            optimizer = torch.optim.Adam([
                {"params": list(pi.mask_nf.parameters()), "lr": config.lr * config.mask_nf_lr_coef, "weight_decay": config.weight_decay},
                {"params": list(pi.drop_edge.parameters()), "lr": config.lr * config.drop_edge_lr_coef, "weight_decay": config.weight_decay},
                {"params": list(pi.cat_select.parameters()), "lr": config.lr * config.category_lr_coef, "weight_decay": config.weight_decay},
                {"params": list(v.parameters()), "lr": config.lr * config.value_lr_coef, "weight_decay": config.weight_decay},
                {"params": list(pi.edge_encoder.parameters()), "lr": config.lr, "weight_decay": config.weight_decay},
            ])
        else:
            optimizer = torch.optim.Adam([
                {"params": list(pi.mask_nf.parameters()), "lr": config.lr * config.mask_nf_lr_coef, "weight_decay": config.weight_decay},
                {"params": list(pi.drop_edge.parameters()), "lr": config.lr * config.drop_edge_lr_coef, "weight_decay": config.weight_decay},
                {"params": list(pi.cat_select.parameters()), "lr": config.lr * config.category_lr_coef, "weight_decay": config.weight_decay},
                {"params": list(v.parameters()), "lr": config.lr * config.value_lr_coef, "weight_decay": config.weight_decay},
            ])
    agent = PPOAgent(policy_network = pi,
                        config = config,
                        value_network = v,
                        optimizer = optimizer,
                        env = env,
                        action_generator=action_generator)
    orch = OrchestratorPPO(data = san_graph, baseline_model = baseline,
                        config = config, agent = agent, 
                        pi = pi, env = env, action_generator=action_generator,
                        mlflow_logger=mlflow_logger)
if not args.eval_mode:
    # --- Run framework
    if checkpoint_folder:
        checkpoint_reader_writer = CheckpointReaderWriter(checkpoint_folder, config.mlflow_experiment_name, config= config)
        LoggerOrch = LoggerOrchestrator(mlflow_logger=mlflow_logger, config = config, write_folder=checkpoint_folder, checkpoint_reader_writer=checkpoint_reader_writer)
        latest_path, latest_episode = checkpoint_reader_writer.get_latest_checkpoint()
        if latest_path == None and latest_episode == None:
            print(f"No experiment checkpoint folder {checkpoint_folder} found; A new folder will be created.")
            orch.fit(checkpoint_reader_writer=checkpoint_reader_writer, dbx=dbx, logging_orchestrator = LoggerOrch)
        else:
            print(f"Experiment folder {checkpoint_folder} found; Loading latest episode: {latest_episode}...") 
            env.curr_ep = latest_episode
            policy_network_state_dict, value_network_state_dict, optimizer_state_dict, mlflow_run_id, logger_orchestrator_metrics_list = checkpoint_reader_writer.read(latest_episode, device=device)
            LoggerOrch.load_metrics(logger_orchestrator_metrics_list)
            

                
            orch.fit(episode=latest_episode, policy_network_state_dict= policy_network_state_dict,
                    optimizer_state_dict=optimizer_state_dict, mlflow_run_id=mlflow_run_id, checkpoint_reader_writer = checkpoint_reader_writer, value_state_dict = value_network_state_dict, dbx = dbx, logging_orchestrator = LoggerOrch)
    else:
        LoggerOrch = LoggerOrchestrator(mlflow_logger=mlflow_logger, config = config, write_folder=checkpoint_folder, checkpoint_reader_writer=None)
        orch.fit(logging_orchestrator = LoggerOrch)
else:
    # --- Eval mode
    if not args.eval_network_file:
        raise RuntimeError("You must provide the argument --eval-network-file <path>.")
    checkpoint_reader_writer = CheckpointReaderWriter(None, config.mlflow_experiment_name, config = config)
    policy_state_dict, value_state_dict, optimizer_state_dict, _, _  = checkpoint_reader_writer.read_file(args.eval_network_file)
    orch.agent.load_state_dicts(optimizer_state_dict, policy_state_dict, value_state_dict)
    
    if override_steps:
        orch.config.total_steps = override_steps
        orch.config.rollout_horizon = override_steps
        orch.env.total_steps = override_steps
        
    if args.num_evals:
        results = []
        for i in range(args.num_evals):
            print(f"--- Eval round {i} ---")
            results.append(orch.evaluate(san_graph.test_mask, args.verbose))
            
            if args.eval_export_g_prime:
                with open('./pickled_files/san_graph.pt', 'wb') as f:
                    pickle.dump(results[-1]["san_graph"], f)
                quit()
            del results[-1]["san_graph"]
        means = {
            "acc" : [],
            "precision": [],
            "recall" : [],
            "f1": [],
            "auc" : []
        }
        for r in results:
            for key, val in r.items():
                means[key].append(val)

                
        for key, val in means.items():
            print(f"Mean {key}: {sum(val) / len(val)}")
    else:
        orch.evaluate(san_graph.test_mask, args.verbose)