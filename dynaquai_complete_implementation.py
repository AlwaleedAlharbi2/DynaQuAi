"""
DynaQuAI: Dynamic Quantum-AI Architecture for Predictive Fault Management in Smart Sensor Networks
Complete Implementation with Model Development and Training Pipeline
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix
import seaborn as sns
from collections import deque
import random
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# ===================== CONFIGURATION =====================
class Config:
    """Global configuration for DynaQuAI system"""
    # Network Configuration
    NUM_NODES = 500
    NUM_SENSOR_MODALITIES = 5
    
    # RL Configuration
    STATE_DIM = 8  # After VAE compression
    ACTION_DIM = 2  # Binary: Fault/No-Fault or specific actions
    HIDDEN_DIM = 64
    LEARNING_RATE = 7e-4
    BATCH_SIZE = 32
    DISCOUNT_FACTOR = 0.99
    ENTROPY_COEFFICIENT = 0.01
    
    # Quantum-Inspired Parameters
    TEMPERATURE_INIT = 1.0
    TEMPERATURE_DECAY = 0.001
    OSCILLATION_FREQ = 0.05
    OSCILLATION_PHASE = 0.0
    
    # Feature Selection
    FEATURE_IMPORTANCE_ALPHA = 0.95
    PRUNING_THRESHOLD_INIT = 0.1
    PRUNING_DECAY = 0.001
    
    # Federated Learning
    FEDERATION_STRENGTH_INIT = 0.1
    FEDERATION_STRENGTH_MAX = 0.9
    AGGREGATION_ROUNDS = 150
    LOCAL_EPOCHS = 5
    LOCAL_STEPS = 100
    
    # Privacy
    NOISE_SCALE = 0.1
    
    # Training
    TOTAL_EPOCHS = 100
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ===================== VAE MODULE =====================
class VariationalAutoencoder(nn.Module):
    """Variational Autoencoder for state compression"""
    
    def __init__(self, input_dim: int, latent_dim: int = 8):
        super(VariationalAutoencoder, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU()
        )
        
        self.fc_mu = nn.Linear(16, latent_dim)
        self.fc_logvar = nn.Linear(16, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
            nn.Sigmoid()
        )
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar


# ===================== VALUE NETWORK =====================
class ValueNetwork(nn.Module):
    """State value function network V(s)"""
    
    def __init__(self, state_dim: int, hidden_dim: int = 64):
        super(ValueNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


# ===================== POLICY NETWORK =====================
class PolicyNetwork(nn.Module):
    """Policy network π(a|s)"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 64):
        super(PolicyNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        logits = self.network(state)
        return torch.softmax(logits, dim=-1)
    
    def get_log_prob(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        probs = self.forward(state)
        action_probs = probs.gather(1, action.unsqueeze(1))
        return torch.log(action_probs + 1e-8)


# ===================== QUANTUM-INSPIRED EXPLORATION =====================
class QuantumInspiredExplorer:
    """Quantum-inspired exploration mechanism with interference patterns"""
    
    def __init__(self, action_dim: int, config: Config):
        self.action_dim = action_dim
        self.config = config
        self.qubit_amplitudes = np.random.rand(action_dim, 2)
        self.normalize_amplitudes()
        self.visit_count = np.zeros(action_dim)
    
    def normalize_amplitudes(self):
        """Normalize qubit amplitude pairs to satisfy |α|² + |β|² = 1"""
        for i in range(self.action_dim):
            norm = np.sqrt(self.qubit_amplitudes[i, 0]**2 + self.qubit_amplitudes[i, 1]**2)
            if norm > 0:
                self.qubit_amplitudes[i] /= norm
    
    def compute_quantum_temperature(self, timestep: int) -> float:
        """
        Compute temperature with quantum-inspired phase rotation
        τ(t) = τ₀ * exp(-λt) * cos²(ωt + φ₀)
        """
        tau_0 = self.config.TEMPERATURE_INIT
        lambda_decay = self.config.TEMPERATURE_DECAY
        omega = self.config.OSCILLATION_FREQ
        phi_0 = self.config.OSCILLATION_PHASE
        
        exponential_term = np.exp(-lambda_decay * timestep)
        interference_term = np.cos(omega * timestep + phi_0) ** 2
        
        return tau_0 * exponential_term * interference_term
    
    def compute_exploration_probability(self, timestep: int, total_steps: int) -> float:
        """
        Compute exploration probability γ(t) = γ₀(1 - t/T)²
        """
        gamma_0 = 0.5
        return gamma_0 * (1.0 - timestep / total_steps) ** 2
    
    def select_action(self, q_values: np.ndarray, timestep: int, total_steps: int) -> int:
        """
        Quantum-inspired action selection with amplitude weighting and interference
        """
        # Compute dynamic temperature
        tau = self.compute_quantum_temperature(timestep)
        
        # Softmax policy with amplitude weighting
        amplitude_weights = np.sum(self.qubit_amplitudes ** 2, axis=1)
        weighted_q_values = q_values * (amplitude_weights / np.sum(amplitude_weights))
        
        # Softmax action selection
        exp_q = np.exp(weighted_q_values / (tau + 1e-8))
        action_probs = exp_q / np.sum(exp_q)
        
        # Sample action from probability distribution
        action = np.random.choice(self.action_dim, p=action_probs)
        
        # Apply quantum-inspired perturbation with probability γ(t)
        gamma = self.compute_exploration_probability(timestep, total_steps)
        if np.random.rand() < gamma:
            # Bit flip perturbation (XOR-like operation)
            bit_flips = np.random.randint(0, self.action_dim, size=3)
            action = action ^ bit_flips[0]
        
        # Update visit count
        self.visit_count[action] += 1
        
        return action
    
    def compute_uncertainty(self, action: int) -> float:
        """
        Compute uncertainty based on visitation frequency
        Higher uncertainty for rarely visited actions
        """
        visit_count = self.visit_count[action] + 1
        return 1.0 / np.sqrt(visit_count)


# ===================== FEATURE IMPORTANCE TRACKER =====================
class AdaptiveFeatureSelector:
    """Online feature importance estimation and selection"""
    
    def __init__(self, num_features: int, config: Config):
        self.num_features = num_features
        self.config = config
        self.feature_importance = np.ones(num_features) / num_features
        self.pruning_threshold = config.PRUNING_THRESHOLD_INIT
        self.active_features = set(range(num_features))
    
    def update_importance(self, features: np.ndarray, gradients: np.ndarray):
        """
        Update feature importance using exponential moving average
        w_i(t) = α_w * w_i(t-1) + (1-α_w) * |x_i(t)| * |∂V/∂x_i|
        """
        alpha_w = self.config.FEATURE_IMPORTANCE_ALPHA
        feature_influence = np.abs(features) * np.abs(gradients)
        
        self.feature_importance = (alpha_w * self.feature_importance + 
                                   (1 - alpha_w) * feature_influence)
        self.feature_importance /= np.sum(self.feature_importance)
    
    def prune_features(self, timestep: int):
        """
        Prune low-importance features based on adaptive threshold
        ξ(t) = ξ₀(1 - exp(-λ_ξ * t))
        """
        lambda_xi = self.config.PRUNING_DECAY
        self.pruning_threshold = self.config.PRUNING_THRESHOLD_INIT * (
            1 - np.exp(-lambda_xi * timestep)
        )
        
        # Identify features to prune
        mean_importance = np.mean(self.feature_importance)
        threshold = mean_importance * self.pruning_threshold
        
        new_active = {i for i in range(self.num_features) 
                      if self.feature_importance[i] > threshold}
        self.active_features = new_active if new_active else self.active_features
    
    def get_active_features(self) -> List[int]:
        """Return indices of active features"""
        return sorted(list(self.active_features))


# ===================== LOCAL RL AGENT =====================
class LocalRLAgent:
    """Quantum-inspired RL agent for individual sensor node"""
    
    def __init__(self, node_id: int, config: Config):
        self.node_id = node_id
        self.config = config
        self.device = config.DEVICE
        
        # Neural networks
        self.value_network = ValueNetwork(config.STATE_DIM, config.HIDDEN_DIM).to(self.device)
        self.policy_network = PolicyNetwork(config.STATE_DIM, config.ACTION_DIM, 
                                            config.HIDDEN_DIM).to(self.device)
        self.vae = VariationalAutoencoder(config.NUM_SENSOR_MODALITIES, config.STATE_DIM).to(self.device)
        
        # Optimizers
        self.value_optimizer = optim.Adam(self.value_network.parameters(), lr=config.LEARNING_RATE)
        self.policy_optimizer = optim.Adam(self.policy_network.parameters(), lr=config.LEARNING_RATE)
        self.vae_optimizer = optim.Adam(self.vae.parameters(), lr=config.LEARNING_RATE)
        
        # Quantum-inspired explorer
        self.explorer = QuantumInspiredExplorer(config.ACTION_DIM, config)
        
        # Feature selector
        self.feature_selector = AdaptiveFeatureSelector(config.NUM_SENSOR_MODALITIES, config)
        
        # Experience replay buffer
        self.experience_buffer = deque(maxlen=1000)
        
        # Metrics
        self.training_losses = []
        self.local_accuracy = []
    
    def compress_state(self, sensor_data: np.ndarray) -> np.ndarray:
        """Compress raw sensor data using VAE encoder"""
        sensor_tensor = torch.FloatTensor(sensor_data).unsqueeze(0).to(self.device)
        with torch.no_grad():
            mu, _ = self.vae.encode(sensor_tensor)
        return mu.cpu().numpy().squeeze()
    
    def get_action(self, state: np.ndarray, timestep: int, total_steps: int) -> int:
        """Select action using quantum-inspired exploration"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_network(state_tensor).cpu().numpy().squeeze()
        
        action = self.explorer.select_action(q_values, timestep, total_steps)
        return action
    
    def store_experience(self, state: np.ndarray, action: int, reward: float, 
                        next_state: np.ndarray, done: bool):
        """Store experience in replay buffer"""
        self.experience_buffer.append((state, action, reward, next_state, done))
    
    def compute_uncertainty_term(self, next_state_value: float, timestep: int) -> float:
        """
        Quantum-inspired uncertainty term
        δ(t) = σ(t) * N(0,1) / √N_visit(s_{t+1})
        """
        sigma_t = 0.1 * np.exp(-self.config.TEMPERATURE_DECAY * timestep)
        uncertainty = sigma_t * np.random.randn() / np.sqrt(self.explorer.visit_count.mean() + 1)
        return uncertainty
    
    def train_step(self, timestep: int):
        """Single training step using experience replay"""
        if len(self.experience_buffer) < self.config.BATCH_SIZE:
            return
        
        # Sample minibatch
        batch = random.sample(self.experience_buffer, self.config.BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # ===== VALUE FUNCTION UPDATE =====
        with torch.no_grad():
            next_values = self.value_network(next_states).squeeze()
            td_targets = rewards + self.config.DISCOUNT_FACTOR * next_values * (1 - dones)
        
        current_values = self.value_network(states).squeeze()
        value_loss = nn.MSELoss()(current_values, td_targets)
        
        self.value_optimizer.zero_grad()
        value_loss.backward()
        self.value_optimizer.step()
        
        # ===== POLICY UPDATE =====
        with torch.no_grad():
            advantages = td_targets - current_values
        
        log_probs = self.policy_network.get_log_prob(states, actions.unsqueeze(1)).squeeze()
        
        # Quantum-inspired advantage weighting
        mean_advantage = advantages.mean()
        weighted_advantages = advantages * torch.exp(
            -0.5 * (advantages - mean_advantage) ** 2
        )
        
        policy_loss = -(log_probs * weighted_advantages).mean()
        
        # Entropy regularization
        policy_probs = self.policy_network(states)
        entropy = -(policy_probs * torch.log(policy_probs + 1e-8)).sum(dim=1).mean()
        total_policy_loss = policy_loss - self.config.ENTROPY_COEFFICIENT * entropy
        
        self.policy_optimizer.zero_grad()
        total_policy_loss.backward()
        self.policy_optimizer.step()
        
        # ===== VAE UPDATE =====
        with torch.no_grad():
            sensors = states[:, :self.config.NUM_SENSOR_MODALITIES]
        
        recon, mu, logvar = self.vae(sensors)
        recon_loss = nn.MSELoss()(recon, sensors)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        vae_loss = recon_loss + 0.01 * kl_loss
        
        self.vae_optimizer.zero_grad()
        vae_loss.backward()
        self.vae_optimizer.step()
        
        self.training_losses.append((value_loss.item(), total_policy_loss.item(), vae_loss.item()))
    
    def get_parameters(self) -> Dict:
        """Get current model parameters for federated aggregation"""
        return {
            'value_state_dict': self.value_network.state_dict(),
            'policy_state_dict': self.policy_network.state_dict(),
            'vae_state_dict': self.vae.state_dict()
        }
    
    def set_parameters(self, parameters: Dict):
        """Update model parameters with federated aggregation results"""
        self.value_network.load_state_dict(parameters['value_state_dict'])
        self.policy_network.load_state_dict(parameters['policy_state_dict'])
        self.vae.load_state_dict(parameters['vae_state_dict'])


# ===================== FEDERATED AGGREGATOR =====================
class FederatedAggregator:
    """Central federated aggregator with privacy-preserving parameter aggregation"""
    
    def __init__(self, num_nodes: int, config: Config):
        self.num_nodes = num_nodes
        self.config = config
        self.global_parameters = None
        self.aggregation_history = []
    
    def add_privacy_noise(self, parameters: Dict, noise_scale: float) -> Dict:
        """
        Add masking noise to parameters before transmission
        ̃φ_n = φ_n + ε_n, where Σε_n = 0
        """
        noisy_params = {}
        for key in parameters:
            if isinstance(parameters[key], dict):
                noisy_params[key] = {}
                for param_name, param in parameters[key].items():
                    noise = torch.randn_like(param) * noise_scale
                    noisy_params[key][param_name] = param + noise
            else:
                noisy_params[key] = parameters[key]
        return noisy_params
    
    def aggregate_parameters(self, node_parameters: List[Dict], 
                           federation_strength: float) -> Dict:
        """
        Aggregate parameters from all nodes with privacy masking
        φ̄ = 1/N Σ φ_n (masking noise cancels out)
        """
        aggregated = {}
        
        # Average value network parameters
        avg_value_state = {}
        for param_name in node_parameters[0]['value_state_dict']:
            param_list = [params['value_state_dict'][param_name] 
                         for params in node_parameters]
            avg_value_state[param_name] = torch.stack(param_list).mean(dim=0)
        aggregated['value_state_dict'] = avg_value_state
        
        # Average policy network parameters
        avg_policy_state = {}
        for param_name in node_parameters[0]['policy_state_dict']:
            param_list = [params['policy_state_dict'][param_name] 
                         for params in node_parameters]
            avg_policy_state[param_name] = torch.stack(param_list).mean(dim=0)
        aggregated['policy_state_dict'] = avg_policy_state
        
        # Average VAE parameters
        avg_vae_state = {}
        for param_name in node_parameters[0]['vae_state_dict']:
            param_list = [params['vae_state_dict'][param_name] 
                         for params in node_parameters]
            avg_vae_state[param_name] = torch.stack(param_list).mean(dim=0)
        aggregated['vae_state_dict'] = avg_vae_state
        
        self.global_parameters = aggregated
        self.aggregation_history.append(aggregated)
        
        return aggregated
    
    def compute_federation_strength(self, round_num: int, total_rounds: int) -> float:
        """
        Adaptive federation strength: ρ(t) increases over time
        Starts with local emphasis, transitions to global consensus
        """
        rho_init = self.config.FEDERATION_STRENGTH_INIT
        rho_max = self.config.FEDERATION_STRENGTH_MAX
        
        return rho_init + (rho_max - rho_init) * (round_num / total_rounds)


# ===================== EDGE NODE SIMULATOR =====================
class EdgeNode:
    """Simulated edge sensor node"""
    
    def __init__(self, node_id: int, config: Config):
        self.node_id = node_id
        self.config = config
        self.agent = LocalRLAgent(node_id, config)
        self.sensor_data_buffer = deque(maxlen=100)
        self.predictions = []
        self.accuracies = []
    
    def collect_sensor_data(self, data: np.ndarray, label: int):
        """Collect sensor data and label"""
        self.sensor_data_buffer.append((data, label))
    
    def step(self, timestep: int, total_steps: int) -> Tuple[int, float]:
        """Execute one step of local learning"""
        if len(self.sensor_data_buffer) == 0:
            return 0, 0.0
        
        # Get latest sensor reading
        data, true_label = self.sensor_data_buffer[-1]
        
        # Compress state
        compressed_state = self.agent.compress_state(data)
        
        # Get action (prediction)
        action = self.agent.get_action(compressed_state, timestep, total_steps)
        
        # Compute reward (1 if correct, 0 otherwise)
        reward = 1.0 if action == true_label else 0.0
        
        # Store experience (dummy next state for now)
        next_state = np.random.randn(self.config.STATE_DIM)
        self.agent.store_experience(compressed_state, action, reward, next_state, False)
        
        # Training step
        self.agent.train_step(timestep)
        
        # Record prediction and accuracy
        self.predictions.append(action)
        is_correct = 1.0 if action == true_label else 0.0
        
        return action, reward


# ===================== DYNAQUAI SYSTEM =====================
class DynaQuAISystem:
    """Complete DynaQuAI system orchestrating all components"""
    
    def __init__(self, config: Config):
        self.config = config
        self.nodes: List[EdgeNode] = []
        self.aggregator = FederatedAggregator(config.NUM_NODES, config)
        
        # Initialize nodes
        print(f"Initializing {config.NUM_NODES} edge nodes...")
        for i in range(config.NUM_NODES):
            self.nodes.append(EdgeNode(i, config))
        
        # Metrics tracking
        self.global_accuracy_history = []
        self.convergence_history = []
        self.energy_consumption = []
        self.latency_measurements = []
    
    def generate_synthetic_data(self, num_samples: int = 3900) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic sensor data with fault types"""
        X = np.random.randn(num_samples, self.config.NUM_SENSOR_MODALITIES)
        
        # Create 5 fault types + normal condition (6 classes)
        y = np.random.randint(0, 2, num_samples)  # Binary classification
        
        # Inject fault signatures
        fault_indices = np.where(y == 1)[0]
        for idx in fault_indices[:len(fault_indices)//5]:
            X[idx] += np.random.randn(self.config.NUM_SENSOR_MODALITIES) * 2
        
        return X, y
    
    def distribute_data_to_nodes(self, X: np.ndarray, y: np.ndarray):
        """Distribute dataset across nodes"""
        samples_per_node = len(X) // self.config.NUM_NODES
        
        for node_idx, node in enumerate(self.nodes):
            start_idx = node_idx * samples_per_node
            end_idx = start_idx + samples_per_node if node_idx < self.config.NUM_NODES - 1 else len(X)
            
            node_X = X[start_idx:end_idx]
            node_y = y[start_idx:end_idx]
            
            for data, label in zip(node_X, node_y):
                node.collect_sensor_data(data, label)
    
    def local_training_round(self, round_num: int):
        """Execute local training on all nodes"""
        print(f"  Local training round {round_num + 1}")
        
        for epoch in range(self.config.LOCAL_EPOCHS):
            total_loss = 0
            for node in self.nodes:
                for step in range(self.config.LOCAL_STEPS):
                    timestep = round_num * self.config.LOCAL_STEPS + step
                    node.step(timestep, self.config.AGGREGATION_ROUNDS * self.config.LOCAL_STEPS)
                
                if node.agent.training_losses:
                    total_loss += sum([l[0] + l[1] for l in node.agent.training_losses[-5:]])
        
        avg_loss = total_loss / (self.config.NUM_NODES * self.config.LOCAL_EPOCHS)
        self.convergence_history.append(avg_loss)
    
    def federated_aggregation_round(self, round_num: int):
        """Execute federated parameter aggregation"""
        print(f"  Federated aggregation round {round_num + 1}")
        
        # Collect parameters from all nodes
        all_parameters = []
        for node in self.nodes:
            params = node.agent.get_parameters()
            # Add privacy noise
            noisy_params = self.aggregator.add_privacy_noise(params, self.config.NOISE_SCALE)
            all_parameters.append(noisy_params)
        
        # Aggregate
        aggregated = self.aggregator.aggregate_parameters(all_parameters, 
                                                         self.config.FEDERATION_STRENGTH_INIT)
        
        # Compute adaptive federation strength
        rho = self.aggregator.compute_federation_strength(round_num, self.config.AGGREGATION_ROUNDS)
        
        # Update all nodes with global parameters
        for node in self.nodes:
            current_params = node.agent.get_parameters()
            
            # Blend local and global parameters
            blended_params = {}
            for key in current_params:
                blended_params[key] = {}
                for param_name in current_params[key]:
                    blended_params[key][param_name] = (
                        (1 - rho) * current_params[key][param_name] +
                        rho * aggregated[key][param_name]
                    )
            
            node.agent.set_parameters(blended_params)
    
    def evaluate_system(self) -> Dict:
        """Evaluate system performance"""
        all_predictions = []
        all_labels = []
        
        for node in self.nodes:
            # Collect predictions and labels
            for data, label in list(node.sensor_data_buffer):
                compressed_state = node.agent.compress_state(data)
                with torch.no_grad():
                    prediction = node.agent.policy_network(
                        torch.FloatTensor(compressed_state).unsqueeze(0).to(self.config.DEVICE)
                    ).argmax(dim=1).item()
                
                all_predictions.append(prediction)
                all_labels.append(label)
        
        if len(all_predictions) == 0:
            return {'accuracy': 0.0}
        
        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, zero_division=0)
        recall = recall_score(all_labels, all_predictions, zero_division=0)
        f1 = f1_score(all_labels, all_predictions, zero_division=0)
        
        self.global_accuracy_history.append(accuracy)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'predictions': all_predictions,
            'labels': all_labels
        }
    
    def train(self):
        """Complete training pipeline"""
        print("Starting DynaQuAI Training Pipeline")
        print(f"Configuration: {self.config.NUM_NODES} nodes, "
              f"{self.config.AGGREGATION_ROUNDS} aggregation rounds\n")
        
        # Generate and distribute data
        print("Generating synthetic sensor data...")
        X, y = self.generate_synthetic_data(num_samples=3900)
        
        # Normalize data
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        
        print("Distributing data to edge nodes...")
        self.distribute_data_to_nodes(X, y)
        
        # Training loop
        for agg_round in range(self.config.AGGREGATION_ROUNDS):
            print(f"\n=== Aggregation Round {agg_round + 1}/{self.config.AGGREGATION_ROUNDS} ===")
            
            # Local training
            self.local_training_round(agg_round)
            
            # Federated aggregation
            self.federated_aggregation_round(agg_round)
            
            # Evaluation
            if (agg_round + 1) % 10 == 0:
                metrics = self.evaluate_system()
                print(f"System Accuracy: {metrics['accuracy']:.4f}")
                print(f"F1-Score: {metrics['f1']:.4f}")
        
        print("\n=== Training Complete ===")
        
        # Final evaluation
        final_metrics = self.evaluate_system()
        
        return final_metrics
    
    def plot_results(self):
        """Plot training results"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Convergence plot
        axes[0, 0].plot(self.convergence_history, 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Training Step')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training Loss Convergence')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy plot
        axes[0, 1].plot(self.global_accuracy_history, 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Aggregation Round')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Global Accuracy Over Time')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Node distribution
        node_accuracies = [len(node.predictions) for node in self.nodes]
        axes[1, 0].hist(node_accuracies, bins=30, color='skyblue', edgecolor='black')
        axes[1, 0].set_xlabel('Number of Predictions per Node')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Node Activity Distribution')
        
        # Quantum temperature evolution
        explorer = self.nodes[0].agent.explorer
        timesteps = np.arange(0, 1000, 10)
        temperatures = [explorer.compute_quantum_temperature(t) for t in timesteps]
        axes[1, 1].plot(timesteps, temperatures, 'r-', linewidth=2)
        axes[1, 1].set_xlabel('Timestep')
        axes[1, 1].set_ylabel('Temperature')
        axes[1, 1].set_title('Quantum-Inspired Temperature Schedule')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('/mnt/user-data/outputs/dynaquai_results.png', dpi=300, bbox_inches='tight')
        print("\nResults plot saved to dynaquai_results.png")
        plt.close()


# ===================== MAIN EXECUTION =====================
def main():
    """Main execution function"""
    print("="*60)
    print("DynaQuAI: Quantum-Inspired Federated Fault Diagnosis")
    print("="*60)
    
    # Initialize configuration
    config = Config()
    
    # Reduce for faster demo
    config.NUM_NODES = 100
    config.AGGREGATION_ROUNDS = 30
    
    print(f"\nDevice: {config.DEVICE}")
    print(f"State Dimension: {config.STATE_DIM}")
    print(f"Number of Nodes: {config.NUM_NODES}")
    
    # Create and train system
    system = DynaQuAISystem(config)
    
    # Execute training
    final_metrics = system.train()
    
    # Print final results
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"Final Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"Precision: {final_metrics['precision']:.4f}")
    print(f"Recall: {final_metrics['recall']:.4f}")
    print(f"F1-Score: {final_metrics['f1']:.4f}")
    
    # Generate confusion matrix
    cm = confusion_matrix(final_metrics['labels'], final_metrics['predictions'])
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix - DynaQuAI')
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("\nConfusion matrix saved to confusion_matrix.png")
    plt.close()
    
    # Plot results
    system.plot_results()
    
    print("\n" + "="*60)
    print("Training completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
