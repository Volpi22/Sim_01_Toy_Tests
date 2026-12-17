"""
=============================================================================
DRQN Training & Optimization Pipeline for Predictive Chemotherapy
=============================================================================
Usage Examples:
--------------
1. Standard Training (Uses default or previously optimized config):
    python train.py --cancer Glioblastoma --episodes 1000

2. Hyperparameter Optimization (Runs 20 Optuna trials & saves best config):
    python train.py --cancer Glioblastoma --optimize

3. Multi-Seed Stability Check (Runs 5 independent full training loops):
    python train.py --cancer Glioblastoma --stability_check
    
CLI Arguments:
--------------
  --cancer          [Required] Target clinical profile (e.g., Glioblastoma, Lung_Cancer)
  --episodes        [Optional] Number of episodes per training run (Default: 1000)
  --optimize        [Flag]     Triggers Optuna hyperparameter search
  --stability_check [Flag]     Runs 5 independent training loops to verify robustness
=============================================================================
"""

import os
import json
import shutil
import argparse
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import optuna
import matplotlib.pyplot as plt
from collections import deque
from environment import PredictiveChemoEnv, preserve_global_rng
from logger import EpisodeLogger

torch.backends.mkldnn.enabled = False            

CANCER_PROFILES = {
    "Hepatocellular_Carcinoma": {"zone": 14, "drug": "Doxorubicin"},
    "Colorectal_Cancer": {"zone": 12, "drug": "5-Fluorouracil"},
    "Lung_Cancer": {"zone": 2, "drug": "Paclitaxel"},
    "Renal_Cell_Carcinoma": {"zone": 16, "drug": "Cisplatin"},
    "Glioblastoma": {"zone": 7, "drug": "Carmustine"}
}

# Patients used to select checkpoints during training; disjoint from the
# evaluation patients (seeds 42-141).
SELECTION_SEEDS_START = 1000

# Base seed of the training runs and the hyperparameter search (--seed).
DEFAULT_SEED = 0


def seed_everything(seed):
    """Seeds every RNG a training run uses: Python and NumPy (patients, exploration,
    replay sampling, telemetry errors) and PyTorch (network initialization).
    Bit-identical repeats also need the same thread count (run_container.sh: 1)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

class DRQN(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=128, num_actions=10):
        super(DRQN, self).__init__()
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, num_actions)

    def forward(self, x, hidden_state=None):
        x = torch.relu(self.fc1(x))
        lstm_out, hidden_state = self.lstm(x, hidden_state)
        x = torch.relu(self.fc2(lstm_out))
        return self.fc_out(x), hidden_state

class EpisodeReplayBuffer:
    def __init__(self, capacity=500):
        self.buffer = deque(maxlen=capacity)
    def push(self, episode):
        self.buffer.append(episode)
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
    def __len__(self):
        return len(self.buffer)

@preserve_global_rng()
def evaluate_deterministic_policy(env, policy_net, device, num_seeds=15):
    returns = []
    for seed in range(SELECTION_SEEDS_START, SELECTION_SEEDS_START + num_seeds):
        obs, _ = env.reset(seed=seed)
        hidden = None
        ep_return = 0.0
        for _ in range(240):
            obs_tensor = torch.FloatTensor(obs).view(1, 1, -1).to(device)
            with torch.no_grad():
                q_vals, hidden = policy_net(obs_tensor, hidden)
                action = q_vals[0, 0, :].argmax().item()
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_return += reward  
            if terminated or truncated:
                break
        returns.append(ep_return)
    return np.mean(returns), np.std(returns)

@preserve_global_rng()
def run_telemetry_eval(env, policy_net, device, episode_idx, cancer_name, run_suffix=""):
    """Runs a single detailed evaluation and saves the telemetry dashboards."""
    logger = EpisodeLogger()
    obs, _ = env.reset(seed=SELECTION_SEEDS_START)
    hidden = None
    terminated, truncated = False, False
    prev_action = 0
    
    while not (terminated or truncated):
        obs_tensor = torch.FloatTensor(obs).view(1, 1, -1).to(device)
        with torch.no_grad():
            q_vals, hidden = policy_net(obs_tensor, hidden)
            action = q_vals[0, 0, :].argmax().item()
            
        next_obs, reward, terminated, truncated, info = env.step(action)
        info['current_dose'] = env.action_mapping[action]
        
        logger.record(
            step=env.current_step, 
            action=action, 
            prev_action=prev_action, 
            reward_scaled=reward, 
            info=info, 
            terminated=terminated, 
            truncated=truncated
        )
        
        obs = next_obs
        prev_action = action
        
    df = logger.to_dataframe()
    save_prefix = f"{cancer_name}{run_suffix}_ep{episode_idx}"
    
    logger.print_correlations(df)
    os.makedirs("results/telemetry", exist_ok=True)
    logger.save_csv(df, f"results/telemetry/{save_prefix}_log.csv")
    logger.plot_summary(df, f"results/telemetry/{save_prefix}_summary.png")

def train_drqn_specialist(cancer_name, data_path, total_episodes=1000, trial=None, run_suffix="", seed=None, **kwargs):
    if seed is not None:
        seed_everything(seed)
        print(f"[INFO] Training seed: {seed}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = PredictiveChemoEnv(schedule_parquet_path=data_path, drug_name=CANCER_PROFILES[cancer_name]['drug'], tumor_zone=CANCER_PROFILES[cancer_name]['zone'])
    if seed is not None:
        env.action_space.seed(seed)

    policy_net = DRQN(input_dim=64, num_actions=10).to(device)
    target_net = DRQN(input_dim=64, num_actions=10).to(device)
    target_net.load_state_dict(policy_net.state_dict())

    lr = kwargs.get('lr', 1e-4)
    gamma = kwargs.get('gamma', 0.99)
    batch_size = kwargs.get('batch_size', 16)
    epsilon_decay = kwargs.get('epsilon_decay', 0.995)

    optimizer = optim.Adam(policy_net.parameters(), lr=lr) 
    buffer = EpisodeReplayBuffer(capacity=500) 
    epsilon, epsilon_min = 1.0, 0.05
    
    best_eval_return = -float('inf')
    best_eval_std = 0.0  
    training_history = [] 
    os.makedirs("models", exist_ok=True)

    burn_in = 60
    seq_len = 120
    total_sample_len = burn_in + seq_len

    for episode_idx in range(1, total_episodes + 1):
        obs, _ = env.reset()
        hidden = None
        ep_history, ep_actions, episode_reward = [], [], 0.0

        for _ in range(240):
            # [OPTIMIZED] Prevents unnecessary memory copying
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).view(1, 1, -1)
            
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
                with torch.no_grad(): _, hidden = policy_net(obs_tensor, hidden)
            else:
                with torch.no_grad():
                    q_vals, hidden = policy_net(obs_tensor, hidden)
                    action = q_vals[0, 0, :].argmax().item()

            next_obs, reward, terminated, truncated, _ = env.step(action)
            ep_history.append((obs, action, reward, next_obs, float(terminated)))
            ep_actions.append(action)
            episode_reward += reward
            obs = next_obs
            if terminated or truncated: break

        buffer.push(ep_history)
        training_history.append(episode_reward)  
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if len(buffer) > batch_size:
            samples = buffer.sample(batch_size)
            
            # [OPTIMIZED] Faster gradient clearing
            optimizer.zero_grad(set_to_none=True)
            
            state_batch = torch.zeros(batch_size, seq_len + 1, 64, device=device)
            action_batch = torch.zeros(batch_size, seq_len, 1, dtype=torch.long, device=device)
            reward_batch = torch.zeros(batch_size, seq_len, device=device)
            done_batch = torch.zeros(batch_size, seq_len, device=device)
            mask = torch.zeros(batch_size, seq_len, device=device)
            
            h_0 = torch.zeros(1, batch_size, policy_net.hidden_dim, device=device)
            c_0 = torch.zeros(1, batch_size, policy_net.hidden_dim, device=device)

            for b, seq in enumerate(samples):
                actual_len = len(seq)
                max_start = max(0, actual_len - total_sample_len)
                
                rand_val = random.random()
                if rand_val < 0.30:
                    start = random.randint(0, max_start // 3)
                elif rand_val < 0.70:
                    start = random.randint(max_start // 3, 2 * (max_start // 3))
                else:
                    start = random.randint(2 * (max_start // 3), max_start)
                
                # [OPTIMIZED] Pre-extract numpy arrays once per sequence to avoid nested list comprehensions
                seq_obs = np.stack([tr[0] for tr in seq])
                seq_actions = np.array([tr[1] for tr in seq], dtype=np.int64)
                seq_rewards = np.array([tr[2] for tr in seq], dtype=np.float32)
                seq_dones = np.array([tr[4] for tr in seq], dtype=np.float32)
                
                actual_burn_in = min(burn_in, actual_len - start)
                if actual_burn_in > 0:
                    burn_in_states = torch.as_tensor(
                        seq_obs[start:start + actual_burn_in], 
                        dtype=torch.float32, 
                        device=device
                    ).unsqueeze(0)
                        
                    with torch.no_grad():
                        _, (h, c) = policy_net(burn_in_states)
                        h_0[:, b, :] = h[0]
                        c_0[:, b, :] = c[0]
                
                learn_start = start + burn_in
                valid_len = min(seq_len, max(0, actual_len - learn_start))
                
                if valid_len > 0:
                    state_batch[b, :valid_len] = torch.as_tensor(seq_obs[learn_start:learn_start + valid_len], dtype=torch.float32, device=device)
                    action_batch[b, :valid_len, 0] = torch.as_tensor(seq_actions[learn_start:learn_start + valid_len], device=device)
                    reward_batch[b, :valid_len] = torch.as_tensor(seq_rewards[learn_start:learn_start + valid_len], device=device)
                    done_batch[b, :valid_len] = torch.as_tensor(seq_dones[learn_start:learn_start + valid_len], device=device)
                    mask[b, :valid_len] = 1.0  

                if valid_len > 0:
                    last_transition = seq[learn_start + valid_len - 1]
                    state_batch[b, valid_len] = torch.as_tensor(last_transition[3], dtype=torch.float32, device=device)

            hidden_in = (h_0, c_0)
            all_q_values, _ = policy_net(state_batch, hidden_in)
            with torch.no_grad(): 
                all_target_q, _ = target_net(state_batch, hidden_in)

            q_values = all_q_values[:, :-1, :]
            next_actions = all_q_values[:, 1:, :].argmax(dim=2, keepdim=True)
            next_q_values = all_target_q[:, 1:, :].gather(2, next_actions).squeeze(-1)

            state_action_values = q_values.gather(2, action_batch).squeeze(-1)
            expected_state_action_values = reward_batch + (gamma * next_q_values * (1 - done_batch))

            raw_loss = nn.SmoothL1Loss(reduction='none')(state_action_values, expected_state_action_values.detach())
            loss = (raw_loss * mask).sum() / mask.sum().clamp(min=1.0)
            loss.backward()
            
            lstm_grad_norm = sum(p.grad.data.norm(2).item() ** 2 for p in policy_net.lstm.parameters() if p.grad is not None) ** 0.5
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=5.0)
            optimizer.step()
            
            avg_q = (state_action_values * mask).sum().item() / max(mask.sum().item(), 1.0)

        if episode_idx % 10 == 0: target_net.load_state_dict(policy_net.state_dict())

        if trial is None and episode_idx % 10 == 0 and len(buffer) > batch_size:
            uniq_a = len(np.unique(ep_actions))
            log_str = (
                f"Ep {episode_idx:4d} | Rew: {episode_reward:7.1f} | Surv: {'ALIVE' if not terminated else 'DEAD '} | "
                f"Tox: {env.total_toxicity:5.1f} | Mass: {env.engine.tumor_mass:5.4f} | "
                f"UniqA: {uniq_a:2d} | Loss: {loss.item():5.2f} | AvgQ: {avg_q:5.1f} | "
                f"∇LSTM: {lstm_grad_norm:4.2f} | Eps: {epsilon:.2f}"
            )
            print(log_str)
            
        if episode_idx % 50 == 0 and len(buffer) > batch_size:
            eval_mean, eval_std = evaluate_deterministic_policy(env, policy_net, device, num_seeds=15)
            is_best = ""
            if eval_mean > best_eval_return:
                best_eval_return = eval_mean
                best_eval_std = eval_std  
                torch.save(policy_net.state_dict(), f"models/{cancer_name}_drqn_best{run_suffix}.pt")
                is_best = "  <-- NEW BEST MODEL SAVED"
            print(f">>> EVALUATION EP {episode_idx:4d} | Det. Return: {eval_mean:7.2f} ± {eval_std:5.2f}{is_best}")
            
            if trial is None:
                run_telemetry_eval(env, policy_net, device, episode_idx, cancer_name, run_suffix=run_suffix)
            
            if trial is not None:
                trial.report(eval_mean, episode_idx)
                if trial.should_prune():
                    print(f"[OPTUNA] Trial pruned at episode {episode_idx} due to poor performance.")
                    raise optuna.TrialPruned()

    return best_eval_return, best_eval_std, training_history 

def optuna_objective(trial, cancer_name, data_path, seed=None):
    # Every trial trains with the same seed, so trials differ only by their hyperparameters.
    lr = trial.suggest_float('lr', 1e-5, 1e-3, log=True)
    gamma = trial.suggest_float('gamma', 0.98, 0.999)
    # Batch size 8 is removed for stability. Enforcing larger batch updates.
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64]) 
    # Slower decay floor prevents premature exploration end.
    epsilon_decay = trial.suggest_float('epsilon_decay', 0.985, 0.996)  
    
    score, std, _ = train_drqn_specialist(
        cancer_name, 
        data_path, 
        total_episodes=1000, 
        trial=trial,
        run_suffix="",  
        seed=seed,
        lr=lr, 
        gamma=gamma, 
        batch_size=batch_size, 
        epsilon_decay=epsilon_decay
    )
    
    # The Variance Penalty: Maximize the mean, but heavily punish the variance!
    return score - std

def run_standard_training(cancer_name, data_path, total_episodes, run_suffix="", **kwargs):
    print(f"Starting Standard Training for {cancer_name}...")
    if kwargs:
        print(f"Using Parameters: {kwargs}")
    else:
        print("Using Default Parameters.")
        
    best_score, best_std, history = train_drqn_specialist(
        cancer_name, 
        data_path, 
        total_episodes=total_episodes, 
        run_suffix=run_suffix,
        **kwargs
    )
    
    plt.style.use('dark_background')
    plt.figure(figsize=(10, 5))
    plt.plot(history, color='cyan', alpha=0.3, label='Episode Reward')
    
    if len(history) >= 50:
        moving_avg = np.convolve(history, np.ones(50)/50, mode='valid')
        plt.plot(range(49, len(history)), moving_avg, color='lime', linewidth=2, label='50-Ep Moving Avg')
        
    plt.title(f"DRQN Training Curve: {cancer_name}{run_suffix}")
    plt.xlabel("Episode")
    plt.ylabel("Total Scaled Reward")
    plt.legend()
    plt.grid(True, alpha=0.2)
    
    os.makedirs("results", exist_ok=True)
    plot_path = f"results/{cancer_name}_training_curve{run_suffix}.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    
    print(f"[INFO] Training plot saved to {plot_path}")
    print(f"Training Complete. Best Deterministic Return: {best_score} ± {best_std}")
    return best_score, best_std

def run_stability_check(cancer_name, data_path, total_episodes, num_runs=5, seed=None, **kwargs):
    print(f"\n{'='*80}")
    print(f" STARTING STABILITY CHECK: {num_runs} INDEPENDENT RUNS FOR {cancer_name}")
    print(f"{'='*80}\n")
    
    scores, stds = [], []
    for i in range(1, num_runs + 1):
        print(f"\n{'-'*40}")
        print(f" STABILITY RUN {i} / {num_runs}")
        print(f"{'-'*40}")
        
        run_suffix = f"_run{i}"
        
        score, std = run_standard_training(
            cancer_name, 
            data_path, 
            total_episodes=total_episodes, 
            run_suffix=run_suffix, 
            seed=None if seed is None else seed + i,
            **kwargs
        )
        scores.append(score)
        stds.append(std)
        
    print(f"\n{'='*80}")
    print(f" STABILITY CHECK COMPLETE FOR {cancer_name}")
    print(f"{'='*80}")
    for i, score in enumerate(scores, 1):
        print(f" Run {i}: {score:.2f}")
    print(f"----------------------------------------")
    print(f" Mean Return: {np.mean(scores):.2f} ± {np.std(scores):.2f}")

    # Select the run with the highest best deterministic return (on the selection
    # seeds) and make it the model that evaluate.py and model_study.py load.
    selected = int(np.argmax(scores)) + 1
    src = f"models/{cancer_name}_drqn_best_run{selected}.pt"
    dst = f"models/{cancer_name}_drqn_best.pt"
    shutil.copyfile(src, dst)
    print(f" Selected run {selected}: copied {src} -> {dst}")

    os.makedirs("results", exist_ok=True)
    runs_csv = f"results/{cancer_name}_stability_runs.csv"
    pd.DataFrame({
        "Run": range(1, num_runs + 1),
        "Best Deterministic Return": scores,
        "Best Return Std": stds,
        "Checkpoint": [f"models/{cancer_name}_drqn_best_run{i}.pt" for i in range(1, num_runs + 1)],
        "Selected": [i == selected for i in range(1, num_runs + 1)],
        "Seed": [None if seed is None else seed + i for i in range(1, num_runs + 1)],
    }).to_csv(runs_csv, index=False)
    print(f" Saved per-run best returns to {runs_csv}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cancer", type=str, choices=list(CANCER_PROFILES.keys()), required=True)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--optimize", action="store_true")
    parser.add_argument("--stability_check", action="store_true", help="Run multiple independent training runs to verify stability.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Base seed: optimization trials use it, stability run i uses seed+i.")
    args = parser.parse_args()

    dataset_path = "datasets/1_week_sampling_schedule.parquet"
    os.makedirs("config", exist_ok=True)
    param_file = f"config/{args.cancer}_best_params.json"
    
    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset not found at {dataset_path}. Please generate it first.")
        exit(1)

    print("Running on GPU" if torch.cuda.is_available() else "Running on CPU")
    if args.stability_check:
        if os.path.exists(param_file):
            print(f"[INFO] Loading optimized parameters from {param_file}...")
            with open(param_file, 'r') as f:
                loaded_params = json.load(f)
            run_stability_check(args.cancer, dataset_path, args.episodes, num_runs=5, seed=args.seed, **loaded_params)
        else:
            print(f"[WARNING] Parameter file {param_file} not found. Running with hardcoded defaults.")
            run_stability_check(args.cancer, dataset_path, args.episodes, num_runs=5, seed=args.seed)

    elif args.optimize:
        print(f"Running Optuna Hyperparameter Optimization for {args.cancer}...")
        
        # Wait 5 trials to get a baseline. Do not prune anyone before episode 100. Check every 50.
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=100, interval_steps=50)
        sampler = optuna.samplers.TPESampler(seed=args.seed)
        study = optuna.create_study(direction='maximize', pruner=pruner, sampler=sampler)
        
        study.optimize(lambda trial: optuna_objective(trial, args.cancer, dataset_path, seed=args.seed), n_trials=20)
        
        best_params = study.best_trial.params
        print(f"\nOptimization Complete! Best Parameters: {best_params}")
        
        with open(param_file, 'w') as f:
            json.dump(best_params, f)
            
        print(f"Saved optimal parameters to {param_file}")
        # print(f"Saved optimal parameters to {param_file}. Launching full training...")
        # run_standard_training(args.cancer, dataset_path, args.episodes, **best_params)

    else:
        if os.path.exists(param_file):
            print(f"[INFO] Loading optimized parameters from {param_file}...")
            with open(param_file, 'r') as f:
                loaded_params = json.load(f)
            run_standard_training(args.cancer, dataset_path, args.episodes, seed=args.seed, **loaded_params)
        else:
            print(f"[WARNING] Parameter file {param_file} not found. Running with hardcoded defaults.")
            run_standard_training(args.cancer, dataset_path, args.episodes, seed=args.seed)