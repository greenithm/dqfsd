"""
Deep Q-Learning from Statistical Demonstrations (DQfSD) for Battery Energy Arbitrage

This implementation follows the paper: 
"Deep Q-Learning from Statistical Demonstrations for Efficient Battery Storage Energy Arbitrage"

Key features:
- Statistical demonstration generation from 202401 data
- DQfSD training pipeline with pre-training and mixed batch training  
- Prioritized replay buffer with demonstration protection
- Multi-component loss function (1-step TD, n-step TD, supervised margin loss, L2 regularization)
"""

import datetime
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import random
import matplotlib.pyplot as plt
from collections import deque
import os
import time
import argparse
import math
from pathlib import Path

def set_seeds(seed=42):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    print(f"Random seeds set to: {seed}")

# Set default random seed for reproducibility
set_seeds(42)

# Constants based on paper methodology
DEMO_DATA_PATH = "aemo/qld/PRICE_AND_DEMAND_202401_QLD1.csv"
TRAINING_DATA_PATHS = [
    "aemo/qld/PRICE_AND_DEMAND_202402_QLD1.csv",
    "aemo/qld/PRICE_AND_DEMAND_202403_QLD1.csv",
    "aemo/qld/PRICE_AND_DEMAND_202404_QLD1.csv"
]
MODEL_PATH = "Models/dqfsd/dqfsd_battery_model.pth"

# Default battery system constants
DEFAULT_BATTERY_CAPACITY = 15  # kWh (Tesla Powerwall 2)
DEFAULT_INVERTER_POWER = 5.0     # kW maximum charge/discharge rate
SOC_MIN = 0.1            # 10% minimum state of charge
SOC_MAX = 1            # 90% maximum state of charge for battery health
STARTING_SOC = 0.5      # Starting at 50% SOC
EFFICIENCY = 0.85        # Round-trip efficiency

# Time and pricing constants
TIME_INTERVAL = 5        # 5-minute intervals
INTERVALS_PER_DAY = 288  # 24 * 60 / 5

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class DQNetwork(nn.Module):
    """Deep Q-Network architecture for DQfSD"""
    
    def __init__(self, state_size, action_size, hidden_size=128):
        super(DQNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, action_size)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        return self.fc4(x)

class PrioritizedReplayBuffer:
    """Prioritized Experience Replay Buffer with demonstration protection and n-step support"""
    
    def __init__(self, capacity=100000, alpha=0.6, beta=0.4, beta_increment=0.001, n_step=1, gamma=0.99):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.n_step = n_step
        self.gamma = gamma
        self.memory = []
        self.priorities = []
        self.position = 0
        self.max_priority = 1.0
        self.demo_count = 0
        self.demo_locked = False
        
        # N-step trajectory storage
        self.n_step_buffer = deque(maxlen=self.n_step)
    
    def add(self, state, action, reward, next_state, done, is_demo=False):
        """Add experience with priority, supporting n-step returns using forward view"""
        
        # Add to n-step buffer
        self.n_step_buffer.append((state, action, reward, next_state, done, is_demo))
        
        # For demonstration data, add immediately to preserve sequential structure
        if is_demo:
            self._add_transition(state, action, reward, next_state, done, is_demo)
            if done:
                self.n_step_buffer.clear()
            return
        
        # For regular training data, only add when we have enough for n-step or episode ends
        if len(self.n_step_buffer) < self.n_step and not done:
            return
            
        # Add the first transition in buffer with n-step return
        if len(self.n_step_buffer) >= 1:
            start_state, start_action, _, _, _, start_is_demo = self.n_step_buffer[0]
            
            # Calculate forward n-step return: rt + γrt+1 + ... + γ^(n-1)rt+n-1 + max_a γ^n Q(st+n, a)
            n_step_reward = 0
            n_step_next_state = None
            n_step_done = False
            
            # Sum rewards forward from start position
            for i in range(min(self.n_step, len(self.n_step_buffer))):
                _, _, r, ns, d, _ = self.n_step_buffer[i]
                n_step_reward += (self.gamma ** i) * r
                n_step_next_state = ns
                n_step_done = d
                
                if d:  # Episode ended, stop accumulating
                    break
            
            self._add_transition(start_state, start_action, n_step_reward, n_step_next_state, n_step_done, start_is_demo)
        
        # Clear the buffer if episode ended
        if done:
            self.n_step_buffer.clear()
    
    def _add_transition(self, state, action, reward, next_state, done, is_demo):
        """Internal method to add a single transition to memory"""
        transition = (state, action, reward, next_state, done, is_demo)
        priority = self.max_priority
        
        if len(self.memory) < self.capacity:
            self.memory.append(transition)
            self.priorities.append(priority)
            if is_demo:
                self.demo_count += 1
        else:
            # If buffer is full and adding demo, protect existing demos
            if is_demo and self.demo_locked:
                return  # Silently ignore additional demos
            
            # Find next non-demo position if demos are locked
            if self.demo_locked and not is_demo:
                original_pos = self.position
                attempts = 0
                while attempts < self.capacity:
                    if not self.memory[self.position][5]:  # Not a demo
                        break
                    self.position = (self.position + 1) % self.capacity
                    attempts += 1
                    if self.position == original_pos and attempts > 1:
                        # Create space by unlocking demos temporarily for this batch
                        self.demo_locked = False
                        break
            
            self.memory[self.position] = transition
            self.priorities[self.position] = priority
            self.position = (self.position + 1) % self.capacity
    
    def lock_demonstrations(self):
        """Lock demonstrations to prevent overwriting"""
        self.demo_locked = True
        print(f"Locked {self.demo_count} demonstrations in replay buffer")
    
    def sample(self, batch_size):
        """Sample batch with prioritized sampling"""
        # Return empty batch if memory is empty
        if len(self.memory) == 0:
            return [], [], [], [], [], [], [], []
        
        # Get priorities for all stored experiences
        priorities = np.array(self.priorities[:len(self.memory)])
        # Convert priorities to sampling probabilities using α exponent
        probs = priorities ** self.alpha
        # Normalize to ensure probabilities sum to 1
        probs /= probs.sum()
        
        # Sample indices based on priority probabilities
        indices = np.random.choice(len(self.memory), batch_size, p=probs)
        # Calculate importance sampling weights: (N * P(i))^(-β)
        weights = (len(self.memory) * probs[indices]) ** (-self.beta)
        # Normalize weights by maximum weight for stability
        weights /= weights.max()
        
        # Extract experiences at sampled indices
        batch = [self.memory[idx] for idx in indices]
        states, actions, rewards, next_states, dones, is_demos = zip(*batch)
        
        # Anneal β towards 1.0 to gradually increase importance sampling correction
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return states, actions, rewards, next_states, dones, is_demos, weights, indices
    
    def update_priorities(self, indices, priorities):
        """Update priorities for sampled experiences"""
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority + 1e-6
            self.max_priority = max(self.max_priority, priority)
    
    def get_demo_ratio(self):
        """Get ratio of demonstrations in buffer"""
        if len(self.memory) == 0:
            return 0.0
        return sum(1 for exp in self.memory if exp[5]) / len(self.memory)
    
    def __len__(self):
        return len(self.memory)

class BatteryEnvironment:
    """Battery environment for energy arbitrage"""
    
    def __init__(self, data_paths, is_training=True, battery_capacity=None, inverter_power=None):
        self.data_paths = data_paths if isinstance(data_paths, list) else [data_paths]
        self.is_training = is_training
        
        # Set battery parameters
        self.battery_capacity = battery_capacity if battery_capacity is not None else DEFAULT_BATTERY_CAPACITY
        self.inverter_power = inverter_power if inverter_power is not None else DEFAULT_INVERTER_POWER
        
        print(f"Battery Configuration:")
        print(f"  Capacity: {self.battery_capacity} kWh")
        print(f"  Max Power: {self.inverter_power} kW")
        
        self.load_data()
        self.reset()
    
    def load_data(self):
        """Load and process AEMO data"""
        dataframes = []
        
        for path in self.data_paths:
            if os.path.exists(path):
                df = pd.read_csv(path)
                # Process according to paper methodology
                df['datetime'] = pd.to_datetime(df['SETTLEMENTDATE'])
                df['interval'] = (df['datetime'].dt.hour * 12 + df['datetime'].dt.minute // 5)
                df['price'] = df['RRP'] / 1000  # Convert to $/kWh
                
                processed_df = pd.DataFrame({
                    'datetime': df['datetime'],
                    'interval': df['interval'], 
                    'price': df['price']
                })
                dataframes.append(processed_df)
            else:
                print(f"Warning: Data file not found: {path}")
        
        if not dataframes:
            raise ValueError("No valid data files found")
        
        self.data = pd.concat(dataframes, ignore_index=True)
        
        # Normalize interval (0-1 range)
        self.data['interval_norm'] = self.data['interval'] / (INTERVALS_PER_DAY - 1)
        
        # Normalize price (min-max normalization with negative price clipping)
        # Clip negative prices to 0 before normalization
        price_clipped = self.data['price'].clip(lower=0)
        self.price_min = max(0, self.data['price'].min())  # Clip negative min to 0
        self.price_max = price_clipped.max()
        self.data['price_norm'] = (price_clipped - self.price_min) / (self.price_max - self.price_min)
        
        print(f"Loaded {len(self.data)} data points from {len(dataframes)} files")
        print(f"Price range: ${self.price_min:.4f} to ${self.price_max:.4f} per kWh")
    
    def reset(self):
        """Reset environment to initial state"""
        self.current_step = 0
        self.soc = STARTING_SOC
        self.total_cost = 0.0
        self.total_revenue = 0.0
        self.cycle_count = 0.0
        return self._get_state()
    
    def _get_state(self):
        """Get current state vector as defined in paper: (t, SOC, ρ)"""
        if self.current_step >= len(self.data):
            return np.array([0.0, self.soc, 0.0])
        
        current_data = self.data.iloc[self.current_step]
        return np.array([
            current_data['interval_norm'],  # t normalized
            self.soc,                       # SOC_t
            current_data['price_norm']      # ρ_t normalized
        ])
    
    def step(self, action):
        """Execute action and return next state, reward, done, info"""
        if self.current_step >= len(self.data) - 1:
            return self._get_state(), 0.0, True, {}
        
        current_data = self.data.iloc[self.current_step]
        price = current_data['price']
        
        # Map discrete actions to power levels
        # Action 0: Max charge, Action 1: Max discharge, Action 2: Idle
        if action == 0:  # Charge
            power = self.inverter_power
        elif action == 1:  # Discharge  
            power = -self.inverter_power
        else:  # Idle
            power = 0.0
        
        # Apply SOC constraints
        if power > 0 and self.soc >= SOC_MAX:
            power = 0.0
        elif power < 0 and self.soc <= SOC_MIN:
            power = 0.0
        
        # Calculate new SOC with efficiency (following paper equation 5)
        sqrt_efficiency = math.sqrt(EFFICIENCY)
        if power > 0:  # Charging: √η applied
            energy_change = power * TIME_INTERVAL / 60 * sqrt_efficiency
        else:  # Discharging: 1/√η applied
            energy_change = power * TIME_INTERVAL / 60 / sqrt_efficiency
        
        new_soc = self.soc + energy_change / self.battery_capacity
        new_soc = np.clip(new_soc, SOC_MIN, SOC_MAX)
        
        # Calculate actual power based on SOC limits (consistent with paper equation 5)
        actual_energy = (new_soc - self.soc) * self.battery_capacity
        if actual_energy > 0:  # Charging: reverse √η
            actual_power = actual_energy / (TIME_INTERVAL / 60) / sqrt_efficiency
        else:  # Discharging: reverse 1/√η
            actual_power = actual_energy / (TIME_INTERVAL / 60) * sqrt_efficiency
        
        # Calculate reward as negative cost (revenue - cost)
        cost = actual_power * price * TIME_INTERVAL / 60
        reward = -cost  # Negative cost = positive reward for earning money
        
        # Track costs and revenues
        if actual_power > 0:  # Charging (cost)
            self.total_cost += cost
        else:  # Discharging (revenue)
            self.total_revenue += -cost
        
        # Track battery cycling
        self.cycle_count += abs(actual_power) * TIME_INTERVAL / 60 / self.battery_capacity
        
        # Update state
        self.soc = new_soc
        self.current_step += 1
        
        done = self.current_step >= len(self.data) - 1
        next_state = self._get_state()
        
        info = {
            'soc': self.soc,
            'price': price,
            'actual_power': actual_power,
            'cost': cost,
            'net_profit': self.total_revenue - self.total_cost
        }
        
        return next_state, reward, done, info
    
    def get_stats(self):
        """Get environment statistics"""
        return {
            'total_cost': self.total_cost,
            'total_revenue': self.total_revenue,
            'net_profit': self.total_revenue - self.total_cost,
            'cycle_count': self.cycle_count
        }

class StatisticalDemonstrationPolicy:
    """Statistical rule-based policy for generating demonstrations from 202401 data"""
    
    def __init__(self, demo_data_path, charging_hours=6, discharging_hours=4):
        self.demo_data_path = demo_data_path
        self.charging_hours = charging_hours
        self.discharging_hours = discharging_hours
        self.load_and_analyze_demo_data()
    
    def load_and_analyze_demo_data(self):
        """Load 202401 data and perform statistical analysis"""
        print("Performing statistical analysis on 202401 demonstration data...")
        
        df = pd.read_csv(self.demo_data_path)
        df['datetime'] = pd.to_datetime(df['SETTLEMENTDATE'])
        df['price'] = df['RRP'] / 1000  # Convert to $/kWh
        df['hour'] = df['datetime'].dt.hour
        df['interval'] = (df['datetime'].dt.hour * 12 + df['datetime'].dt.minute // 5)
        
        # Calculate percentile thresholds as described in paper
        self.pb = np.percentile(df['price'], 10)  # 5th percentile for buying/charging
        self.ps = np.percentile(df['price'], 90)  # 95th percentile for selling/discharging
        
        # Calculate time windows based on average price patterns
        hourly_prices = df.groupby('hour')['price'].mean()
        
        # Find optimal charging window (lowest average price)
        best_charging_start = 0
        best_charging_avg = float('inf')
        for start_hour in range(24):  # Try all possible starting hours
            # Handle wrap-around (e.g., 22,23,0,1,2,3)
            hours = [(start_hour + i) % 24 for i in range(self.charging_hours)]
            avg_price = sum(hourly_prices[h] for h in hours) / self.charging_hours
            if avg_price < best_charging_avg:
                best_charging_avg = avg_price
                best_charging_start = start_hour

        charging_hours = [(best_charging_start + i) % 24 for i in range(self.charging_hours)]

        # Find optimal discharging window (highest average price, non-overlapping)
        best_discharging_start = 0
        best_discharging_avg = -float('inf')
        for start_hour in range(24):
            hours = [(start_hour + i) % 24 for i in range(self.discharging_hours)]
            # Avoid overlap with charging window
            if not any(h in charging_hours for h in hours):
                avg_price = sum(hourly_prices[h] for h in hours) / self.discharging_hours
                if avg_price > best_discharging_avg:
                    best_discharging_avg = avg_price
                    best_discharging_start = start_hour

        discharging_hours = [(best_discharging_start + i) % 24 for i in range(self.discharging_hours)]
        
        # Convert optimal hours to interval ranges
        self.charging_intervals = []
        for hour in charging_hours:
            start_interval = hour * 12
            end_interval = (hour + 1) * 12 - 1
            self.charging_intervals.extend(range(start_interval, end_interval + 1))
        
        self.discharging_intervals = []
        for hour in discharging_hours:
            start_interval = hour * 12  
            end_interval = (hour + 1) * 12 - 1
            self.discharging_intervals.extend(range(start_interval, end_interval + 1))
        
        print(f"Statistical analysis complete:")
        print(f"  Charging threshold (pb): ${self.pb:.4f}/kWh")
        print(f"  Discharging threshold (ps): ${self.ps:.4f}/kWh")
        print(f"  Charging intervals: {len(self.charging_intervals)} periods")
        print(f"  Discharging intervals: {len(self.discharging_intervals)} periods")
        
        # Display optimal time periods in readable format
        self._display_time_periods(charging_hours, discharging_hours, 
                                  best_charging_avg, best_discharging_avg)
    
    def _display_time_periods(self, charging_hours, discharging_hours, charging_avg, discharging_avg):
        """Display optimal charging and discharging time periods"""
        print(f"\nOptimal Time Windows:")
        
        # Format consecutive hours as ranges
        def format_consecutive_hours(hours):
            if not hours:
                return "None"
            hours = sorted(hours)
            
            # Handle wrap-around case (e.g., [22, 23, 0, 1])
            if len(hours) > 1 and (hours[-1] - hours[0]) > 12:
                # Split at wrap-around point
                wrap_point = -1
                for i in range(1, len(hours)):
                    if hours[i] < hours[i-1]:
                        wrap_point = i
                        break
                
                if wrap_point > 0:
                    return f"{hours[wrap_point]:02d}:00-{hours[-1]:02d}:59, {hours[0]:02d}:00-{hours[wrap_point-1]:02d}:59"
            
            # Normal consecutive range
            return f"{hours[0]:02d}:00-{hours[-1]:02d}:59"
        
        charging_range = format_consecutive_hours(charging_hours)
        discharging_range = format_consecutive_hours(discharging_hours)
        
        print(f"  Charging window ({self.charging_hours}h): {charging_range} - Avg: ${charging_avg:.4f}/kWh")
        print(f"  Discharging window ({self.discharging_hours}h): {discharging_range} - Avg: ${discharging_avg:.4f}/kWh")
    
    def select_action(self, state, raw_price, raw_interval):
        """Select action based on statistical demonstration policy"""
        interval_norm, soc, price_norm = state
        
        # Convert back to raw values for decision making
        interval = int(raw_interval)
        price = raw_price
        
        # Apply statistical policy as defined in paper equation (7)
        if price <= self.pb or interval in self.charging_intervals:
            return 0  # Charge (Pmax)
        elif price >= self.ps or interval in self.discharging_intervals:
            return 1  # Discharge (-Pmax)
        else:
            return 2  # Idle (0)

class DQfSDAgent:
    """Deep Q-Learning from Statistical Demonstrations Agent"""
    
    def __init__(self, state_size, action_size, learning_rate=0.001, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995,
                 buffer_size=100000, batch_size=64, update_target_freq=100,
                 pretrain_steps=5000, demo_weight=1.0, margin=0.8, n_step=1,
                 charging_hours=6, discharging_hours=4, seed=42):
        
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.update_target_freq = update_target_freq
        
        # DQfSD specific parameters
        self.pretrain_steps = pretrain_steps
        self.demo_weight = demo_weight
        self.margin = margin
        self.n_step = n_step
        self.seed = seed
        
        # Set random seeds for reproducibility
        set_seeds(seed)
        self.is_pretrained = False
        self.charging_hours = charging_hours
        self.discharging_hours = discharging_hours
        
        # Networks
        self.policy_net = DQNetwork(state_size, action_size).to(device)
        self.target_net = DQNetwork(state_size, action_size).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        
        # Replay buffer with n-step support and demonstration policy
        self.memory = PrioritizedReplayBuffer(buffer_size, n_step=self.n_step, gamma=self.gamma)
        self.demo_policy = StatisticalDemonstrationPolicy(DEMO_DATA_PATH, 
                                                         self.charging_hours, 
                                                         self.discharging_hours)
        self.train_step_counter = 0
    
    def generate_demonstrations(self, demo_env, episodes=10):
        """Generate demonstration data using statistical policy"""
        print(f"Generating {episodes} demonstration episodes...")
        
        demo_count = 0
        total_demo_reward = 0
        
        for episode in range(episodes):
            state = demo_env.reset()
            done = False
            episode_reward = 0
            
            while not done:
                # Get raw values for policy decision
                current_data = demo_env.data.iloc[demo_env.current_step]
                raw_price = current_data['price']
                raw_interval = current_data['interval']
                
                action = self.demo_policy.select_action(state, raw_price, raw_interval)
                next_state, reward, done, _ = demo_env.step(action)
                
                if next_state is not None:
                    self.memory.add(state, action, reward, next_state, done, is_demo=True)
                    demo_count += 1
                
                state = next_state
                episode_reward += reward
            
            total_demo_reward += episode_reward
            
            if (episode + 1) % 5 == 0:
                avg_reward = total_demo_reward / (episode + 1)
                stats = demo_env.get_stats()
                print(f"Demo episode {episode + 1}/{episodes}, "
                      f"Reward: {episode_reward:.2f}, Profit: ${stats['net_profit']:.2f}")
        
        print(f"Generated {demo_count} demonstration transitions")
        return demo_count
    
    def pretrain_on_demonstrations(self):
        """Pre-train network on demonstration data"""
        if len(self.memory) == 0:
            print("No demonstration data available")
            return
        
        print(f"Pre-training on demonstrations for {self.pretrain_steps} steps...")
        
        pretrain_losses = []
        for step in range(self.pretrain_steps):
            if len(self.memory) < self.batch_size:
                break
            
            loss = self._train_step(pretrain_only=True)
            if loss is not None:
                pretrain_losses.append(loss)
            
            if (step + 1) % 500 == 0:
                avg_loss = np.mean(pretrain_losses[-500:]) if pretrain_losses else 0
                print(f"Pre-training step {step + 1}/{self.pretrain_steps}, Loss: {avg_loss:.6f}")
        
        self.is_pretrained = True
        avg_loss = np.mean(pretrain_losses) if pretrain_losses else 0
        print(f"Pre-training completed. Average loss: {avg_loss:.6f}")
    
    def select_action(self, state, evaluate=False):
        """Select action using epsilon-greedy policy"""
        if not evaluate and np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return torch.argmax(q_values).item()
    
    def add_experience(self, state, action, reward, next_state, done):
        """Add experience to replay buffer"""
        self.memory.add(state, action, reward, next_state, done, is_demo=False)
    
    def _supervised_margin_loss(self, q_values, actions, is_demos):
        """Calculate supervised margin loss (JD) from paper"""
        demo_mask = torch.FloatTensor(is_demos).to(device)
        
        if demo_mask.sum() == 0:  # No demonstrations in batch
            return torch.tensor(0.0, device=device)
        
        # Get Q-values for demonstrated actions
        demo_q_values = q_values.gather(1, actions)
        
        # Create margin matrix
        margin_matrix = torch.ones_like(q_values) * self.margin
        margin_matrix.scatter_(1, actions, 0)
        
        # Find max Q-value among non-demonstrated actions
        max_other_q = (q_values + margin_matrix).max(1)[0].unsqueeze(1)
        
        # Calculate margin loss only for demonstration data
        margin_loss = demo_mask.unsqueeze(1) * torch.clamp(max_other_q - demo_q_values, min=0)
        
        return margin_loss.mean()
    
    def _n_step_td_loss(self, states, actions, rewards, next_states, dones, weights):
        """Calculate n-step TD loss (Jn) using forward view from DQfD paper"""
        if self.n_step == 1:
            # If n=1, this is the same as 1-step TD loss, return zero to avoid double counting
            return torch.tensor(0.0, device=device)
        
        # Calculate current Q-values for selected actions
        current_q_values = self.policy_net(states)
        current_q_selected = current_q_values.gather(1, actions)
        
        # For n-step targets, we need to calculate:
        # rt + γrt+1 + ... + γ^(n-1)rt+n-1 + max_a γ^n Q(st+n, a)
        # Since we stored the n-step accumulated reward in 'rewards', we need to add the bootstrapped value
        
        with torch.no_grad():
            # Get max Q-value for next state (after n steps)
            next_q_values = self.target_net(next_states)
            next_max_q = next_q_values.max(1)[0].unsqueeze(1)
            
            # N-step target: accumulated_n_step_reward + γ^n * max_a Q(s_{t+n}, a) * (1 - done)
            n_step_targets = rewards + (self.gamma ** self.n_step) * next_max_q * (1 - dones)
        
        # N-step TD loss: (n_step_target - Q(s,a))^2
        n_step_loss = F.mse_loss(current_q_selected, n_step_targets, reduction='none')
        n_step_loss = (n_step_loss * weights).mean()
        
        return n_step_loss
    
    def _train_step(self, pretrain_only=False):
        """Single training step with DQfSD loss combination"""
        if len(self.memory) < self.batch_size:
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones, is_demos, weights, indices = self.memory.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(states)).to(device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
        next_states = torch.FloatTensor(np.array(next_states)).to(device)
        dones = torch.FloatTensor([1 if done else 0 for done in dones]).unsqueeze(1).to(device)
        weights = torch.FloatTensor(weights).unsqueeze(1).to(device)
        
        # Calculate current Q-values
        current_q_values = self.policy_net(states)
        current_q_selected = current_q_values.gather(1, actions)
        
        # Calculate target Q-values (J1 - 1-step TD loss)
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target_q_values = rewards + (self.gamma * next_q_values * (1 - dones))
        
        # 1-step TD loss (J1)
        td_loss = F.mse_loss(current_q_selected, target_q_values, reduction='none')
        td_loss = (td_loss * weights).mean()
        
        # N-step TD loss (Jn) - using forward view method from DQfD paper
        n_step_loss = self._n_step_td_loss(states, actions, rewards, next_states, dones, weights)
        
        # Supervised margin loss (JD) 
        margin_loss = self._supervised_margin_loss(current_q_values, actions, is_demos)
        
        # L2 regularization (JL2)
        l2_loss = sum(p.pow(2.0).sum() for p in self.policy_net.parameters())
        
        # Combine losses according to paper equation (8): J(Q) = λJD(Q) + J1(Q) + Jn(Q) + JL2(Q)
        demo_ratio = sum(is_demos) / len(is_demos) if is_demos else 0
        
        if pretrain_only:
            # During pre-training, focus on demonstration losses
            total_loss = td_loss + n_step_loss + self.demo_weight * margin_loss + 1e-5 * l2_loss
        else:
            # During normal training, balance all losses
            total_loss = td_loss + n_step_loss + demo_ratio * self.demo_weight * margin_loss + 1e-5 * l2_loss
        
        # Backpropagation
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Update priorities
        td_errors = torch.abs(current_q_selected - target_q_values).detach().cpu().numpy().flatten()
        self.memory.update_priorities(indices, td_errors)
        
        return total_loss.item()
    
    def train(self):
        """Train the network"""
        loss = self._train_step(pretrain_only=False)
        
        if loss is not None:
            # Update target network
            self.train_step_counter += 1
            if self.train_step_counter % self.update_target_freq == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())
            
            # Decay epsilon
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
        
        return loss
    
    def save(self, path):
        """Save model"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'is_pretrained': self.is_pretrained
        }, path)
    
    def load(self, path):
        """Load model"""
        checkpoint = torch.load(path, map_location=device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.is_pretrained = checkpoint.get('is_pretrained', False)

def train_dqfsd(agent, demo_env, train_env, episodes=100, save_path=None, 
               patience=20, loss_threshold=1e-4):
    """Train DQfSD agent according to paper methodology with early stopping"""
    if save_path is None:
        timestamp = datetime.datetime.now().strftime('%Y%m%d%H%M')
        save_path = f'Models/dqfsd/{timestamp}/dqfsd_battery_model.pth'
    
    print("=== Starting DQfSD Training ===")
    print(f"Early stopping: patience={patience}, loss_threshold={loss_threshold}")
    
    # Phase 1: Generate demonstrations from 202401 data
    print("\n=== Phase 1: Statistical Demonstration Generation ===")
    demo_count = agent.generate_demonstrations(demo_env, episodes=5)
    
    # Lock demonstrations to prevent overwriting
    agent.memory.lock_demonstrations()
    
    # Phase 2: Pre-train on demonstrations
    print("\n=== Phase 2: Pre-training on Demonstrations ===")
    agent.pretrain_on_demonstrations()
    
    # Phase 3: Main DQfSD training on 202402-06 data
    print("\n=== Phase 3: Main DQfSD Training ===")
    rewards_history = []
    loss_history = []
    best_reward = -float('inf')
    start_time = time.time()
    
    # Early stopping variables
    best_loss = float('inf')
    patience_counter = 0
    convergence_window = min(10, patience)  # Window for loss convergence check
    
    for episode in range(episodes):
        state = train_env.reset()
        total_reward = 0
        episode_losses = []
        done = False
        
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = train_env.step(action)
            
            if next_state is not None:
                agent.add_experience(state, action, reward, next_state, done)
            
            # Train the agent
            loss = agent.train()
            if loss is not None:
                episode_losses.append(loss)
            
            state = next_state
            total_reward += reward
        
        rewards_history.append(total_reward)
        current_loss = np.mean(episode_losses) if episode_losses else 0
        loss_history.append(current_loss)
        
        # Save best model
        if total_reward > best_reward:
            best_reward = total_reward
            # Save with episode number for tracking
            agent.save(save_path.replace('.pth', f'_{episode+1}.pth'))
            # Save to main MODEL_PATH for easy access
            agent.save(MODEL_PATH)
            print(f"  ✓ New best model saved at episode {episode+1}: {MODEL_PATH}")
        
        # Early stopping check based on loss convergence
        if episode >= convergence_window:
            # Calculate average loss over the convergence window
            recent_losses = loss_history[-convergence_window:]
            avg_recent_loss = np.mean(recent_losses)
            loss_std = np.std(recent_losses)
            
            # Check if loss has converged (low standard deviation and improvement)
            if avg_recent_loss < best_loss - loss_threshold:
                best_loss = avg_recent_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Stop if loss has converged (stable with small variations)
            if loss_std < loss_threshold and patience_counter >= patience:
                print(f"\nEarly stopping at episode {episode+1}")
                print(f"Loss converged: avg={avg_recent_loss:.6f}, std={loss_std:.6f}")
                break
        
        # Print progress
        if (episode + 1) % 10 == 0:
            stats = train_env.get_stats()
            demo_ratio = agent.memory.get_demo_ratio()
            
            print(f"Episode {episode+1}/{episodes}")
            print(f"  Reward: {total_reward:.2f}, Best: {best_reward:.2f}")
            print(f"  Profit: ${stats['net_profit']:.2f}, Cycles: {stats['cycle_count']:.2f}")
            print(f"  Epsilon: {agent.epsilon:.4f}, Demo Ratio: {demo_ratio:.3f}")
            print(f"  Loss: {current_loss:.6f}, Patience: {patience_counter}/{patience}")
    
    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.2f} seconds")
    
    # Ensure best model is saved to MODEL_PATH
    agent.save(MODEL_PATH)
    print(f"Final best model saved to: {MODEL_PATH}")
    
    return rewards_history, loss_history

def evaluate_agent(agent, env, episodes=5, max_steps_per_episode=None):
    """Evaluate trained agent"""
    print("=== Evaluating DQfSD Agent ===")
    
    rewards = []
    profits = []
    cycles = []
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        steps = 0
        
        while not done and (max_steps_per_episode is None or steps < max_steps_per_episode):
            action = agent.select_action(state, evaluate=True)
            next_state, reward, done, _ = env.step(action)
            state = next_state
            total_reward += reward
            steps += 1
        
        stats = env.get_stats()
        rewards.append(total_reward)
        profits.append(stats['net_profit'])
        cycles.append(stats['cycle_count'])
        
        print(f"Episode {episode+1}: Reward: {total_reward:.2f}, Profit: ${stats['net_profit']:.2f}, Cycles: {stats['cycle_count']:.2f}")
    
    avg_reward = np.mean(rewards)
    avg_profit = np.mean(profits)
    avg_cycles = np.mean(cycles)
    efficiency = avg_profit / max(avg_cycles, 0.001)  # $/cycle
    
    print(f"\nAverage Results:")
    print(f"  Reward: {avg_reward:.2f}")
    print(f"  Profit: ${avg_profit:.2f}")
    print(f"  Battery Cycles: {avg_cycles:.2f}")
    print(f"  Energy Efficiency: {efficiency:.2f} $/cycle")
    
    return rewards, profits, cycles

def plot_results(rewards_history, loss_history):
    """Plot training results"""
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(rewards_history)
    plt.title('DQfSD Training Rewards')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    
    plt.subplot(1, 2, 2)
    plt.plot(loss_history)
    plt.title('DQfSD Training Loss')
    plt.xlabel('Episode')
    plt.ylabel('Loss')
    
    plt.tight_layout()
    
    # Save to images folder with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("images", exist_ok=True)
    plot_file = f'images/dqfsd_training_results_{timestamp}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"Training plot saved to: {plot_file}")
    plt.show()

def main():
    parser = argparse.ArgumentParser(description='DQfSD Battery Scheduler')
    parser.add_argument('--episodes', type=int, default=100, help='Training episodes')
    parser.add_argument('--eval', action='store_true', help='Evaluation mode')
    parser.add_argument('--model', type=str, default=MODEL_PATH, help='Model path')
    parser.add_argument('--battery-capacity', type=float, default=DEFAULT_BATTERY_CAPACITY, 
                        help=f'Battery capacity in kWh (default: {DEFAULT_BATTERY_CAPACITY})')
    parser.add_argument('--inverter-power', type=float, default=DEFAULT_INVERTER_POWER,
                        help=f'Inverter max power in kW (default: {DEFAULT_INVERTER_POWER})')
    parser.add_argument('--n-step', type=int, default=6,
                        help='N-step for TD loss (default: 3)')
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience (default: 20)')
    parser.add_argument('--loss-threshold', type=float, default=1e-4,
                        help='Loss convergence threshold (default: 1e-4)')
    parser.add_argument('--charging-hours', type=int, default=6,
                        help='Hours for optimal charging window (default: 6)')
    parser.add_argument('--discharging-hours', type=int, default=3,
                        help='Hours for optimal discharging window (default: 3)')
    args = parser.parse_args()
    
    # Create environments with specified battery parameters
    demo_env = BatteryEnvironment(DEMO_DATA_PATH, 
                                 battery_capacity=args.battery_capacity,
                                 inverter_power=args.inverter_power)
    train_env = BatteryEnvironment(TRAINING_DATA_PATHS,
                                  battery_capacity=args.battery_capacity, 
                                  inverter_power=args.inverter_power)
    
    # Create DQfSD agent
    agent = DQfSDAgent(
        state_size=3,  # (t, SOC, ρ) as per paper
        action_size=3,  # charge, discharge, idle
        learning_rate=0.001,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995,
        buffer_size=100000,
        batch_size=64,
        pretrain_steps=5000,
        demo_weight=1.0,
        margin=0.8,
        n_step=args.n_step,
        charging_hours=args.charging_hours,
        discharging_hours=args.discharging_hours
    )
    
    if args.eval:
        # Load and evaluate
        if os.path.exists(args.model):
            agent.load(args.model)
            print(f"Loaded model from {args.model}")
            evaluate_agent(agent, train_env)
        else:
            print(f"Model not found: {args.model}")
    else:
        # Train agent
        rewards_history, loss_history = train_dqfsd(
            agent, demo_env, train_env, episodes=args.episodes,
            patience=args.patience, loss_threshold=args.loss_threshold
        )
        
        # Plot results
        plot_results(rewards_history, loss_history)
        
        # Final evaluation
        print("\n" + "="*50)
        evaluate_agent(agent, train_env)

if __name__ == "__main__":
    main()