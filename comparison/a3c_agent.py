"""
Simplified A3C Agent for Battery Energy Arbitrage

Single-threaded version to avoid threading issues while maintaining A3C architecture.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import random
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seeds(seed=42):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

class ActorCriticNetwork(nn.Module):
    """Shared network for actor and critic in A3C"""
    
    def __init__(self, state_size, action_size, hidden_size=128):
        super(ActorCriticNetwork, self).__init__()
        
        # Shared layers
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        
        # Actor head
        self.actor = nn.Linear(hidden_size, action_size)
        
        # Critic head
        self.critic = nn.Linear(hidden_size, 1)
        
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        
        # Actor output (action probabilities)
        action_probs = F.softmax(self.actor(x), dim=-1)
        
        # Critic output (state value)
        value = self.critic(x)
        
        return action_probs, value

class A3CAgent:
    """Simplified single-threaded A3C Agent"""
    
    def __init__(self, state_size, action_size, learning_rate=0.001, gamma=0.99,
                 entropy_coeff=0.01, value_coeff=0.5, n_steps=20, num_workers=1, seed=42):
        
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.entropy_coeff = entropy_coeff
        self.value_coeff = value_coeff
        self.n_steps = n_steps
        self.num_workers = 1  # Force single-threaded
        self.seed = seed
        
        # Set random seeds for reproducibility
        set_seeds(seed)
        
        # Network
        self.network = ActorCriticNetwork(state_size, action_size).to(device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate)
        
    def compute_returns(self, rewards, next_value, dones):
        """Compute discounted returns"""
        returns = []
        R = next_value
        
        for i in reversed(range(len(rewards))):
            R = rewards[i] + self.gamma * R * (1 - dones[i])
            returns.insert(0, R)
        
        return returns
    
    def select_action(self, state, evaluate=False):
        """Select action given state"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        
        with torch.no_grad():
            action_probs, _ = self.network(state_tensor)
        
        if evaluate:
            # Use greedy action for evaluation
            action = torch.argmax(action_probs).item()
            return action
        else:
            # Sample action from distribution
            dist = Categorical(action_probs)
            action = dist.sample()
            return action.item()
    
    def train(self, env_factory, max_episodes=1000, save_path=None):
        """Train the agent"""
        print(f"Starting simplified A3C training...")
        
        env = env_factory()
        episode_count = 0
        best_reward = float('-inf')
        best_model_episode = 0
        
        while episode_count < max_episodes:
            state = env.reset()
            done = False
            episode_reward = 0
            
            # Storage for experience
            states = []
            actions = []
            rewards = []
            values = []
            dones = []
            
            # Run full episode, updating every n_steps
            while not done:
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    action_probs, value = self.network(state_tensor)
                    dist = Categorical(action_probs)
                    action = dist.sample()
                
                next_state, reward, done, _ = env.step(action.item())
                
                # Store experience
                states.append(state)
                actions.append(action.item())
                rewards.append(reward)
                values.append(value.item())
                dones.append(done)
                
                state = next_state
                episode_reward += reward
                
                # Update network every n_steps or at episode end
                if len(states) >= self.n_steps or done:
                    # Bootstrap value for next state
                    if done:
                        next_value = 0
                    else:
                        with torch.no_grad():
                            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                            _, next_value = self.network(state_tensor)
                            next_value = next_value.item()
                    
                    # Update network
                    self.update_network(states, actions, rewards, values, dones, next_value)
                    
                    # Clear buffers
                    states = []
                    actions = []
                    rewards = []
                    values = []
                    dones = []
            
            # Track best model (save if this episode achieved the best reward)
            if episode_reward > best_reward and save_path is not None:
                best_reward = episode_reward
                best_model_episode = episode_count + 1
                self.save(save_path)
                print(f"    ★ New best model saved! Episode {best_model_episode}, Reward: {best_reward:.2f}")
            
            # Print progress
            if episode_count % 50 == 0:
                print(f"Episode {episode_count}, Reward: {episode_reward:.2f}")
            
            episode_count += 1
        
        print(f"=== A3C Training Complete ===")
        print(f"Best model: Episode {best_model_episode}, Reward: {best_reward:.2f}")
        print(f"Total episodes: {episode_count}")
        
        return {
            'best_reward': best_reward,
            'best_episode': best_model_episode,
            'total_episodes': episode_count
        }
    
    def update_network(self, states, actions, rewards, values, dones, next_value):
        """Update the network with collected experience"""
        if len(states) == 0:
            return
        
        # Compute returns
        returns = self.compute_returns(rewards, next_value, dones)
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(states)).to(device)
        actions = torch.LongTensor(actions).to(device)
        returns = torch.FloatTensor(returns).to(device)
        values = torch.FloatTensor(values).to(device)
        
        # Compute advantages
        advantages = returns - values
        
        # Forward pass through network
        action_probs, new_values = self.network(states)
        dist = Categorical(action_probs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy().mean()
        
        # Compute losses
        actor_loss = -(log_probs * advantages.detach()).mean()
        critic_loss = F.mse_loss(new_values.squeeze(), returns)
        total_loss = actor_loss + self.value_coeff * critic_loss - self.entropy_coeff * entropy
        
        # Update network
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
        self.optimizer.step()
    
    def save(self, path):
        """Save model"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'network': self.network.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }, path)
    
    def load(self, path):
        """Load model"""
        checkpoint = torch.load(path, map_location=device)
        self.network.load_state_dict(checkpoint['network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])