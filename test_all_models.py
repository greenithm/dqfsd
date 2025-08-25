"""
Comprehensive model testing script for all agent types
Tests DQfSD, DQN, PPO, and A3C models with similar settings for comparison
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter
import time
import torch
from pathlib import Path

# Set publication-ready style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Add paths for imports
sys.path.append('.')
sys.path.append('comparison')

from dqfsd_battery_scheduler import BatteryEnvironment, DQfSDAgent, StatisticalDemonstrationPolicy
from comparison.dqn_agent import DQNAgent
from comparison.ppo_agent import PPOAgent  
from comparison.a3c_agent import A3CAgent
from data_loader import load_aemo_data, process_aemo_data

def find_models(model_dir):
    """Find all available models in directory"""
    models = []
    if os.path.exists(model_dir):
        for file in os.listdir(model_dir):
            if file.endswith('.pth'):
                models.append(os.path.join(model_dir, file))
    return sorted(models)

def get_model_path(model_type, args):
    """Get model path for given model type based on arguments"""
    model_type_lower = model_type.lower()
    
    # Check for specific model path arguments first
    if model_type_lower == 'dqfsd' and args.dqfsd_model:
        return args.dqfsd_model
    elif model_type_lower == 'dqn' and args.dqn_model:
        return args.dqn_model
    elif model_type_lower == 'ppo' and args.ppo_model:
        return args.ppo_model
    elif model_type_lower == 'a3c' and args.a3c_model:
        return args.a3c_model
    
    # Use default model directory with standard naming
    return os.path.join(args.model_dir, f"{model_type_lower}_model.pth")

def load_test_data(data_months):
    """Load test data for specified months"""
    all_data = []
    
    for month in data_months:
        data_path = f"aemo/qld/PRICE_AND_DEMAND_{month}_QLD1.csv"
        if os.path.exists(data_path):
            print(f"Loading {data_path}...")
            df = load_aemo_data(data_path)
            df_processed = process_aemo_data(df)
            all_data.append(df_processed)
            print(f"  Loaded {len(df_processed)} records")
        else:
            print(f"Warning: Data file not found: {data_path}")
    
    if not all_data:
        raise FileNotFoundError("No test data files found!")
    
    # Combine all data
    combined_data = pd.concat(all_data, ignore_index=True)
    print(f"Total test data records: {len(combined_data)}")
    
    return combined_data

def test_dqfsd_model(model_path, env, test_steps, detailed_plots=False, timestamp=None):
    """Test DQfSD model"""
    print(f"Testing DQfSD model: {os.path.basename(model_path)}")
    
    # Initialize DQfSD agent
    agent = DQfSDAgent(
        state_size=3,
        action_size=3
    )
    
    # Load model
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location='cpu')
        agent.policy_net.load_state_dict(checkpoint['policy_net'])
        agent.target_net.load_state_dict(checkpoint['target_net'])
        print("  ✓ Model loaded successfully")
    else:
        print(f"  ❌ Model not found: {model_path}")
        return None
    
    # Run test
    state = env.reset()
    total_reward = 0
    actions_taken = {'charge': 0, 'discharge': 0, 'idle': 0}
    steps = 0
    done = False
    
    # Track detailed data for plots (always track for cumulative reward)
    soc_history = []
    profit_history = []
    action_history = []
    price_history = []
    cumulative_reward_history = []
    
    while not done and (test_steps == 0 or steps < test_steps):
        action = agent.select_action(state, evaluate=True)
        next_state, reward, done, info = env.step(action)
        
        # Track actions
        action_names = ['charge', 'discharge', 'idle']
        actions_taken[action_names[action]] += 1
        
        # Track data for cumulative reward chart (always track)
        soc_history.append(env.soc)
        profit_history.append(env.total_revenue - env.total_cost)
        action_history.append(action)
        price_history.append(info['price'])
        total_reward += reward
        cumulative_reward_history.append(total_reward)
        
        state = next_state
        steps += 1
    
    result = {
        'model_type': 'DQfSD',
        'model_path': model_path,
        'total_reward': total_reward,
        'steps': steps,
        'actions': actions_taken,
        'final_soc': env.soc,
        'battery_cycles': env.cycle_count,
        'cumulative_reward_history': cumulative_reward_history,
        'soc_history': soc_history,
        'profit_history': profit_history,
        'action_history': action_history,
        'price_history': price_history
    }
    
    # Generate detailed plots if requested
    if detailed_plots and steps > 0:
        result['plot_file'] = create_detailed_plots(
            soc_history, profit_history, action_history, price_history, 
            model_path, 'DQfSD'
        )
    
    return result

def test_dqn_model(model_path, env, test_steps, detailed_plots=False, timestamp=None):
    """Test DQN model"""
    print(f"Testing DQN model: {os.path.basename(model_path)}")
    
    # Initialize DQN agent
    agent = DQNAgent(state_size=3, action_size=3)
    
    # Load model
    if os.path.exists(model_path):
        agent.load(model_path)
        print("  ✓ Model loaded successfully")
    else:
        print(f"  ❌ Model not found: {model_path}")
        return None
    
    # Run test
    state = env.reset()
    total_reward = 0
    actions_taken = {'charge': 0, 'discharge': 0, 'idle': 0}
    steps = 0
    done = False
    
    # Track detailed data for plots (always track for cumulative reward)
    soc_history = []
    profit_history = []
    action_history = []
    price_history = []
    cumulative_reward_history = []
    
    while not done and (test_steps == 0 or steps < test_steps):
        action = agent.select_action(state, evaluate=True)
        next_state, reward, done, info = env.step(action)
        
        # Track actions
        action_names = ['charge', 'discharge', 'idle']
        actions_taken[action_names[action]] += 1
        
        # Track data for cumulative reward chart (always track)
        soc_history.append(env.soc)
        profit_history.append(env.total_revenue - env.total_cost)
        action_history.append(action)
        price_history.append(info['price'])
        total_reward += reward
        cumulative_reward_history.append(total_reward)
        
        state = next_state
        steps += 1
    
    result = {
        'model_type': 'DQN',
        'model_path': model_path,
        'total_reward': total_reward,
        'steps': steps,
        'actions': actions_taken,
        'final_soc': env.soc,
        'battery_cycles': env.cycle_count,
        'cumulative_reward_history': cumulative_reward_history,
        'soc_history': soc_history,
        'profit_history': profit_history,
        'action_history': action_history,
        'price_history': price_history
    }
    
    # Generate detailed plots if requested
    if detailed_plots and steps > 0:
        result['plot_file'] = create_detailed_plots(
            soc_history, profit_history, action_history, price_history, 
            model_path, 'DQN'
        )
    
    return result

def test_ppo_model(model_path, env, test_steps, detailed_plots=False, timestamp=None):
    """Test PPO model"""
    print(f"Testing PPO model: {os.path.basename(model_path)}")
    
    # Initialize PPO agent
    agent = PPOAgent(state_size=3, action_size=3)
    
    # Load model
    if os.path.exists(model_path):
        agent.load(model_path)
        print("  ✓ Model loaded successfully")
    else:
        print(f"  ❌ Model not found: {model_path}")
        return None
    
    # Run test
    state = env.reset()
    total_reward = 0
    actions_taken = {'charge': 0, 'discharge': 0, 'idle': 0}
    steps = 0
    done = False
    
    # Track detailed data for plots (always track for cumulative reward)
    soc_history = []
    profit_history = []
    action_history = []
    price_history = []
    cumulative_reward_history = []
    
    while not done and (test_steps == 0 or steps < test_steps):
        action_result = agent.select_action(state, evaluate=True)
        # PPO returns tuple (action, log_prob, value) in evaluate mode
        if isinstance(action_result, tuple):
            action = int(action_result[0])  # Ensure it's an integer
        else:
            action = int(action_result)  # Ensure it's an integer
            
        next_state, reward, done, info = env.step(action)
        
        # Track actions
        action_names = ['charge', 'discharge', 'idle']
        actions_taken[action_names[action]] += 1
        
        # Track data for cumulative reward chart (always track)
        soc_history.append(env.soc)
        profit_history.append(env.total_revenue - env.total_cost)
        action_history.append(action)
        price_history.append(info['price'])
        total_reward += reward
        cumulative_reward_history.append(total_reward)
        
        state = next_state
        steps += 1
    
    result = {
        'model_type': 'PPO',
        'model_path': model_path,
        'total_reward': total_reward,
        'steps': steps,
        'actions': actions_taken,
        'final_soc': env.soc,
        'battery_cycles': env.cycle_count,
        'cumulative_reward_history': cumulative_reward_history,
        'soc_history': soc_history,
        'profit_history': profit_history,
        'action_history': action_history,
        'price_history': price_history
    }
    
    # Generate detailed plots if requested
    if detailed_plots and steps > 0:
        result['plot_file'] = create_detailed_plots(
            soc_history, profit_history, action_history, price_history, 
            model_path, 'PPO'
        )
    
    return result

def test_a3c_model(model_path, env, test_steps, detailed_plots=False, timestamp=None):
    """Test A3C model"""
    print(f"Testing A3C model: {os.path.basename(model_path)}")
    
    # Initialize A3C agent
    agent = A3CAgent(state_size=3, action_size=3)
    
    # Load model
    if os.path.exists(model_path):
        agent.load(model_path)
        print("  ✓ Model loaded successfully")
    else:
        print(f"  ❌ Model not found: {model_path}")
        return None
    
    # Run test
    state = env.reset()
    total_reward = 0
    actions_taken = {'charge': 0, 'discharge': 0, 'idle': 0}
    steps = 0
    done = False
    
    # Track detailed data for plots (always track for cumulative reward)
    soc_history = []
    profit_history = []
    action_history = []
    price_history = []
    cumulative_reward_history = []
    
    while not done and (test_steps == 0 or steps < test_steps):
        action = agent.select_action(state, evaluate=True)
        next_state, reward, done, info = env.step(action)
        
        # Track actions
        action_names = ['charge', 'discharge', 'idle']
        actions_taken[action_names[action]] += 1
        
        # Track data for cumulative reward chart (always track)
        soc_history.append(env.soc)
        profit_history.append(env.total_revenue - env.total_cost)
        action_history.append(action)
        price_history.append(info['price'])
        total_reward += reward
        cumulative_reward_history.append(total_reward)
        
        state = next_state
        steps += 1
    
    result = {
        'model_type': 'A3C',
        'model_path': model_path,
        'total_reward': total_reward,
        'steps': steps,
        'actions': actions_taken,
        'final_soc': env.soc,
        'battery_cycles': env.cycle_count,
        'cumulative_reward_history': cumulative_reward_history,
        'soc_history': soc_history,
        'profit_history': profit_history,
        'action_history': action_history,
        'price_history': price_history
    }
    
    # Generate detailed plots if requested
    if detailed_plots and steps > 0:
        result['plot_file'] = create_detailed_plots(
            soc_history, profit_history, action_history, price_history, 
            model_path, 'A3C'
        )
    
    return result

def test_rule_based_model(env, test_steps, detailed_plots=False, timestamp=None):
    """Test DQfSD rule-based statistical policy"""
    print(f"Testing Rule-Based Policy (DQfSD Statistical Demonstrations)")
    
    # Initialize the statistical demonstration policy
    demo_data_path = "aemo/qld/PRICE_AND_DEMAND_202401_QLD1.csv"
    if not os.path.exists(demo_data_path):
        print(f"  ❌ Demo data not found: {demo_data_path}")
        return None
    
    policy = StatisticalDemonstrationPolicy(demo_data_path)
    print("  ✓ Rule-based policy loaded successfully")
    
    # Run test
    state = env.reset()
    total_reward = 0
    actions_taken = {'charge': 0, 'discharge': 0, 'idle': 0}
    steps = 0
    done = False
    
    # Track detailed data for plots (always track for cumulative reward)
    soc_history = []
    profit_history = []
    action_history = []
    price_history = []
    cumulative_reward_history = []
    
    while not done and (test_steps == 0 or steps < test_steps):
        # Get raw price and interval for rule-based policy
        current_data = env.data.iloc[env.current_step]
        raw_price = current_data['price']
        raw_interval = current_data['interval']
        
        # Select action using rule-based policy
        action = policy.select_action(state, raw_price, raw_interval)
        next_state, reward, done, info = env.step(action)
        
        # Track actions
        action_names = ['charge', 'discharge', 'idle']
        actions_taken[action_names[action]] += 1
        
        # Track data for cumulative reward chart (always track)
        soc_history.append(env.soc)
        profit_history.append(env.total_revenue - env.total_cost)
        action_history.append(action)
        price_history.append(info['price'])
        total_reward += reward
        cumulative_reward_history.append(total_reward)
        
        state = next_state
        steps += 1
    
    result = {
        'model_type': 'Rule-Based',
        'model_path': 'statistical_policy',
        'total_reward': total_reward,
        'steps': steps,
        'actions': actions_taken,
        'final_soc': env.soc,
        'battery_cycles': env.cycle_count,
        'cumulative_reward_history': cumulative_reward_history,
        'soc_history': soc_history,
        'profit_history': profit_history,
        'action_history': action_history,
        'price_history': price_history
    }
    
    # Generate detailed plots if requested
    if detailed_plots and steps > 0:
        result['plot_file'] = create_detailed_plots(
            soc_history, profit_history, action_history, price_history, 
            'statistical_policy.pth', 'Rule-Based', timestamp or time.strftime("%Y%m%d_%H%M%S")
        )
    
    return result

def create_detailed_plots(soc_history, profit_history, action_history, price_history, model_path, model_type, timestamp):
    """Create publication-quality detailed charts"""
    
    fig, axes = plt.subplots(4, 1, figsize=(16, 14))
    model_name = os.path.basename(model_path).replace('.pth', '')
    fig.suptitle(f'Battery Performance Analysis: {model_type} Model', fontsize=18, fontweight='bold', y=0.98)
    
    # Convert steps to time labels (5-minute intervals)
    def steps_to_time_labels(steps):
        time_labels = []
        for i in range(steps):
            total_hours = i * 5 / 60  # Convert 5-min intervals to hours
            day = int(total_hours // 24) + 1  # Day starts from 1
            hour = int(total_hours % 24)  # Hour within the day (0-23)
            time_labels.append(f"D{day:02d}H{hour:02d}")
        return time_labels
    
    time_labels = steps_to_time_labels(len(soc_history))
    
    # Determine tick spacing based on data length
    tick_spacing = max(1, len(time_labels) // 20)  # Show ~20 ticks max
    x_ticks = list(range(0, len(time_labels), tick_spacing))
    x_tick_labels = [time_labels[i] for i in x_ticks]
    
    # Publication colors
    colors = {
        'primary': '#1f77b4',
        'secondary': '#ff7f0e', 
        'success': '#2ca02c',
        'danger': '#d62728',
        'warning': '#ff7f0e',
        'info': '#17a2b8'
    }
    
    # Plot 1: State of Charge (SOC)
    axes[0].plot(soc_history, color=colors['primary'], linewidth=2.5, label='Battery SOC', alpha=0.9)
    axes[0].axhline(y=0.1, color=colors['danger'], linestyle='--', alpha=0.8, linewidth=2, label='Min SOC (10%)')
    axes[0].axhline(y=1.0, color=colors['danger'], linestyle='--', alpha=0.8, linewidth=2, label='Max SOC (100%)')
    axes[0].fill_between(range(len(soc_history)), soc_history, alpha=0.3, color=colors['primary'])
    axes[0].set_title('Battery State of Charge Over Time', fontsize=14, fontweight='bold', pad=15)
    axes[0].set_ylabel('State of Charge (%)', fontsize=12, fontweight='bold')
    axes[0].set_ylim(0, 1.1)
    axes[0].grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    axes[0].legend(frameon=True, fancybox=True, shadow=True, fontsize=10)
    axes[0].set_xticks(x_ticks)
    axes[0].set_xticklabels(x_tick_labels, rotation=45, ha='right', fontsize=9)
    
    # Convert SOC to percentage for y-axis
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:.0%}'))
    
    # Plot 2: Cumulative Profit
    axes[1].plot(profit_history, color=colors['success'], linewidth=2.5, label='Cumulative Profit', alpha=0.9)
    axes[1].fill_between(range(len(profit_history)), profit_history, alpha=0.3, color=colors['success'])
    axes[1].set_title('Cumulative Profit Over Time', fontsize=14, fontweight='bold', pad=15)
    axes[1].set_ylabel('Cumulative Profit (k$)', fontsize=12, fontweight='bold')
    
    # Format y-axis to show values in thousands
    axes[1].yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x/1000:.1f}'))
    axes[1].grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    axes[1].legend(frameon=True, fancybox=True, shadow=True, fontsize=10)
    axes[1].set_xticks(x_ticks)
    axes[1].set_xticklabels(x_tick_labels, rotation=45, ha='right', fontsize=9)
    
    # Plot 3: Actions
    action_colors = [colors['success'], colors['danger'], '#6c757d']
    action_names = ['Charge', 'Discharge', 'Idle']
    action_y_pos = [1, -1, 0]
    
    for i, action in enumerate(action_history):
        axes[2].scatter(i, action_y_pos[action], c=action_colors[action], 
                       s=15, alpha=0.8, edgecolors='white', linewidth=0.5)
    
    # Create custom legend
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=action_colors[i], 
                                 markersize=8, label=action_names[i], alpha=0.8) for i in range(3)]
    axes[2].legend(handles=legend_elements, frameon=True, fancybox=True, shadow=True, fontsize=10)
    
    axes[2].set_title('Battery Control Actions Over Time', fontsize=14, fontweight='bold', pad=15)
    axes[2].set_ylabel('Action Type', fontsize=12, fontweight='bold')
    axes[2].set_yticks([-1, 0, 1])
    axes[2].set_yticklabels(['Discharge', 'Idle', 'Charge'], fontsize=11)
    axes[2].grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    axes[2].set_xticks(x_ticks)
    axes[2].set_xticklabels(x_tick_labels, rotation=45, ha='right', fontsize=9)
    
    # Plot 4: Electricity Price
    axes[3].plot(price_history, color=colors['warning'], linewidth=2, label='Electricity Price', alpha=0.9)
    axes[3].fill_between(range(len(price_history)), price_history, alpha=0.3, color=colors['warning'])
    axes[3].set_title('Electricity Market Price Over Time', fontsize=14, fontweight='bold', pad=15)
    axes[3].set_ylabel('Price ($/kWh)', fontsize=12, fontweight='bold')
    axes[3].set_xlabel('Time (Days and Hours)', fontsize=12, fontweight='bold')
    axes[3].grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    axes[3].legend(frameon=True, fancybox=True, shadow=True, fontsize=10)
    axes[3].set_xticks(x_ticks)
    axes[3].set_xticklabels(x_tick_labels, rotation=45, ha='right', fontsize=9)
    
    # Add model info as subtitle
    fig.text(0.5, 0.94, f'Model: {model_name}', ha='center', fontsize=12, style='italic', color='gray')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    
    # Save plot to images folder with timestamp
    images_dir = f"images/test_all_models/{timestamp}"
    os.makedirs(images_dir, exist_ok=True)
    plot_file = f'{images_dir}/detailed_{model_type.lower()}_{model_name}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"    Detailed plot saved to: {plot_file}")
    plt.show()
    
    return plot_file

def plot_total_rewards_comparison(results, timestamp):
    """Plot total rewards comparison chart"""
    if not results:
        print("No results to plot")
        return
    
    model_types = [r['model_type'] for r in results]
    model_names = [os.path.basename(r['model_path']).replace('.pth', '') for r in results]
    rewards = [r['total_reward'] for r in results]
    
    # Publication colors
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    bar_colors = [colors[i % len(colors)] for i in range(len(results))]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    bars = ax.bar(range(len(results)), rewards, color=bar_colors, alpha=0.8, edgecolor='white', linewidth=1.5)
    ax.set_title('Total Reward Comparison by Model', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('Total Reward (k$)', fontsize=12, fontweight='bold')
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels([f"{mt}\n{mn[:15]}" for mt, mn in zip(model_types, model_names)], 
                        rotation=45, ha='right', fontsize=11, fontweight='bold')
    
    # Format y-axis to show values in thousands
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x/1000:.1f}'))
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # Add value labels on bars
    for bar, reward in zip(bars, rewards):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + max(rewards)*0.01,
                f'${reward/1000:.1f}k', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    images_dir = f"images/test_all_models/{timestamp}"
    os.makedirs(images_dir, exist_ok=True)
    plot_file = f'{images_dir}/total_rewards_comparison.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Total rewards comparison saved to: {plot_file}")
    plt.show()
    
    return plot_file

def plot_battery_cycles_comparison(results, timestamp):
    """Plot battery cycles comparison chart"""
    if not results:
        return
    
    model_types = [r['model_type'] for r in results]
    model_names = [os.path.basename(r['model_path']).replace('.pth', '') for r in results]
    cycles = [r['battery_cycles'] for r in results]
    
    # Publication colors
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    bar_colors = [colors[i % len(colors)] for i in range(len(results))]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    bars = ax.bar(range(len(results)), cycles, color=bar_colors, alpha=0.8, edgecolor='white', linewidth=1.5)
    ax.set_title('Battery Cycles Comparison by Model', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('Battery Cycles', fontsize=12, fontweight='bold')
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels([f"{mt}\n{mn[:15]}" for mt, mn in zip(model_types, model_names)], 
                        rotation=45, ha='right', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # Add value labels on bars
    for bar, cycle in zip(bars, cycles):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + max(cycles)*0.01,
                f'{cycle:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    images_dir = f"images/test_all_models/{timestamp}"
    plot_file = f'{images_dir}/battery_cycles_comparison.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Battery cycles comparison saved to: {plot_file}")
    plt.show()
    
    return plot_file

def plot_efficiency_comparison(results, timestamp):
    """Plot efficiency comparison chart"""
    if not results:
        return
    
    model_types = [r['model_type'] for r in results]
    model_names = [os.path.basename(r['model_path']).replace('.pth', '') for r in results]
    efficiency = [r['total_reward'] / max(r['battery_cycles'], 0.1) for r in results]
    
    # Publication colors
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    bar_colors = [colors[i % len(colors)] for i in range(len(results))]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    bars = ax.bar(range(len(results)), efficiency, color=bar_colors, alpha=0.8, edgecolor='white', linewidth=1.5)
    ax.set_title('Model Efficiency Comparison (k$/Cycle)', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('Efficiency (k$/Cycle)', fontsize=12, fontweight='bold')
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels([f"{mt}\n{mn[:15]}" for mt, mn in zip(model_types, model_names)], 
                        rotation=45, ha='right', fontsize=11, fontweight='bold')
    
    # Format y-axis to show values in thousands
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x/1000:.2f}'))
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # Add value labels on bars
    for bar, eff in zip(bars, efficiency):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + max(efficiency)*0.01,
                f'{eff/1000:.2f}k', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    images_dir = f"images/test_all_models/{timestamp}"
    plot_file = f'{images_dir}/efficiency_comparison.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Efficiency comparison saved to: {plot_file}")
    plt.show()
    
    return plot_file

def plot_action_distribution_comparison(results, timestamp):
    """Plot action distribution comparison chart"""
    if not results:
        return
    
    model_types = [r['model_type'] for r in results]
    model_names = [os.path.basename(r['model_path']).replace('.pth', '') for r in results]
    
    charge_pcts = [r['actions']['charge'] / max(r['steps'], 1) * 100 for r in results]
    discharge_pcts = [r['actions']['discharge'] / max(r['steps'], 1) * 100 for r in results]
    idle_pcts = [r['actions']['idle'] / max(r['steps'], 1) * 100 for r in results]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    width = 0.6
    x = np.arange(len(results))
    
    # Publication colors for actions
    action_colors = ['#2ca02c', '#d62728', '#6c757d']  # Green, Red, Gray
    
    p1 = ax.bar(x, charge_pcts, width, label='Charge', color=action_colors[0], alpha=0.8, edgecolor='white', linewidth=1)
    p2 = ax.bar(x, discharge_pcts, width, bottom=charge_pcts, label='Discharge', color=action_colors[1], alpha=0.8, edgecolor='white', linewidth=1)
    p3 = ax.bar(x, idle_pcts, width, bottom=np.array(charge_pcts) + np.array(discharge_pcts), 
                 label='Idle', color=action_colors[2], alpha=0.8, edgecolor='white', linewidth=1)
    
    ax.set_title('Action Distribution by Model (%)', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('Percentage of Actions (%)', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{mt}\n{mn[:15]}" for mt, mn in zip(model_types, model_names)], 
                        rotation=45, ha='right', fontsize=11, fontweight='bold')
    ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.set_ylim(0, 100)
    
    plt.tight_layout()
    
    images_dir = f"images/test_all_models/{timestamp}"
    plot_file = f'{images_dir}/action_distribution_comparison.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Action distribution comparison saved to: {plot_file}")
    plt.show()
    
    return plot_file

def plot_comparison_results(results, timestamp):
    """Plot all individual comparison charts"""
    if not results:
        print("No results to plot")
        return []
    
    print("Generating individual comparison charts...")
    plot_files = []
    
    plot_files.append(plot_total_rewards_comparison(results, timestamp))
    plot_files.append(plot_battery_cycles_comparison(results, timestamp))
    plot_files.append(plot_efficiency_comparison(results, timestamp))
    plot_files.append(plot_action_distribution_comparison(results, timestamp))
    
    return plot_files

def plot_cumulative_reward_comparison(results, timestamp):
    """Plot publication-quality cumulative reward comparison chart"""
    if not results:
        print("No results to plot")
        return
    
    # Filter results that have cumulative reward history
    results_with_history = [r for r in results if 'cumulative_reward_history' in r and r['cumulative_reward_history']]
    
    if not results_with_history:
        print("No results with cumulative reward history found")
        return
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # Publication color palette for different models
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    
    # Plot cumulative rewards for each model
    for idx, result in enumerate(results_with_history):
        model_name = f"{result['model_type']}"
        cumulative_rewards = result['cumulative_reward_history']
        
        # Create x-axis (time steps)
        time_steps = list(range(len(cumulative_rewards)))
        
        # Plot the line with enhanced styling
        color = colors[idx % len(colors)]
        ax.plot(time_steps, cumulative_rewards, 
               label=model_name, 
               color=color, 
               linewidth=3,
               alpha=0.9,
               marker='o',
               markersize=1.5,
               markevery=max(1, len(cumulative_rewards)//50))  # Show markers sparsely
        
        # Add final value annotation with better formatting
        if cumulative_rewards:
            final_reward = cumulative_rewards[-1]
            ax.annotate(f'${final_reward/1000:.1f}k', 
                       xy=(len(cumulative_rewards)-1, final_reward),
                       xytext=(15, 0), 
                       textcoords='offset points',
                       ha='left', 
                       va='center',
                       fontsize=11,
                       color=color,
                       fontweight='bold',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8, edgecolor=color))
    
    # Customize the plot with publication quality styling
    ax.set_title('Cumulative Profit Performance Comparison (Round 3) July 2024 - June 2025', fontsize=26, fontweight='bold', pad=40)
    ax.set_xlabel('Time Steps (5-minute intervals)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Cumulative Reward (k$)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.legend(loc='upper left', frameon=True, fancybox=True, shadow=True, fontsize=12, 
              facecolor='white', framealpha=0.9)
    
    # Format y-axis to show values in thousands
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x/1000:.1f}'))
    
    # Style the axes
    ax.tick_params(axis='both', which='major', labelsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.5)
    ax.spines['bottom'].set_linewidth(0.5)
    
    # Add some padding to the right for annotations
    ax.margins(x=0.05)
    
    # # Add subtitle with test information - positioned properly to avoid overlap
    # if results_with_history:
    #     max_steps = max(len(r['cumulative_reward_history']) for r in results_with_history)
    #     subtitle = f'Battery Energy Arbitrage Performance over {max_steps:,} time steps'
    #     fig.text(0.5, 0.90, subtitle, ha='center', fontsize=13, style='italic', color='#555555')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.88])
    
    # Save plot to images folder with timestamp
    images_dir = f"images/test_all_models/{timestamp}"
    os.makedirs(images_dir, exist_ok=True)
    plot_file = f'{images_dir}/cumulative_reward_comparison.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Cumulative reward comparison plot saved to: {plot_file}")
    plt.show()
    
    return plot_file

def test_models_by_month(args, timestamp):
    """Test models for each month separately for monthly comparison"""
    monthly_results = {}
    
    for month in args.test_months:
        print(f"\n{'-'*60}")
        print(f"TESTING MONTH: {month}")
        print(f"{'-'*60}")
        
        # Create environment for this month only
        test_data_path = f"aemo/qld/PRICE_AND_DEMAND_{month}_QLD1.csv"
        if not os.path.exists(test_data_path):
            print(f"Warning: Data file not found: {test_data_path}")
            continue
            
        env = BatteryEnvironment(
            data_paths=[test_data_path],
            is_training=False,
            battery_capacity=args.battery_capacity,
            inverter_power=args.inverter_power
        )
        
        month_results = []
        
        # Test each model type for this month
        for model_type in args.models:
            if model_type.lower() == 'rule-based':
                result = test_rule_based_model(env, args.test_steps, False, timestamp)
                if result:
                    result['month'] = month
                    month_results.append(result)
                continue
            
            # Get model path using the new helper function
            model_path = get_model_path(model_type, args)
            
            # Select appropriate test function
            if model_type.lower() == 'dqfsd':
                test_func = test_dqfsd_model
            elif model_type.lower() == 'dqn':
                test_func = test_dqn_model
            elif model_type.lower() == 'ppo':
                test_func = test_ppo_model
            elif model_type.lower() == 'a3c':
                test_func = test_a3c_model
            else:
                print(f"Unknown model type: {model_type}")
                continue
            
            # Test the model if it exists
            if os.path.exists(model_path):
                result = test_func(model_path, env, args.test_steps, False, timestamp)
                if result:
                    result['month'] = month
                    month_results.append(result)
            else:
                print(f"Warning: Model not found: {model_path}")
        
        monthly_results[month] = month_results
    
    return monthly_results

def plot_monthly_rewards_comparison(monthly_results, timestamp):
    """Plot monthly rewards comparison chart"""
    if not monthly_results:
        return
    
    months = list(monthly_results.keys())
    model_data = {}
    
    # Organize data by model type
    for month, results in monthly_results.items():
        for result in results:
            model_key = result['model_type']
            if model_key not in model_data:
                model_data[model_key] = {'months': [], 'rewards': [], 'model_type': result['model_type']}
            model_data[model_key]['months'].append(month)
            model_data[model_key]['rewards'].append(result['total_reward'])
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Publication colors for different model types
    colors = {'Rule-Based': '#1f77b4', 'DQfSD': '#ff7f0e', 'DQN': '#2ca02c', 
              'PPO': '#d62728', 'A3C': '#9467bd'}
    
    x_pos = np.arange(len(months))
    bar_width = 0.15
    model_count = 0
    
    for model_key, data in model_data.items():
        model_type = data['model_type']
        color = colors.get(model_type, '#8c564b')
        
        # Ensure we have data for all months (fill missing with 0)
        rewards = []
        for month in months:
            if month in data['months']:
                idx = data['months'].index(month)
                rewards.append(data['rewards'][idx])
            else:
                rewards.append(0)
        
        bars = ax.bar(x_pos + model_count * bar_width, rewards, bar_width, 
                      label=model_key, color=color, alpha=0.8, edgecolor='white', linewidth=1)
        
        # Add value labels on bars
        for bar, reward in zip(bars, rewards):
            if reward > 0:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + max(rewards)*0.01,
                        f'${reward/1000:.1f}k', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        model_count += 1
    
    ax.set_title('Monthly Reward Comparison by Model', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('Total Reward (k$)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Month', fontsize=12, fontweight='bold')
    ax.set_xticks(x_pos + bar_width * (model_count - 1) / 2)
    ax.set_xticklabels(months, rotation=45, ha='right', fontsize=11)
    ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # Format y-axis to show values in thousands
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x/1000:.1f}'))
    
    plt.tight_layout()
    
    images_dir = f"images/test_all_models/{timestamp}"
    os.makedirs(images_dir, exist_ok=True)
    plot_file = f'{images_dir}/monthly_rewards_comparison.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Monthly rewards comparison saved to: {plot_file}")
    plt.show()
    
    return plot_file

def plot_monthly_cycles_comparison(monthly_results, timestamp):
    """Plot monthly battery cycles comparison chart"""
    if not monthly_results:
        return
    
    months = list(monthly_results.keys())
    model_data = {}
    
    # Organize data by model type
    for month, results in monthly_results.items():
        for result in results:
            model_key = result['model_type']
            if model_key not in model_data:
                model_data[model_key] = {'months': [], 'cycles': [], 'model_type': result['model_type']}
            model_data[model_key]['months'].append(month)
            model_data[model_key]['cycles'].append(result['battery_cycles'])
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Publication colors for different model types
    colors = {'Rule-Based': '#1f77b4', 'DQfSD': '#ff7f0e', 'DQN': '#2ca02c', 
              'PPO': '#d62728', 'A3C': '#9467bd'}
    
    x_pos = np.arange(len(months))
    bar_width = 0.15
    model_count = 0
    
    for model_key, data in model_data.items():
        model_type = data['model_type']
        color = colors.get(model_type, '#8c564b')
        
        # Ensure we have data for all months (fill missing with 0)
        cycles = []
        for month in months:
            if month in data['months']:
                idx = data['months'].index(month)
                cycles.append(data['cycles'][idx])
            else:
                cycles.append(0)
        
        bars = ax.bar(x_pos + model_count * bar_width, cycles, bar_width, 
                      label=model_key, color=color, alpha=0.8, edgecolor='white', linewidth=1)
        
        # Add value labels on bars
        for bar, cycle in zip(bars, cycles):
            if cycle > 0:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + max(cycles)*0.01,
                        f'{cycle:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        model_count += 1
    
    ax.set_title('Monthly Battery Cycles Comparison by Model', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('Battery Cycles', fontsize=12, fontweight='bold')
    ax.set_xlabel('Month', fontsize=12, fontweight='bold')
    ax.set_xticks(x_pos + bar_width * (model_count - 1) / 2)
    ax.set_xticklabels(months, rotation=45, ha='right', fontsize=11)
    ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    
    images_dir = f"images/test_all_models/{timestamp}"
    plot_file = f'{images_dir}/monthly_cycles_comparison.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"Monthly cycles comparison saved to: {plot_file}")
    plt.show()
    
    return plot_file

def plot_monthly_comparison(monthly_results, timestamp):
    """Plot all monthly comparison charts separately"""
    if not monthly_results:
        print("No monthly results to plot")
        return []
    
    print("Generating individual monthly comparison charts...")
    plot_files = []
    
    plot_files.append(plot_monthly_rewards_comparison(monthly_results, timestamp))
    plot_files.append(plot_monthly_cycles_comparison(monthly_results, timestamp))
    
    return plot_files

def print_results_table(results):
    """Print results in a formatted table"""
    if not results:
        print("No results to display")
        return
    
    print("\n" + "="*120)
    print("MODEL COMPARISON RESULTS")
    print("="*120)
    
    # Table header
    print(f"{'Model Type':<12} {'Model Name':<25} {'Reward':<10} {'Cycles':<8} {'Efficiency':<12} {'Charge%':<8} {'Discharge%':<10} {'Idle%':<6}")
    print("-"*120)
    
    # Table rows
    for result in results:
        model_type = result['model_type']
        model_name = os.path.basename(result['model_path']).replace('.pth', '')[:24]
        reward = result['total_reward']
        cycles = result['battery_cycles']
        efficiency = reward / max(cycles, 0.1)
        
        steps = max(result['steps'], 1)  # Avoid division by zero
        charge_pct = result['actions']['charge'] / steps * 100
        discharge_pct = result['actions']['discharge'] / steps * 100
        idle_pct = result['actions']['idle'] / steps * 100
        
        print(f"{model_type:<12} {model_name:<25} {reward:>8.2f}$ {cycles:>6.1f} {efficiency:>10.2f}$/c {charge_pct:>6.1f}% {discharge_pct:>8.1f}% {idle_pct:>4.1f}%")
    
    print("="*120)

def save_chart_data_and_parameters(results, args, timestamp):
    """Save all chart data and script parameters to JSON file"""
    import json
    
    # Create directory for chart data
    chart_data_dir = "Results/test_all_models"
    os.makedirs(chart_data_dir, exist_ok=True)
    
    # Prepare comprehensive data structure
    chart_data = {
        "metadata": {
            "timestamp": timestamp,
            "generation_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "script_version": "test_all_models.py",
            "description": "Comprehensive model testing data including all chart data and parameters"
        },
        "script_parameters": {
            "test_months": args.test_months,
            "test_steps": args.test_steps,
            "battery_capacity": args.battery_capacity,
            "inverter_power": args.inverter_power,
            "efficiency": args.efficiency,
            "models": args.models,
            "detailed_plots": args.detailed_plots,
            "monthly_comparison": args.monthly_comparison,
            "continuous_testing": args.continuous_testing
        },
        "model_results": {},
        "chart_data": {
            "comparison_charts": {},
            "cumulative_reward_data": {},
            "detailed_plots_data": {}
        },
        "summary_statistics": {}
    }
    
    # Process each model's results
    for result in results:
        model_key = f"{result['model_type']}"
        model_name = os.path.basename(result['model_path']).replace('.pth', '') if result['model_path'] != 'statistical_policy' else 'statistical_policy'
        
        # Store complete model results
        chart_data["model_results"][model_key] = {
            "model_info": {
                "model_type": result['model_type'],
                "model_path": result['model_path'],
                "model_name": model_name
            },
            "performance_metrics": {
                "total_reward": result['total_reward'],
                "steps": result['steps'],
                "final_soc": result['final_soc'],
                "battery_cycles": result['battery_cycles'],
                "efficiency": result['total_reward'] / max(result['battery_cycles'], 0.1)
            },
            "action_distribution": result['actions'],
            "time_series_data": {
                "cumulative_reward_history": result.get('cumulative_reward_history', []),
                "soc_history": result.get('soc_history', []),
                "profit_history": result.get('profit_history', []),
                "action_history": result.get('action_history', []),
                "price_history": result.get('price_history', [])
            }
        }
    
    # Prepare comparison chart data
    model_types = [r['model_type'] for r in results]
    model_names = [os.path.basename(r['model_path']).replace('.pth', '') for r in results]
    
    chart_data["chart_data"]["comparison_charts"] = {
        "total_rewards": {
            "model_types": model_types,
            "model_names": model_names,
            "values": [r['total_reward'] for r in results]
        },
        "battery_cycles": {
            "model_types": model_types,
            "model_names": model_names,
            "values": [r['battery_cycles'] for r in results]
        },
        "efficiency": {
            "model_types": model_types,
            "model_names": model_names,
            "values": [r['total_reward'] / max(r['battery_cycles'], 0.1) for r in results]
        },
        "action_distribution": {
            "model_types": model_types,
            "model_names": model_names,
            "charge_percentages": [r['actions']['charge'] / max(r['steps'], 1) * 100 for r in results],
            "discharge_percentages": [r['actions']['discharge'] / max(r['steps'], 1) * 100 for r in results],
            "idle_percentages": [r['actions']['idle'] / max(r['steps'], 1) * 100 for r in results]
        }
    }
    
    # Prepare cumulative reward chart data
    cumulative_data = {}
    for result in results:
        if 'cumulative_reward_history' in result and result['cumulative_reward_history']:
            model_key = result['model_type']
            cumulative_data[model_key] = {
                "time_steps": list(range(len(result['cumulative_reward_history']))),
                "cumulative_rewards": result['cumulative_reward_history'],
                "final_reward": result['cumulative_reward_history'][-1] if result['cumulative_reward_history'] else 0
            }
    
    chart_data["chart_data"]["cumulative_reward_data"] = cumulative_data
    
    # Calculate summary statistics
    if results:
        chart_data["summary_statistics"] = {
            "total_models_tested": len(results),
            "best_performing_model": {
                "model_type": max(results, key=lambda x: x['total_reward'])['model_type'],
                "total_reward": max(r['total_reward'] for r in results)
            },
            "average_reward": sum(r['total_reward'] for r in results) / len(results),
            "total_test_steps": max(r['steps'] for r in results) if results else 0,
            "reward_range": {
                "min": min(r['total_reward'] for r in results),
                "max": max(r['total_reward'] for r in results)
            },
            "efficiency_range": {
                "min": min(r['total_reward'] / max(r['battery_cycles'], 0.1) for r in results),
                "max": max(r['total_reward'] / max(r['battery_cycles'], 0.1) for r in results)
            }
        }
    
    # Save to JSON file
    json_file = f"{chart_data_dir}/charts_{timestamp}.json"
    
    # Custom JSON encoder to handle numpy types
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if hasattr(obj, 'tolist'):
                return obj.tolist()
            elif hasattr(obj, 'item'):
                return obj.item()
            return super().default(obj)
    
    try:
        with open(json_file, 'w') as f:
            json.dump(chart_data, f, indent=2, cls=NumpyEncoder)
        print(f"\n📊 Chart data and parameters saved to: {json_file}")
        
        # Print summary of saved data
        print(f"   • {len(chart_data['model_results'])} model results")
        print(f"   • Script parameters and configuration")
        print(f"   • Complete time series data for all charts")
        print(f"   • Summary statistics and metadata")
        
    except Exception as e:
        print(f"❌ Error saving chart data: {e}")
        import traceback
        traceback.print_exc()

def save_monthly_chart_data_and_parameters(monthly_results, args, timestamp):
    """Save monthly comparison chart data and script parameters to JSON file"""
    import json
    
    # Create directory for chart data
    chart_data_dir = "Results/test_all_models"
    os.makedirs(chart_data_dir, exist_ok=True)
    
    # Prepare comprehensive monthly data structure
    monthly_chart_data = {
        "metadata": {
            "timestamp": timestamp,
            "generation_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "script_version": "test_all_models.py",
            "description": "Monthly comparison model testing data including all chart data and parameters",
            "comparison_type": "monthly"
        },
        "script_parameters": {
            "test_months": args.test_months,
            "test_steps": args.test_steps,
            "battery_capacity": args.battery_capacity,
            "inverter_power": args.inverter_power,
            "efficiency": args.efficiency,
            "models": args.models,
            "detailed_plots": args.detailed_plots,
            "monthly_comparison": args.monthly_comparison,
            "continuous_testing": args.continuous_testing
        },
        "monthly_results": {},
        "chart_data": {
            "monthly_rewards": {},
            "monthly_cycles": {},
            "aggregated_data": {}
        },
        "summary_statistics": {}
    }
    
    # Process monthly results
    all_months = list(monthly_results.keys())
    model_data = {}
    
    # Organize data by model type across months
    for month, results in monthly_results.items():
        monthly_chart_data["monthly_results"][month] = {}
        
        for result in results:
            model_key = result['model_type']
            model_name = os.path.basename(result['model_path']).replace('.pth', '') if result['model_path'] != 'statistical_policy' else 'statistical_policy'
            
            # Store monthly result
            monthly_chart_data["monthly_results"][month][model_key] = {
                "model_info": {
                    "model_type": result['model_type'],
                    "model_path": result['model_path'],
                    "model_name": model_name
                },
                "performance_metrics": {
                    "total_reward": result['total_reward'],
                    "steps": result['steps'],
                    "final_soc": result['final_soc'],
                    "battery_cycles": result['battery_cycles'],
                    "efficiency": result['total_reward'] / max(result['battery_cycles'], 0.1)
                },
                "action_distribution": result['actions'],
                "time_series_data": {
                    "cumulative_reward_history": result.get('cumulative_reward_history', []),
                    "soc_history": result.get('soc_history', []),
                    "profit_history": result.get('profit_history', []),
                    "action_history": result.get('action_history', []),
                    "price_history": result.get('price_history', [])
                }
            }
            
            # Aggregate data by model type
            if model_key not in model_data:
                model_data[model_key] = {
                    'months': [], 'rewards': [], 'cycles': [], 'model_type': result['model_type']
                }
            model_data[model_key]['months'].append(month)
            model_data[model_key]['rewards'].append(result['total_reward'])
            model_data[model_key]['cycles'].append(result['battery_cycles'])
    
    # Prepare chart data for monthly rewards
    monthly_reward_data = {}
    monthly_cycle_data = {}
    
    for model_key, data in model_data.items():
        # Ensure we have data for all months (fill missing with 0)
        rewards = []
        cycles = []
        for month in all_months:
            if month in data['months']:
                idx = data['months'].index(month)
                rewards.append(data['rewards'][idx])
                cycles.append(data['cycles'][idx])
            else:
                rewards.append(0)
                cycles.append(0)
        
        monthly_reward_data[model_key] = {
            "months": all_months,
            "rewards": rewards,
            "model_type": data['model_type']
        }
        
        monthly_cycle_data[model_key] = {
            "months": all_months,
            "cycles": cycles,
            "model_type": data['model_type']
        }
    
    monthly_chart_data["chart_data"]["monthly_rewards"] = monthly_reward_data
    monthly_chart_data["chart_data"]["monthly_cycles"] = monthly_cycle_data
    
    # Calculate aggregated statistics
    if model_data:
        aggregated_stats = {}
        for model_key, data in model_data.items():
            aggregated_stats[model_key] = {
                "total_reward": sum(data['rewards']),
                "average_monthly_reward": sum(data['rewards']) / len(data['rewards']) if data['rewards'] else 0,
                "total_cycles": sum(data['cycles']),
                "average_monthly_cycles": sum(data['cycles']) / len(data['cycles']) if data['cycles'] else 0,
                "months_tested": len(data['months']),
                "consistency": {
                    "reward_std": float(np.std(data['rewards'])) if len(data['rewards']) > 1 else 0,
                    "cycle_std": float(np.std(data['cycles'])) if len(data['cycles']) > 1 else 0
                }
            }
        
        monthly_chart_data["chart_data"]["aggregated_data"] = aggregated_stats
        
        # Overall summary statistics
        all_rewards = [reward for data in model_data.values() for reward in data['rewards']]
        all_cycles = [cycle for data in model_data.values() for cycle in data['cycles']]
        
        monthly_chart_data["summary_statistics"] = {
            "total_models_tested": len(model_data),
            "months_analyzed": all_months,
            "total_test_instances": len(all_rewards),
            "best_monthly_performance": {
                "reward": max(all_rewards) if all_rewards else 0,
                "model_with_best_reward": max(model_data.keys(), key=lambda k: max(model_data[k]['rewards'])) if model_data else None
            },
            "average_monthly_reward": sum(all_rewards) / len(all_rewards) if all_rewards else 0,
            "reward_range": {
                "min": min(all_rewards) if all_rewards else 0,
                "max": max(all_rewards) if all_rewards else 0
            },
            "cycle_range": {
                "min": min(all_cycles) if all_cycles else 0,
                "max": max(all_cycles) if all_cycles else 0
            }
        }
    
    # Save to JSON file
    json_file = f"{chart_data_dir}/monthly_charts_{timestamp}.json"
    
    # Custom JSON encoder to handle numpy types
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if hasattr(obj, 'tolist'):
                return obj.tolist()
            elif hasattr(obj, 'item'):
                return obj.item()
            return super().default(obj)
    
    try:
        with open(json_file, 'w') as f:
            json.dump(monthly_chart_data, f, indent=2, cls=NumpyEncoder)
        print(f"\n📊 Monthly chart data and parameters saved to: {json_file}")
        
        # Print summary of saved data
        print(f"   • {len(monthly_chart_data['monthly_results'])} months analyzed")
        print(f"   • {len(model_data)} model types tested")
        print(f"   • Script parameters and configuration")
        print(f"   • Complete monthly comparison data for all charts")
        print(f"   • Aggregated statistics and metadata")
        
    except Exception as e:
        print(f"❌ Error saving monthly chart data: {e}")
        import traceback
        traceback.print_exc()

def main():
    parser = argparse.ArgumentParser(description='Test all model types with similar settings')
    parser.add_argument('--test-months', nargs='+', default=['202501'], 
                       help='Test data months (e.g., 202501 202502)')
    parser.add_argument('--test-steps', type=int, default=500, 
                       help='Maximum test steps per model (0 = test all data)')
    parser.add_argument('--battery-capacity', type=float, default=15, 
                       help='Battery capacity in kWh')
    parser.add_argument('--inverter-power', type=float, default=5.0, 
                       help='Inverter power in kW')
    parser.add_argument('--efficiency', type=float, default=0.85, 
                       help='Battery round-trip efficiency')
    parser.add_argument('--models', nargs='+', default=['rule-based', 'dqfsd', 'dqn', 'ppo', 'a3c'], 
                       help='Model types to test (rule-based, dqfsd, dqn, ppo, a3c)')
    parser.add_argument('--detailed-plots', action='store_true', 
                       help='Generate detailed daily charts for each model')
    parser.add_argument('--monthly-comparison', action='store_true', 
                       help='Generate monthly reward comparison chart')
    parser.add_argument('--continuous-testing', action='store_true', 
                       help='Use continuous testing mode (no environment reset between months)')
    parser.add_argument('--model-dir', type=str, default='Models/comparison', 
                       help='Base directory for model files (default: Models/comparison)')
    parser.add_argument('--dqfsd-model', type=str, 
                       help='Custom path to DQfSD model file (overrides --model-dir)')
    parser.add_argument('--dqn-model', type=str, 
                       help='Custom path to DQN model file (overrides --model-dir)')
    parser.add_argument('--ppo-model', type=str, 
                       help='Custom path to PPO model file (overrides --model-dir)')
    parser.add_argument('--a3c-model', type=str, 
                       help='Custom path to A3C model file (overrides --model-dir)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("COMPREHENSIVE MODEL TESTING")
    print("="*80)
    print(f"Test months: {args.test_months}")
    print(f"Test steps: {args.test_steps}")
    print(f"Battery: {args.battery_capacity} kWh, {args.inverter_power} kW")
    print(f"Efficiency: {args.efficiency*100}%")
    print(f"Model types: {args.models}")
    
    # Load test data
    test_data_paths = [f"aemo/qld/PRICE_AND_DEMAND_{month}_QLD1.csv" for month in args.test_months]
    
    # Initialize environment
    env = BatteryEnvironment(
        data_paths=test_data_paths,
        is_training=False,
        battery_capacity=args.battery_capacity,
        inverter_power=args.inverter_power
    )
    
    # Find and test all models - use monthly approach for consistency
    all_results = []
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    # Choose testing approach based on arguments
    if len(args.test_months) > 1 and not args.continuous_testing:
        print(f"\nUsing monthly testing approach for {len(args.test_months)} months (environment resets between months)")
        monthly_results = test_models_by_month(args, timestamp)
        
        # Aggregate monthly results into overall results
        model_aggregates = {}
        for month_results in monthly_results.values():
            for result in month_results:
                model_key = f"{result['model_type']}_{result['model_path']}"
                if model_key not in model_aggregates:
                    model_aggregates[model_key] = {
                        'model_type': result['model_type'],
                        'model_path': result['model_path'],
                        'total_reward': 0,
                        'steps': 0,
                        'actions': {'charge': 0, 'discharge': 0, 'idle': 0},
                        'final_soc': result['final_soc'],
                        'battery_cycles': 0
                    }
                
                # Accumulate values
                agg = model_aggregates[model_key]
                agg['total_reward'] += result['total_reward']
                agg['steps'] += result['steps']
                agg['battery_cycles'] += result['battery_cycles']
                agg['final_soc'] = result['final_soc']  # Use final SOC from last month
                for action in agg['actions']:
                    agg['actions'][action] += result['actions'][action]
        
        all_results = list(model_aggregates.values())
        
        # Print aggregated results
        for result in all_results:
            print(f"  {result['model_type']} - {os.path.basename(result['model_path'])}: {result['total_reward']:.2f}$ reward, {result['battery_cycles']:.1f} cycles")
    
    else:
        # Single month or continuous testing - use original concatenated approach
        if args.continuous_testing and len(args.test_months) > 1:
            print(f"\nUsing continuous testing approach for {len(args.test_months)} months (no environment reset)")
        else:
            print(f"\nUsing single month testing approach")
        
        # Load test data
        test_data_paths = [f"aemo/qld/PRICE_AND_DEMAND_{month}_QLD1.csv" for month in args.test_months]
        
        # Initialize environment
        env = BatteryEnvironment(
            data_paths=test_data_paths,
            is_training=False,
            battery_capacity=args.battery_capacity,
            inverter_power=args.inverter_power
        )
        
        # Test each model type
        for model_type in args.models:
            print(f"\n{'-'*60}")
            print(f"TESTING {model_type.upper()} MODELS")
            print(f"{'-'*60}")
            
            # Handle rule-based model specially
            if model_type.lower() == 'rule-based':
                result = test_rule_based_model(env, args.test_steps, args.detailed_plots, timestamp)
                if result:
                    all_results.append(result)
                    print(f"  Result: {result['total_reward']:.2f}$ reward, {result['battery_cycles']:.1f} cycles")
                continue
            
            # Get model path using the new helper function
            model_path = get_model_path(model_type, args)
            
            # Select appropriate test function
            if model_type.lower() == 'dqfsd':
                test_func = test_dqfsd_model
            elif model_type.lower() == 'dqn':
                test_func = test_dqn_model
            elif model_type.lower() == 'ppo':
                test_func = test_ppo_model
            elif model_type.lower() == 'a3c':
                test_func = test_a3c_model
            else:
                print(f"Unknown model type: {model_type}")
                continue
            
            # Test the model if it exists
            if os.path.exists(model_path):
                result = test_func(model_path, env, args.test_steps, args.detailed_plots, timestamp)
                if result:
                    all_results.append(result)
                    print(f"  Result: {result['total_reward']:.2f}$ reward, {result['battery_cycles']:.1f} cycles")
            else:
                print(f"Warning: Model not found: {model_path}")
    
    # Handle monthly comparison if requested
    if args.monthly_comparison and len(args.test_months) > 1:
        print(f"\n{'='*80}")
        print("MONTHLY COMPARISON MODE")
        print(f"{'='*80}")
        
        monthly_results = test_models_by_month(args, timestamp)
        if monthly_results:
            plot_monthly_comparison(monthly_results, timestamp)
            
            # Save comprehensive monthly chart data and parameters
            save_monthly_chart_data_and_parameters(monthly_results, args, timestamp)
    
    # Display regular results
    if all_results:
        print_results_table(all_results)
        plot_comparison_results(all_results, timestamp)
        plot_cumulative_reward_comparison(all_results, timestamp)
        
        # Save comprehensive chart data and parameters
        save_chart_data_and_parameters(all_results, args, timestamp)
        
        # Find best performing model
        best_model = max(all_results, key=lambda x: x['total_reward'])
        print(f"\n🏆 BEST PERFORMING MODEL:")
        print(f"   {best_model['model_type']}: {os.path.basename(best_model['model_path'])}")
        print(f"   Reward: ${best_model['total_reward']:.2f}")
        print(f"   Efficiency: ${best_model['total_reward']/max(best_model['battery_cycles'], 0.1):.2f}/cycle")
        
    else:
        print("❌ No models tested successfully!")

if __name__ == "__main__":
    main()