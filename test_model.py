"""
Simple testing script for trained DQfSD models
Quick performance validation with basic metrics and visualization
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import time

sys.path.append('.')

from dqfsd_battery_scheduler import (
    DQfSDAgent, BatteryEnvironment, 
    DEMO_DATA_PATH, TRAINING_DATA_PATHS, 
    DEFAULT_BATTERY_CAPACITY, DEFAULT_INVERTER_POWER
)

# Import comparison agents
try:
    from comparison.dqn_agent import DQNAgent
    from comparison.ppo_agent import PPOAgent
    from comparison.a3c_agent import A3CAgent
    COMPARISON_AGENTS_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Comparison agents not available: {e}")
    COMPARISON_AGENTS_AVAILABLE = False

def create_agent(model_type, state_size=3, action_size=3):
    """Create agent based on model type"""
    model_type = model_type.lower()
    
    if model_type == 'dqfsd':
        return DQfSDAgent(state_size=state_size, action_size=action_size)
    elif model_type == 'dqn':
        if not COMPARISON_AGENTS_AVAILABLE:
            raise ImportError("DQN agent not available. Comparison agents not imported.")
        return DQNAgent(state_size=state_size, action_size=action_size)
    elif model_type == 'ppo':
        if not COMPARISON_AGENTS_AVAILABLE:
            raise ImportError("PPO agent not available. Comparison agents not imported.")
        return PPOAgent(state_size=state_size, action_size=action_size)
    elif model_type == 'a3c':
        if not COMPARISON_AGENTS_AVAILABLE:
            raise ImportError("A3C agent not available. Comparison agents not imported.")
        return A3CAgent(state_size=state_size, action_size=action_size)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Supported types: dqfsd, dqn, ppo, a3c")

def detect_model_type(model_path):
    """Auto-detect model type from file path or name"""
    if not model_path:
        return None
    
    model_path_lower = model_path.lower()
    
    # Check filename patterns
    if 'dqn_model' in model_path_lower or 'dqn.pth' in model_path_lower:
        return 'dqn'
    elif 'ppo_model' in model_path_lower or 'ppo.pth' in model_path_lower:
        return 'ppo'
    elif 'a3c_model' in model_path_lower or 'a3c.pth' in model_path_lower:
        return 'a3c'
    elif 'dqfsd' in model_path_lower:
        return 'dqfsd'
    
    # Check directory patterns
    if '/dqfsd/' in model_path_lower or 'Models/dqfsd' in model_path:
        return 'dqfsd'
    elif '/comparison/' in model_path_lower:
        # For comparison models, try to detect from filename
        if 'dqn' in os.path.basename(model_path_lower):
            return 'dqn'
        elif 'ppo' in os.path.basename(model_path_lower):
            return 'ppo'
        elif 'a3c' in os.path.basename(model_path_lower):
            return 'a3c'
        elif 'dqfsd' in os.path.basename(model_path_lower):
            return 'dqfsd'
    
    # Default fallback
    return None

def test_model(model_path, test_steps=500, battery_capacity=None, inverter_power=None, test_data=None, soc_min=None, soc_max=None, efficiency=None, day_range=None, model_type=None):
    """Test a trained RL model with basic metrics"""
    
    # Auto-detect model type if not specified
    if model_type is None:
        model_type = detect_model_type(model_path)
        if model_type is None:
            model_type = 'dqfsd'  # Default fallback
            print("⚠️  Could not auto-detect model type, defaulting to DQfSD")
        else:
            print(f"🔍 Auto-detected model type: {model_type.upper()}")
    else:
        model_type = model_type.lower()
    
    print("=" * 50)
    print(f"{model_type.upper()} Model Test")
    print("=" * 50)
    
    # Check model exists
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return None
    
    print(f"Model: {os.path.basename(model_path)}")
    if test_steps is None:
        print("Test steps: Until end of data")
    else:
        print(f"Test steps: {test_steps}")
    
    # Battery configuration
    battery_capacity = battery_capacity or DEFAULT_BATTERY_CAPACITY
    inverter_power = inverter_power or DEFAULT_INVERTER_POWER
    print(f"Battery: {battery_capacity} kWh, {inverter_power} kW")
    
    # Round-trip efficiency
    if efficiency is not None:
        if efficiency <= 0 or efficiency > 1:
            print("❌ Efficiency must be between 0 and 1")
            return None
        print(f"Round-trip efficiency: {efficiency*100:.1f}%")
    
    # SOC limits
    if soc_min is not None or soc_max is not None:
        soc_min = soc_min if soc_min is not None else 0.1
        soc_max = soc_max if soc_max is not None else 0.9
        print(f"SOC limits: {soc_min*100:.0f}% - {soc_max*100:.0f}%")
        
        # Validate SOC limits
        if soc_min >= soc_max:
            print("❌ SOC min must be less than SOC max")
            return None
        if soc_min < 0 or soc_max > 1:
            print("❌ SOC limits must be between 0 and 1")
            return None
    
    # Determine test data
    if test_data:
        # Use specified test data files
        if isinstance(test_data, str):
            test_data = [test_data]
        
        # Validate specified files exist
        valid_files = []
        for file_path in test_data:
            if os.path.exists(file_path):
                valid_files.append(file_path)
                print(f"✓ Test data: {file_path}")
            else:
                print(f"❌ Test data not found: {file_path}")
        
        if not valid_files:
            print("❌ No valid test data files specified")
            return None
            
        test_files = valid_files
        
    else:
        # Auto-select available data
        available_data = [path for path in TRAINING_DATA_PATHS if os.path.exists(path)]
        if not available_data:
            if os.path.exists(DEMO_DATA_PATH):
                available_data = [DEMO_DATA_PATH]
                print("Using demo data for testing")
            else:
                print("❌ No data available for testing")
                return None
        else:
            print(f"Auto-selected: {len(available_data)} available data files")
        
        test_files = available_data[:2]  # Use first 2 files for speed
        
    print(f"Testing with {len(test_files)} data files")
    
    # Create environment
    print("\n--- Environment Setup ---")
    env = BatteryEnvironment(test_files,
                           battery_capacity=battery_capacity,
                           inverter_power=inverter_power)
    
    # Apply custom parameters if specified
    import dqfsd_battery_scheduler as dqs
    
    if soc_min is not None or soc_max is not None:
        if soc_min is not None:
            dqs.SOC_MIN = soc_min
        if soc_max is not None:
            dqs.SOC_MAX = soc_max
            
        print(f"Applied SOC limits: {dqs.SOC_MIN*100:.0f}% - {dqs.SOC_MAX*100:.0f}%")
    
    if efficiency is not None:
        dqs.EFFICIENCY = efficiency
        print(f"Applied efficiency: {dqs.EFFICIENCY*100:.1f}%")
    
    # Load agent
    print("\n--- Loading Agent ---")
    try:
        agent = create_agent(model_type, state_size=3, action_size=3)
        print(f"✓ Created {model_type.upper()} agent")
    except Exception as e:
        print(f"❌ Failed to create agent: {e}")
        return None
    
    try:
        agent.load(model_path)
        print("✓ Agent loaded successfully")
        
        # Show agent-specific info
        if hasattr(agent, 'epsilon'):
            print(f"  Epsilon: {agent.epsilon:.4f}")
        if hasattr(agent, 'is_pretrained'):
            print(f"  Pre-trained: {agent.is_pretrained}")
        if model_type == 'dqfsd' and hasattr(agent, 'memory') and hasattr(agent.memory, 'demo_count'):
            print(f"  Demonstrations: {agent.memory.demo_count}")
            
    except Exception as e:
        print(f"❌ Failed to load agent: {e}")
        return None
    
    # Run test
    if test_steps is None:
        print(f"\n--- Testing (until end of data) ---")
    else:
        print(f"\n--- Testing ({test_steps} steps) ---")
    start_time = time.time()
    
    state = env.reset()
    total_reward = 0
    step_count = 0
    
    # Data tracking
    rewards = []
    soc_values = [env.soc]
    profits = [0.0]
    actions = []
    prices = []
    
    done = False
    while not done and (test_steps is None or step_count < test_steps):
        # Agent selects action (handle different return types)
        action_result = agent.select_action(state, evaluate=True)
        
        # Some agents return tuples (action, log_prob, value), others just action
        if isinstance(action_result, tuple):
            action = action_result[0]  # Extract action from tuple
        else:
            action = action_result
            
        next_state, reward, done, info = env.step(action)
        
        # Track data
        total_reward += reward
        step_count += 1
        rewards.append(reward)
        soc_values.append(env.soc)
        profits.append(env.total_revenue - env.total_cost)
        actions.append(action)
        prices.append(info['price'])
        
        state = next_state
        
        # Progress update
        if step_count % 100 == 0 or (test_steps is None and step_count % 1000 == 0):
            current_profit = profits[-1]
            print(f"  Step {step_count}: Reward={reward:.3f}, SOC={env.soc:.2f}, Profit=${current_profit:.2f}")
    
    test_time = time.time() - start_time
    stats = env.get_stats()
    
    # Results
    print(f"\n--- Test Results ---")
    print(f"Total Steps: {step_count}")
    print(f"Total Reward: {total_reward:.2f}")
    print(f"Final Profit: ${stats['net_profit']:.2f}")
    print(f"Battery Cycles: {stats['cycle_count']:.2f}")
    print(f"Efficiency: {stats['net_profit']/max(stats['cycle_count'], 0.001):.2f} $/cycle")
    print(f"Test Time: {test_time:.1f}s")
    
    # Action analysis
    action_names = ['Charge', 'Discharge', 'Idle']
    action_counts = [actions.count(i) for i in range(3)]
    print(f"\nAction Distribution:")
    for i, (name, count) in enumerate(zip(action_names, action_counts)):
        percentage = count / len(actions) * 100 if actions else 0
        print(f"  {name}: {count} ({percentage:.1f}%)")
    
    # SOC analysis
    print(f"\nSOC Analysis:")
    print(f"  Range: {min(soc_values):.1%} - {max(soc_values):.1%}")
    print(f"  Average: {np.mean(soc_values):.1%}")
    print(f"  Final: {soc_values[-1]:.1%}")
    
    # Price analysis
    print(f"\nPrice Analysis:")
    print(f"  Range: ${min(prices):.4f} - ${max(prices):.4f} per kWh")
    print(f"  Average: ${np.mean(prices):.4f} per kWh")
    
    # Simple visualization  
    create_test_plots(soc_values, profits, actions, prices, model_path, soc_min, soc_max, day_range)
    
    return {
        'total_reward': total_reward,
        'profit': stats['net_profit'],
        'cycles': stats['cycle_count'],
        'efficiency': stats['net_profit']/max(stats['cycle_count'], 0.001),
        'steps': step_count,
        'soc_range': (min(soc_values), max(soc_values)),
        'action_distribution': dict(zip(action_names, action_counts))
    }

def create_test_plots(soc_values, profits, actions, prices, model_path, soc_min=None, soc_max=None, day_range=None):
    """Create basic test visualization"""
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    model_name = os.path.basename(model_path)
    fig.suptitle(f'Model Test Results: {model_name}', fontsize=14, fontweight='bold')
    
    # Convert steps to time labels (5-minute intervals)
    def steps_to_time_labels(steps, show_hours=False):
        time_labels = []
        for i in range(steps):
            total_hours = i * 5 / 60  # Convert 5-min intervals to hours
            day = int(total_hours // 24) + 1  # Day starts from 1
            hour = int(total_hours % 24)  # Hour within the day (0-23)
            
            if show_hours:
                time_labels.append(f"{day:02d}_{hour:02d}")
            else:
                time_labels.append(f"{day:02d}")
        return time_labels
    
    # Create time labels - show hours only when day range is specified
    show_hours = day_range is not None
    time_labels = steps_to_time_labels(len(soc_values), show_hours)
    price_time_labels = steps_to_time_labels(len(prices), show_hours)
    
    # Apply day range filtering if specified
    if day_range:
        start_day, end_day = day_range
        total_hours_start = (start_day - 1) * 24
        total_hours_end = end_day * 24
        start_idx = int(total_hours_start * 12)  # 12 intervals per hour
        end_idx = min(int(total_hours_end * 12), len(soc_values))
        
        # Filter data
        indices = range(start_idx, end_idx)
        soc_values = soc_values[start_idx:end_idx]
        profits = profits[start_idx:end_idx] if start_idx < len(profits) else profits
        prices = prices[start_idx:end_idx] if start_idx < len(prices) else prices
        time_labels = time_labels[start_idx:end_idx]
        price_time_labels = price_time_labels[start_idx:end_idx] if start_idx < len(price_time_labels) else price_time_labels
    else:
        # Use all data
        indices = range(len(soc_values))
    
    price_indices = range(len(prices))
    profit_indices = range(len(profits))
    
    # SOC over time
    plot_indices = range(len(soc_values))
    axes[0].plot(plot_indices, soc_values, 'b-', linewidth=2)
    
    # Use custom SOC limits if provided, otherwise use defaults
    min_soc = soc_min if soc_min is not None else 0.1
    max_soc = soc_max if soc_max is not None else 0.9
    
    axes[0].axhline(y=min_soc, color='r', linestyle='--', alpha=0.5, label=f'Min SOC ({min_soc*100:.0f}%)')
    axes[0].axhline(y=max_soc, color='r', linestyle='--', alpha=0.5, label=f'Max SOC ({max_soc*100:.0f}%)')
    axes[0].set_title('Battery SOC Over Time')
    axes[0].set_ylabel('SOC')
    # Set x-axis label based on format
    xlabel = 'Time (DD_HH)' if show_hours else 'Time (Day)'
    axes[0].set_xlabel(xlabel)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # Determine tick interval based on data range and format
    total_days = len(soc_values) / (24 * 12)  # 12 intervals per hour, 24 hours per day
    
    if show_hours:  # When day range is specified, show detailed DD_HH format
        if total_days <= 2:
            tick_interval = 72   # Every 6 hours for short ranges
        elif total_days <= 5:
            tick_interval = 144  # Every 12 hours for medium ranges
        else:
            tick_interval = 288  # Every 24 hours for long ranges
    else:  # When no day range specified, show only days
        tick_interval = 288  # Every 24 hours (1 day)
    
    tick_positions = range(0, len(soc_values), tick_interval)
    tick_labels = [time_labels[i] if i < len(time_labels) else '' for i in tick_positions]
    axes[0].set_xticks(tick_positions)
    axes[0].set_xticklabels(tick_labels, rotation=0, ha='center')
    
    # Profit over time
    profit_plot_indices = range(len(profits))
    axes[1].plot(profit_plot_indices, profits, 'g-', linewidth=2)
    axes[1].axhline(y=0, color='k', linestyle='-', alpha=0.3)
    axes[1].set_title('Cumulative Profit Over Time')
    axes[1].set_ylabel('Profit ($)')
    axes[1].set_xlabel(xlabel)
    axes[1].grid(True, alpha=0.3)
    
    # Set x-axis ticks for profit plot
    profit_tick_positions = range(0, len(profits), tick_interval)
    profit_tick_labels = [time_labels[i] if i < len(time_labels) else '' for i in profit_tick_positions]
    axes[1].set_xticks(profit_tick_positions)
    axes[1].set_xticklabels(profit_tick_labels, rotation=0, ha='center')
    
    # Price over time
    price_plot_indices = range(len(prices))
    axes[2].plot(price_plot_indices, prices, 'orange', linewidth=1)
    axes[2].set_title('Electricity Price Over Time')
    axes[2].set_ylabel('Price ($/kWh)')
    axes[2].set_xlabel(xlabel)
    axes[2].grid(True, alpha=0.3)
    
    # Set x-axis ticks for price plot
    price_tick_positions = range(0, len(prices), tick_interval)
    price_tick_labels = [price_time_labels[i] if i < len(price_time_labels) else '' for i in price_tick_positions]
    axes[2].set_xticks(price_tick_positions)
    axes[2].set_xticklabels(price_tick_labels, rotation=0, ha='center')
    
    plt.tight_layout()
    
    # Save plot to images folder with timestamp
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs("images", exist_ok=True)
    plot_file = f'images/test_results_{model_name}_{timestamp}.png'
    plt.savefig(plot_file, dpi=200, bbox_inches='tight')
    plt.show()
    
    print(f"\nPlot saved: {plot_file}")
    return plot_file

def find_latest_model(model_type=None, models_dirs=None):
    """Find the latest model file, optionally filtered by type"""
    if models_dirs is None:
        # Default search directories
        models_dirs = [
            "Models/dqfsd",
            "Models/comparison", 
            "comparison/Models/comparison"
        ]
    
    model_files = []
    
    for models_dir in models_dirs:
        if not os.path.exists(models_dir):
            continue
            
        for root, _, files in os.walk(models_dir):
            for file in files:
                if file.endswith('.pth'):
                    full_path = os.path.join(root, file)
                    
                    # Filter by model type if specified
                    if model_type is not None:
                        detected_type = detect_model_type(full_path)
                        if detected_type != model_type.lower():
                            continue
                    
                    model_files.append(full_path)
    
    if not model_files:
        return None
    
    # Sort by modification time (most recent first)
    model_files.sort(key=os.path.getmtime, reverse=True)
    return model_files[0]

def list_available_models():
    """List all available model files by type"""
    models_dirs = [
        "Models/dqfsd",
        "Models/comparison", 
        "comparison/Models/comparison"
    ]
    
    models_by_type = {'dqfsd': [], 'dqn': [], 'ppo': [], 'a3c': [], 'unknown': []}
    
    for models_dir in models_dirs:
        if not os.path.exists(models_dir):
            continue
            
        for root, _, files in os.walk(models_dir):
            for file in files:
                if file.endswith('.pth'):
                    full_path = os.path.join(root, file)
                    detected_type = detect_model_type(full_path)
                    
                    if detected_type is None:
                        detected_type = 'unknown'
                    
                    models_by_type[detected_type].append({
                        'path': full_path,
                        'mod_time': os.path.getmtime(full_path)
                    })
    
    # Sort each type by modification time
    for model_type in models_by_type:
        models_by_type[model_type].sort(key=lambda x: x['mod_time'], reverse=True)
    
    return models_by_type

def list_available_data():
    """List all available data files"""
    print("Available data files:")
    
    # Demo data
    if os.path.exists(DEMO_DATA_PATH):
        print(f"  Demo: {DEMO_DATA_PATH} ✓")
    else:
        print(f"  Demo: {DEMO_DATA_PATH} ❌")
    
    # Training data
    print("  Training data:")
    for i, path in enumerate(TRAINING_DATA_PATHS):
        status = "✓" if os.path.exists(path) else "❌"
        print(f"    [{i}] {path} {status}")
    
    # Additional QLD data files
    qld_dir = "aemo/qld"
    if os.path.exists(qld_dir):
        print(f"  Additional QLD files in {qld_dir}:")
        qld_files = [f for f in os.listdir(qld_dir) if f.endswith('.csv')]
        qld_files.sort()
        for i, file in enumerate(qld_files):
            full_path = os.path.join(qld_dir, file)
            print(f"    [{len(TRAINING_DATA_PATHS) + i}] {full_path}")

def parse_data_selection(data_arg):
    """Parse data selection argument"""
    if not data_arg:
        return None
    
    # Collect all available files
    all_files = []
    
    # Add demo data
    if os.path.exists(DEMO_DATA_PATH):
        all_files.append(DEMO_DATA_PATH)
    
    # Add training data
    for path in TRAINING_DATA_PATHS:
        if os.path.exists(path):
            all_files.append(path)
    
    # Add additional QLD files
    qld_dir = "aemo/qld"
    if os.path.exists(qld_dir):
        qld_files = [f for f in os.listdir(qld_dir) if f.endswith('.csv')]
        qld_files.sort()
        for file in qld_files:
            full_path = os.path.join(qld_dir, file)
            if full_path not in all_files and os.path.exists(full_path):
                all_files.append(full_path)
    
    selected_files = []
    
    # Parse selection (can be indices, file names, or paths)
    selections = data_arg.split(',')
    
    for selection in selections:
        selection = selection.strip()
        
        # Try as index
        if selection.isdigit():
            idx = int(selection)
            if 0 <= idx < len(all_files):
                selected_files.append(all_files[idx])
                continue
        
        # Try as direct path
        if os.path.exists(selection):
            selected_files.append(selection)
            continue
        
        # Try as filename pattern
        for file_path in all_files:
            if selection in os.path.basename(file_path):
                selected_files.append(file_path)
                break
    
    return selected_files if selected_files else None

def main():
    parser = argparse.ArgumentParser(description='Test RL Model for Battery Energy Arbitrage', 
                                   formatter_class=argparse.RawDescriptionHelpFormatter,
                                   epilog="""
Model Type Examples:
  --model-type dqfsd  # Test DQfSD model (default)
  --model-type dqn    # Test DQN model
  --model-type ppo    # Test PPO model  
  --model-type a3c    # Test A3C model
  --auto-detect       # Auto-detect model type from file path

Data Selection Examples:
  --data 0,1          # Use files at indices 0 and 1
  --data 202407,202408 # Use files containing these patterns  
  --data aemo/qld/PRICE_AND_DEMAND_202407_QLD1.csv  # Use specific file
  --list-data         # Show all available data files with indices
                                   """)
    parser.add_argument('--model', type=str, help='Path to model file (optional, will find latest if not specified)')
    parser.add_argument('--model-type', type=str, choices=['dqfsd', 'dqn', 'ppo', 'a3c'],
                       help='Model type to test (auto-detected if not specified)')
    parser.add_argument('--auto-detect', action='store_true',
                       help='Auto-detect model type from file path (default behavior)')
    parser.add_argument('--steps', type=int, default=500, 
                       help='Number of test steps (default: 500, use 0 for entire dataset)')
    parser.add_argument('--battery-capacity', type=float, default=DEFAULT_BATTERY_CAPACITY,
                       help=f'Battery capacity in kWh (default: {DEFAULT_BATTERY_CAPACITY})')
    parser.add_argument('--inverter-power', type=float, default=DEFAULT_INVERTER_POWER,
                       help=f'Inverter power in kW (default: {DEFAULT_INVERTER_POWER})')
    parser.add_argument('--data', type=str,
                       help='Test data selection (indices, patterns, or paths separated by commas)')
    parser.add_argument('--soc-min', type=float, 
                       help='Minimum SOC limit (0.0-1.0, default: 0.1)')
    parser.add_argument('--soc-max', type=float,
                       help='Maximum SOC limit (0.0-1.0, default: 0.9)')
    parser.add_argument('--efficiency', type=float,
                       help='Battery round-trip efficiency (0.0-1.0, default: 0.95)')
    parser.add_argument('--day-range', type=str,
                       help='Day range to display, format: "start,end" (e.g., "1,3" for days 1-3, default: all)')
    parser.add_argument('--list-models', action='store_true',
                       help='List available model files')
    parser.add_argument('--list-data', action='store_true',
                       help='List available data files')
    
    args = parser.parse_args()
    
    if args.list_models:
        print("Available models by type:")
        models_by_type = list_available_models()
        
        for model_type in ['dqfsd', 'dqn', 'ppo', 'a3c', 'unknown']:
            models = models_by_type[model_type]
            if models:
                print(f"\n{model_type.upper()} models:")
                for model_info in models:
                    mod_time = time.ctime(model_info['mod_time'])
                    print(f"  {model_info['path']} ({mod_time})")
        
        if not any(models_by_type.values()):
            print("No model files found in standard directories")
        return
    
    if args.list_data:
        list_available_data()
        return
    
    # Determine model path and type
    model_path = args.model
    model_type = args.model_type
    
    if not model_path:
        # Find latest model, optionally filtered by type
        model_path = find_latest_model(model_type=model_type)
        if model_path:
            print(f"Using latest model: {model_path}")
        else:
            type_msg = f" of type {model_type}" if model_type else ""
            print(f"No model specified and no models found{type_msg}")
            print("Use --model path/to/model.pth or --list-models to see available models")
            return
    
    # Parse data selection
    test_data = None
    if args.data:
        test_data = parse_data_selection(args.data)
        if not test_data:
            print(f"❌ Invalid data selection: {args.data}")
            print("Use --list-data to see available options")
            return
        print(f"Selected {len(test_data)} data files for testing")
    
    # Convert steps=0 to None for full dataset
    test_steps = None if args.steps == 0 else args.steps
    
    # Parse day range
    day_range = None
    if args.day_range:
        try:
            start_day, end_day = map(int, args.day_range.split(','))
            if start_day < 1 or end_day < start_day:
                print("❌ Invalid day range: start day must be >= 1 and end day >= start day")
                return
            day_range = (start_day, end_day)
            print(f"Day range: {start_day} to {end_day}")
        except ValueError:
            print("❌ Invalid day range format. Use: start,end (e.g., 1,3)")
            return
    
    try:
        results = test_model(
            model_path=model_path,
            test_steps=test_steps,
            battery_capacity=args.battery_capacity,
            inverter_power=args.inverter_power,
            test_data=test_data,
            soc_min=args.soc_min,
            soc_max=args.soc_max,
            efficiency=args.efficiency,
            day_range=day_range,
            model_type=model_type
        )
        
        if results:
            print("\n✓ Test completed successfully")
            print(f"Summary: {results['profit']:.2f}$ profit, {results['cycles']:.2f} cycles, {results['efficiency']:.2f} $/cycle")
        else:
            print("\n❌ Test failed")
            
    except Exception as e:
        print(f"\n❌ Test error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()