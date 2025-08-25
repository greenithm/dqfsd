# DQfSD: Deep Q-Learning from Statistical Demonstrations for Battery Energy Arbitrage

This implementation follows the methodology described in the paper **"Deep Q-Learning from Statistical Demonstrations for Efficient Battery Storage Energy Arbitrage"** .

## Research Context

### Problem Statement
Battery Energy Storage Systems (BESS) are crucial for grid stability in renewable energy integration, but require substantial capital investment with long ROI periods. Energy Arbitrage (EA) - buying electricity when prices are low and selling when high - represents the most promising approach to accelerate BESS deployment in volatile wholesale markets.

### Key Innovation
DQfSD addresses the sample efficiency problem in reinforcement learning for energy arbitrage by using **minimal human expertise** and **statistically derived rule-based policies** as demonstration data to guide early learning, significantly improving sample efficiency compared to standard RL methods.

## Research Contributions

### 1. Novel DQfSD Framework
- **Tailored for BESS**: Addresses key challenges in battery energy management
- **Statistical Demonstrations**: Uses rule-based policies derived from percentile analysis as demonstration data
- **Sample Efficient**: Enables effective policy learning from limited historical data
- **No Expert Knowledge Required**: Generates demonstrations automatically from price data

### 2. Comprehensive Evaluation
- **Real-World Data**: Uses AEMO (Australian Energy Market Operator) Queensland wholesale price data
- **Multiple Baselines**: Compared against DQN, PPO, and A3C
- **Rigorous Testing**: 12-month evaluation period (July 2024 - June 2025)
- **Commercial Scale**: Simulated 2 MWh battery with 1 MW inverter

### 3. Superior Performance
- **11.2% Better**: Outperformed best baseline (PPO) by 11.2% in most challenging benchmark
- **Sample Efficient**: Trained on only 3 months vs 6 months for baselines
- **Lower Cycling**: Achieved higher profits without increasing battery cycling
- **Robust**: Maintained performance advantage across volatile market conditions

## Extended Implementation Features

**Beyond Original Paper:**
- Complete baseline comparison framework with DQN, PPO, and A3C
- Comprehensive model testing and evaluation tools
- Publication-ready visualization and chart generation
- Monthly and continuous testing modes
- 19 months of AEMO data (Jan 2024 - July 2025)

## Technical Framework

### 1. Four-Stage Training Pipeline

**Stage 1**: Statistical Demonstration Policy Generation
- Analyze historical price data (January 2024) 
- Derive percentile thresholds and optimal trading windows
- Generate demonstration experience using rule-based policy

**Stage 2**: Demonstration Pre-training  
- Initialize DQN using demonstration experience only
- Apply multi-component loss with supervised margin loss
- Learn profitable decision patterns before market interaction

**Stage 3**: Mixed Training with RL
- Combine demonstration and agent-generated experiences
- Use prioritized replay buffer with demonstration protection  
- Progressive refinement through mixed minibatch sampling

**Stage 4**: Trained EA Agent
- Final DQN-based agent surpassing rule-based demonstration
- Higher rewards with robust, sample-efficient performance

### 5. Baseline Algorithms
- **DQN**: Standard Deep Q-Network with experience replay and target network
- **PPO**: Proximal Policy Optimization with actor-critic architecture
- **A3C**: Asynchronous Actor-Critic with global network

## Usage

### Quick Model Testing
```bash
# Test with default configuration
python test_model.py

# Test with custom battery configuration and generate plots  
python test_model.py --battery-capacity 20.0 --inverter-power 10.0 --eval-steps 500
```

### Comprehensive Model Comparison
```bash
# Compare all models (DQfSD, DQN, PPO, A3C)
python test_all_models.py

# Test specific models only
python test_all_models.py --models dqfsd dqn ppo --test-steps 1000

# Monthly comparison with detailed plots
python test_all_models.py --models dqfsd dqn ppo --monthly-comparison --detailed-plots

# Test multiple months continuously
python test_all_models.py --test-months 202501 202502 202503 --continuous-testing
```

### Agent Comparison Framework
```bash
# Compare all baseline algorithms
python comparison/agent_comparison.py --episodes 100

# Train and compare specific models
python comparison/agent_comparison.py --models dqn ppo --episodes 100

# Baseline models only (exclude DQfSD)
python comparison/agent_comparison.py --baseline-only --episodes 50

# Paper mode with statistical analysis
python comparison/agent_comparison.py --paper-mode --multiple-runs 3
```

### DQfSD Training
```bash
# Full training pipeline with demonstration generation
python dqfsd_battery_scheduler.py --episodes 100 --demo-episodes 5 --pretrain-steps 2000

# Training with custom parameters
python dqfsd_battery_scheduler.py --episodes 50 --batch-size 64 --learning-rate 0.001 --demo-weight 1.0

# Evaluation only mode
python dqfsd_battery_scheduler.py --eval-only --model-path Models/comparison/dqfsd_model.pth
```

### Training Parameters
- `--episodes`: Number of main training episodes (default: 50)
- `--demo-episodes`: Number of demonstration episodes to generate (default: 5)  
- `--pretrain-steps`: Pre-training steps on demonstrations (default: 2000)
- `--batch-size`: Training batch size (default: 64)
- `--learning-rate`: Learning rate (default: 0.001)
- `--demo-weight`: Weight for demonstration loss (default: 1.0)
- `--margin`: Margin for supervised loss (default: 0.8)
- `--battery-capacity`: Battery capacity in kWh (default: 15)
- `--inverter-power`: Inverter max power in kW (default: 5.0)
- `--eval-steps`: Number of evaluation steps for plotting (default: 200 for test, 500 for training)
- `--n-step`: N-step for n-step TD loss (default: 3)

## Data Requirements

The implementation expects AEMO Queensland electricity market data:
- **Demonstration data**: `aemo/qld/PRICE_AND_DEMAND_202401_QLD1.csv`
- **Training data**: `aemo/qld/PRICE_AND_DEMAND_202402_QLD1.csv` to `PRICE_AND_DEMAND_202406_QLD1.csv`
- **Evaluation data**: `aemo/qld/PRICE_AND_DEMAND_202407_QLD1.csv` to `PRICE_AND_DEMAND_202507_QLD1.csv`

Data format:
```csv
REGION,SETTLEMENTDATE,TOTALDEMAND,RRP,PERIODTYPE
QLD1,2024/01/01 00:05:00,6228.31,65.49,TRADE
```

The project includes 19 months of data from January 2024 to July 2025 for comprehensive testing and evaluation.

## Training Pipeline

### DQfSD Training Pipeline

#### Phase 1: Statistical Demonstration Generation
1. Load and analyze 202401 electricity price data
2. Calculate percentile thresholds for charging (pb) and discharging (ps)  
3. Identify time windows for optimal charging/discharging
4. Generate demonstration episodes using statistical rule-based policy
5. Store demonstrations in prioritized replay buffer

#### Phase 2: Pre-training on Demonstrations
1. Pre-train DQN on demonstration data only
2. Apply supervised margin loss to encourage demonstration imitation
3. Initialize Q-values to reflect demonstration quality

#### Phase 3: Mixed Training
1. Continue training on 202402-202406 data
2. Mix demonstration and agent experiences in training batches
3. Apply full multi-component loss function
4. Gradually decay exploration (epsilon-greedy)

### Baseline Training Pipeline

#### Standard RL Training (DQN, DDQN, PPO, A3C)
1. Train directly on full dataset (202401-202406)
2. No demonstration phase - pure reinforcement learning
3. Standard experience replay and exploration strategies
4. Individual hyperparameter optimization for each algorithm

## Results and Evaluation

### Performance Metrics

All models are evaluated on:
- **Total Reward/Profit**: Cumulative net profit from energy arbitrage (charging costs deducted)
- **Battery Cycles**: Total energy throughput / battery capacity 
- **Efficiency**: Profit per battery cycle ($/cycle)
- **Action Distribution**: Frequency of charge/discharge/idle actions
- **Monthly Performance**: Consistency across different time periods

### Output Structure

```
DQfSD/
├── Images/                          # Generated visualizations
│   ├── test_all_models/            # Model comparison charts
│   ├── agent_comparison/           # Training comparison results  
│   └── history/                    # Historical result archives
├── Results/                         # JSON data files
│   ├── test_all_models/            # Comprehensive model test data
│   ├── agent_comparison/           # Training experiment results
│   └── history/                    # Historical experiment data
```

### Visualization Output

The framework generates publication-ready charts:

#### Model Testing (`test_all_models.py`)
1. **Cumulative Profit Comparison**: Performance over time for all models
2. **Total Rewards Comparison**: Final profit comparison bar chart
3. **Battery Cycles Comparison**: Energy throughput comparison
4. **Efficiency Comparison**: Profit per cycle analysis
5. **Action Distribution**: Behavioral analysis of each model
6. **Monthly Comparison**: Performance across different months

#### Training Analysis (`comparison/agent_comparison.py`)  
1. **Convergence Analysis**: Training progress and learning curves
2. **Performance Table**: Statistical comparison with confidence intervals
3. **Training Time Analysis**: Computational efficiency comparison

#### Detailed Model Analysis
1. **SOC Over Time**: Battery state of charge with constraints
2. **Financial Performance**: Revenue, cost, and profit tracking
3. **Electricity Price**: Market price signals and model responses
4. **Action Sequences**: Charge/discharge/idle decision patterns

### Model Performance Characteristics

Based on empirical results:

- **DQfSD**: Best overall performance through demonstration learning
- **DQN**: Solid baseline performance with experience replay
- **PPO**: Stable training but may require more episodes
- **A3C**: Good for parallel training, variable performance
- **Rule-based**: Consistent but suboptimal compared to learned policies

## Model Architecture

### Battery Environment

**Paper Configuration** (2 MWh Commercial Scale):
- **Capacity**: 2 MWh (2000 kWh)
- **Inverter Power**: 1 MW (1000 kW) maximum charge/discharge  
- **Efficiency**: 85% round-trip efficiency (applied as √η per paper equation 5)
- **SOC Range**: 10% - 100% operational limits
- **Time Resolution**: 5-minute intervals (288 intervals per day)

**Implementation Configuration** (Residential Scale, Configurable):
- **Capacity**: 15 kWh (default, configurable)
- **Inverter Power**: 5 kW maximum charge/discharge (configurable)
- **Efficiency**: 85% round-trip efficiency
- **SOC Range**: 10% - 100% operating range
- **Time Resolution**: 5-minute intervals (288 intervals per day)

### Neural Network
```python
DQNetwork(
    Input: state_size=3,
    Hidden1: 128 neurons + ReLU + Dropout(0.1),
    Hidden2: 128 neurons + ReLU + Dropout(0.1), 
    Hidden3: 128 neurons + ReLU,
    Output: action_size=3
)
```

### Hyperparameters (From Paper)
- **Learning rate**: 0.001
- **Discount factor (γ)**: 0.99  
- **Target network update frequency**: 100 steps
- **Prioritized replay**: α=0.6, β=0.4
- **Demonstration weight (λ)**: 1.0
- **Margin loss margin**: 0.8
- **N-step**: 3 (for n-step TD loss)
- **Batch size**: 64
- **Buffer size**: 100,000 transitions

## File Structure

```
DQfSD/
├── dqfsd_battery_scheduler.py  # Main DQfSD implementation
├── test_model.py              # Quick model testing
├── test_all_models.py         # Comprehensive model comparison
├── data_loader.py             # Data processing utilities
├── README.md                  # This file
├── comparison/                # Baseline algorithm implementations
│   ├── agent_comparison.py    # Training comparison framework
│   ├── dqn_agent.py          # Standard DQN implementation
│   ├── ppo_agent.py          # PPO implementation
│   └── a3c_agent.py          # A3C implementation
├── Models/comparison/         # Trained model files
│   ├── dqfsd_model.pth       # DQfSD trained model
│   ├── dqn_model.pth         # DQN trained model
│   ├── ppo_model.pth         # PPO trained model
│   └── a3c_model.pth         # A3C trained model
├── experiment/                # Experimental model variations
│   ├── r1/, r2/, r3/         # Different training rounds
├── Images/                    # Generated visualization files
│   ├── test_all_models/      # Model comparison charts
│   ├── agent_comparison/     # Training analysis charts
│   └── history/              # Historical results
├── Results/                   # JSON data and analysis results
│   ├── test_all_models/      # Model testing data
│   ├── agent_comparison/     # Training experiment data
│   └── history/              # Historical experiment logs  
├── data/                      # Processed datasets
│   ├── demo_dataset_202402.csv
│   ├── training_dataset.csv
│   └── testing_dataset.csv
└── aemo/qld/                 # AEMO electricity market data (19 months)
    ├── PRICE_AND_DEMAND_202401_QLD1.csv
    ├── PRICE_AND_DEMAND_202402_QLD1.csv
    ├── ...
    └── PRICE_AND_DEMAND_202507_QLD1.csv
```

## Experimental Results (Paper Summary)

### Performance Comparison
In the most challenging benchmark (Round 3), DQfSD achieved:
- **Total Profit**: $184,702 AUD
- **Training Data**: 3 months (Jan-Mar 2024)
- **Training Episodes**: 100

**Baseline Results:**
- **PPO**: $166,082 (6 months data, 200 episodes) - **10.1% gap**
- **DQN**: $104,609 (6 months data, 200 episodes) - **43.4% gap**  
- **A3C**: $101,625 (6 months data, 1000 episodes) - **45.0% gap**
- **Rule-based**: $130,184 (demonstration policy) - **29.5% improvement**

### Key Findings
1. **Sample Efficiency**: DQfSD achieved superior performance with **50% less training data** and **significantly fewer episodes**
2. **Battery Longevity**: Higher profits achieved with **fewer battery cycles** (662 vs 686-1932 for baselines)
3. **Robust Performance**: Maintained advantage across volatile market conditions
4. **Training Stability**: Reached profitable operation within 20 episodes vs much longer for baselines

### Operational Metrics
- **Test Period**: July 2024 - June 2025 (12 months)
- **AEMO Data**: Queensland wholesale electricity prices
- **Battery Configuration**: 2 MWh capacity, 1 MW inverter
- **Market Scale**: Commercial energy arbitrage operations


## Requirements

- Python 3.8+
- PyTorch 1.12+
- pandas
- numpy
- matplotlib
- seaborn (for publication-quality plots)

```bash
pip install torch pandas numpy matplotlib seaborn
```

## Quick Start

1. **Clone and setup**:
   ```bash
   git clone [repository-url]
   cd DQfSD
   pip install -r requirements.txt  # or install packages above
   ```

2. **Quick test with pre-trained models**:
   ```bash
   python test_all_models.py --test-steps 500
   ```

3. **Train your own models**:
   ```bash
   # Train DQfSD
   python dqfsd_battery_scheduler.py --episodes 100
   
   # Train baselines  
   python comparison/agent_comparison.py --models dqn ppo --episodes 100
   ```

4. **Generate comprehensive comparison**:
   ```bash
   python test_all_models.py --models dqfsd dqn ppo --monthly-comparison --detailed-plots
   ```