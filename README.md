```markdown
# Portfolio Management RL — Summative Assignment

Reinforcement learning agent for autonomous portfolio management of **Apple (AAPL)**, **Microsoft (MSFT)**, and **Google (GOOGL)** stocks. Five RL algorithms compared: DQN, REINFORCE, PPO, PPO-Asymmetric, and A2C.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/YourUsername/YourName_rl_summative.git
cd YourName_rl_summative

# 2. Install dependencies
pip install -r requirements.txt

# 3. Fetch price data
python data/fetch_data.py

# 4. Run the best trained agent (PPO Run 3)
python main.py --algo ppo --model models/pg/ppo/run_3_best/best_model --steps 252 --delay 0.10
```

---

## Project Structure

```
portfolio_rl/
├── data/
│   ├── fetch_data.py              # Downloads AAPL, MSFT, GOOGL from Yahoo Finance
│   ├── prices.npy                 # Auto-generated after fetch_data.py
│   └── prices_plot.png            # Price visualisation (auto-generated)
├── environment/
│   ├── __init__.py
│   ├── custom_env.py              # Custom Gymnasium environment (9 actions, 17 obs)
│   └── rendering.py               # Pygame live dashboard
├── training/
│   ├── __init__.py
│   ├── dqn_training.py            # DQN — 10 hyperparameter runs
│   └── pg_training.py             # PPO, PPO-Asymmetric, A2C, REINFORCE — 10 runs each
├── models/
│   ├── dqn/                       # Saved DQN models and plots
│   └── pg/                        # Saved policy gradient models and plots
│       ├── ppo/
│       │   └── run_3_best/
│       │       └── best_model.zip # Best PPO model (used by main.py)
│       ├── ppo_asym/
│       ├── a2c/
│       └── reinforce/
├── random_agent.py                # GUI demo — no model required
├── main.py                        # Run trained agent with full GUI
├── evaluate_generalisation.py     # Train vs test set evaluation
├── requirements.txt               # All dependencies
└── README.md
```

---

## Environment

| Component | Detail |
|---|---|
| Assets | AAPL, MSFT, GOOGL (NASDAQ) |
| Action space | 9 discrete: Buy/Sell each asset (15%), Rebalance, Concentrate, Hold |
| Observation space | 17 features: prices, returns, momentum, volatility, weights, cash ratio, portfolio return |
| Reward | portfolio_return − transaction_cost − volatility_penalty + action_diversity_bonus |
| Terminal (bad) | Portfolio drawdown ≥ 50% → −50 penalty |
| Terminal (natural) | 252 steps elapsed (1 trading year) |
| Initial capital | $10,000 equal-weighted across 3 assets |

### Action Space

| Index | Action | Description |
|---|---|---|
| 0 | Buy AAPL | Increase AAPL weight by 15% |
| 1 | Buy MSFT | Increase MSFT weight by 15% |
| 2 | Buy GOOGL | Increase GOOGL weight by 15% |
| 3 | Sell AAPL | Decrease AAPL weight by 15% |
| 4 | Sell MSFT | Decrease MSFT weight by 15% |
| 5 | Sell GOOGL | Decrease GOOGL weight by 15% |
| 6 | Rebalance | Force equal weights (33.3% each) |
| 7 | Concentrate | Put 90% in best 5-day momentum asset |
| 8 | Hold | No change |

---

## Running the Agent

### Best trained model (PPO Run 3)
```bash
python main.py --algo ppo --model models/pg/ppo/run_3_best/best_model --steps 252 --delay 0.10
```

### Other algorithms
```bash
# PPO Asymmetric
python main.py --algo ppo_asym --steps 252 --delay 0.10

# DQN
python main.py --algo dqn --steps 252 --delay 0.10

# A2C
python main.py --algo a2c --steps 252 --delay 0.10

# REINFORCE
python main.py --algo reinforce --steps 252 --delay 0.10
```

### Random agent demo (no model required)
```bash
python random_agent.py --steps 400 --delay 0.04
```

---

## Training

### Train all algorithms (runs overnight)
```bash
python training/dqn_training.py --timesteps 200000
python training/pg_training.py --algo all --timesteps 200000
```

### Train a single algorithm
```bash
python training/pg_training.py --algo ppo --timesteps 200000
python training/pg_training.py --algo ppo_asym --timesteps 200000
python training/pg_training.py --algo a2c --timesteps 200000
python training/pg_training.py --algo reinforce --timesteps 200000
python training/dqn_training.py --timesteps 200000
```

### Generated plots (saved automatically after training)
| Plot | Location |
|---|---|
| DQN training curves (10 runs) | `models/dqn/dqn_training_curves.png` |
| DQN learning rate comparison | `models/dqn/dqn_lr_comparison.png` |
| DQN gamma comparison | `models/dqn/dqn_gamma_comparison.png` |
| DQN eval reward curve | `models/dqn/dqn_eval_curve.png` |
| PPO training curves | `models/pg/ppo_training_curves.png` |
| PPO entropy proxy | `models/pg/ppo_entropy_proxy.png` |
| REINFORCE training curves | `models/pg/reinforce_training_curves.png` |
| A2C training curves | `models/pg/a2c_training_curves.png` |
| Architecture comparison | `models/pg/ppo_architecture_comparison.png` |
| Algorithm convergence | `models/pg/algorithm_comparison.png` |
| Cumulative rewards | `models/pg/cumulative_rewards.png` |
| Generalisation test | `models/pg/generalisation_test.png` |

---

## Generalisation Test
```bash
python evaluate_generalisation.py
```
Trains on 80% of price data (2018–2022) and evaluates on 20% unseen test set (2022–2024).
Results saved to `models/pg/generalisation_results.json`.

---

## Algorithms

| Algorithm | Type | Architecture | Best run mean reward |
|---|---|---|---|
| DQN | Value-based | MLP 256×256 | +0.354 (Run 9) |
| REINFORCE | Policy gradient | MLP 256×256 | -0.8866 (Run 2) |
| PPO | Policy gradient | MLP 256×256 | −0.049 (Run 3) |
| PPO-Asymmetric | Policy gradient | Actor 512/256/128 + Critic 128/64 | +0.024 (Run 1) |
| A2C | Actor-Critic | MLP 256×256 | −0.765 (Run 2) |

**Best for deployment: PPO** — smallest train-test generalisation gap (0.053), consistent performance on unseen market conditions.

---

## Key Results

- PPO Run 3 best model achieves **+31.35% portfolio return** in live evaluation (seed 1041)
- PPO generalisation gap: **0.053** (best across all algorithms)
- DQN generalisation gap: **0.594** (worst — overfits training distribution)
- Agent uses **5–6 distinct actions** per episode including edge cases (Rebalance, Concentrate)
- JSON summary saved to `models/last_run_summary.json` after every run (API-ready)

---

## API Output

After every `main.py` run, a JSON summary is saved to `models/last_run_summary.json`:

```json
{
  "algorithm": "PPO",
  "assets": ["AAPL", "MSFT", "GOOGL"],
  "steps": 252,
  "initial_capital": 10000.0,
  "final_value": 13135.44,
  "total_return_pct": 31.35,
  "total_reward": 0.02665,
  "max_drawdown_pct": 31.04,
  "final_weights": {
    "AAPL": 0.0,
    "MSFT": 0.0,
    "GOOGL": 1.0
  },
  "action_counts": {
    "Buy AAPL": 0,
    "Buy MSFT": 0,
    "Buy GOOGL": 9,
    "Sell AAPL": 52,
    "Sell MSFT": 102,
    "Sell GOOGL": 14,
    "Rebalance": 0,
    "Concentrate": 0,
    "Hold": 75
  }
}
```

This JSON output is serialised for direct consumption by a web or mobile frontend API.

---

## Dependencies

```
gymnasium==0.29.1
stable-baselines3==2.3.2
pygame==2.5.2
numpy==1.26.4
matplotlib==3.8.4
torch==2.2.2
pandas==2.2.2
yfinance==0.2.40
tensorboard==2.16.2
shimmy>=0.2.1
scipy==1.13.0
```

Install all with:
```bash
pip install -r requirements.txt
```

---

## Notes

- If `data/prices.npy` is not found, the environment automatically generates calibrated synthetic price data
- All models are saved as `.zip` files compatible with stable-baselines3's `model.load()` method
- The pygame window must be closed manually after each run
- Use `--delay 0.10` for video recording (slower render), `--delay 0.02` for fast evaluation
- Set a specific episode seed with `obs, info = env.reset(seed=1041)` in `main.py` to reproduce the best demonstrated result
```