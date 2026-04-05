"""
dqn_training.py
Trains DQN on the Portfolio Management Environment.
10 hyperparameter runs covering: learning rate, gamma, buffer size,
batch size, epsilon schedule, target update interval.

Generates:
    models/dqn/dqn_training_curves.png
    models/dqn/dqn_lr_comparison.png
    models/dqn/dqn_gamma_comparison.png
    models/dqn/dqn_buffer_comparison.png
    models/dqn/dqn_results.json
    models/dqn/dqn_loss_curve.png   (from eval logs)

Usage:
    python training/dqn_training.py
    python training/dqn_training.py --timesteps 200000
    python training/dqn_training.py --run 1
"""

import os, sys, json, argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy

sys.path.insert(0, ".")
from environment.custom_env import PortfolioManagementEnv

DIR = "models/dqn"
os.makedirs(DIR, exist_ok=True)

# 10 configurations
CONFIGS = [
    {"run":1,  "lr":1e-3, "gamma":0.99, "buf":50000,  "batch":64,  "eps":0.05, "tgt":500,  "note":"Baseline — standard DQN defaults"},
    {"run":2,  "lr":5e-4, "gamma":0.99, "buf":50000,  "batch":64,  "eps":0.05, "tgt":500,  "note":"Lower LR — more stable convergence"},
    {"run":3,  "lr":1e-4, "gamma":0.99, "buf":50000,  "batch":64,  "eps":0.05, "tgt":500,  "note":"Very low LR — slow but stable"},
    {"run":4,  "lr":1e-3, "gamma":0.95, "buf":50000,  "batch":64,  "eps":0.05, "tgt":500,  "note":"Lower gamma — less future discounting"},
    {"run":5,  "lr":1e-3, "gamma":0.90, "buf":50000,  "batch":64,  "eps":0.05, "tgt":500,  "note":"Very low gamma — myopic agent"},
    {"run":6,  "lr":1e-3, "gamma":0.99, "buf":10000,  "batch":32,  "eps":0.10, "tgt":200,  "note":"Small buffer + small batch — fast noisy updates"},
    {"run":7,  "lr":1e-3, "gamma":0.99, "buf":100000, "batch":128, "eps":0.02, "tgt":1000, "note":"Large buffer + large batch — stable slow"},
    {"run":8,  "lr":1e-3, "gamma":0.99, "buf":50000,  "batch":64,  "eps":0.20, "tgt":500,  "note":"High epsilon — extended exploration"},
    {"run":9,  "lr":1e-3, "gamma":0.99, "buf":50000,  "batch":256, "eps":0.01, "tgt":500,  "note":"Large batch — stable gradient estimates"},
    {"run":10, "lr":5e-4, "gamma":0.97, "buf":20000,  "batch":64,  "eps":0.05, "tgt":300,  "note":"Frequent target update + mid gamma"},
]


class RewardLogger(BaseCallback):
    def __init__(self):
        super().__init__(verbose=0)
        self.episode_rewards = []
        self._ep = 0.0

    def _on_step(self):
        self._ep += float(self.locals.get("rewards",[0])[0])
        if self.locals.get("dones",[False])[0]:
            self.episode_rewards.append(self._ep)
            self._ep = 0.0
        return True


def train(cfg, timesteps=100_000, verbose=1):
    run_id   = cfg["run"]
    save_dir = f"{DIR}/run_{run_id}_best"
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  DQN Run {run_id}/10 — {cfg['note']}")
    print(f"  lr={cfg['lr']}  γ={cfg['gamma']}  buf={cfg['buf']}  "
          f"batch={cfg['batch']}  eps={cfg['eps']}  tgt={cfg['tgt']}")
    print(f"{'='*65}")

    env      = Monitor(PortfolioManagementEnv())
    eval_env = Monitor(PortfolioManagementEnv())
    rl       = RewardLogger()
    ecb      = EvalCallback(eval_env,
                  best_model_save_path=save_dir,
                  log_path=f"{DIR}/run_{run_id}_logs",
                  eval_freq=max(timesteps//10, 1000),
                  n_eval_episodes=5, verbose=0)

    model = DQN("MlpPolicy", env,
        learning_rate=cfg["lr"], gamma=cfg["gamma"],
        buffer_size=cfg["buf"], batch_size=cfg["batch"],
        exploration_final_eps=cfg["eps"],
        target_update_interval=cfg["tgt"],
        exploration_fraction=0.2,
        learning_starts=min(1000, timesteps//10),
        train_freq=4,
        policy_kwargs={"net_arch":[256,256]},
        verbose=verbose, tensorboard_log=f"{DIR}/tb/")

    model.learn(total_timesteps=timesteps, callback=[rl, ecb], progress_bar=False)
    model.save(f"{DIR}/run_{run_id}_final")

    mr, sr = evaluate_policy(model, eval_env, n_eval_episodes=10, deterministic=True)
    print(f"  Eval → mean={mr:.5f}  std={sr:.5f}")
    env.close(); eval_env.close()

    return {**{k:v for k,v in cfg.items()},
            "mean_reward":round(mr,5), "std_reward":round(sr,5),
            "episode_rewards":rl.episode_rewards, "timesteps":timesteps}


# Plots

def _smooth(arr, w=10):
    if len(arr) < w: return arr
    return np.convolve(arr, np.ones(w)/w, mode="valid")


def plot_all_curves(results):
    fig, axes = plt.subplots(2, 5, figsize=(24, 9))
    axes      = axes.flatten()
    for i, res in enumerate(results):
        ax = axes[i]
        rw = res["episode_rewards"]
        if len(rw)>=2:
            ax.plot(rw, alpha=0.2, color="#378ADD", linewidth=0.7)
            ax.plot(_smooth(rw), color="#378ADD", linewidth=1.8)
        ax.axhline(0, color="#EF9F27", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_title(f"Run {res['run']}  μ={res['mean_reward']:.4f}\n{res['note'][:38]}",
                     fontsize=7, pad=3)
        ax.set_xlabel("Episode", fontsize=7)
        ax.set_ylabel("Reward",  fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.2)
    plt.suptitle("DQN — 10 Hyperparameter Runs  |  Portfolio Management (AAPL·MSFT·GOOGL)",
                 fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = f"{DIR}/dqn_training_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  Saved → {out}")
    plt.close()


def plot_lr_comparison(results):
    fig, ax = plt.subplots(figsize=(10,5))
    lr_runs = [(1,"lr=1e-3 (high)","#1D9E75"),
               (2,"lr=5e-4 (medium)","#378ADD"),
               (3,"lr=1e-4 (low)","#B4B2A9")]
    for run_id, label, col in lr_runs:
        res = next(r for r in results if r["run"]==run_id)
        rw  = res["episode_rewards"]
        if len(rw)>=2:
            sm = _smooth(rw)
            ax.plot(rw,  alpha=0.15, color=col, linewidth=0.8)
            ax.plot(sm,  color=col, linewidth=2.0, label=label)
    ax.axhline(0, color="#EF9F27", linestyle="--", alpha=0.6, linewidth=1, label="Zero reward")
    ax.set_xlabel("Episode"); ax.set_ylabel("Reward (smoothed)")
    ax.set_title("DQN — Effect of Learning Rate\n"
                 "Higher LR converges faster but may overshoot; lower LR is more stable")
    ax.legend(); ax.grid(True, alpha=0.2)
    out = f"{DIR}/dqn_lr_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved → {out}")


def plot_gamma_comparison(results):
    fig, ax = plt.subplots(figsize=(10,5))
    runs = [(1,"γ=0.99 (long-horizon)","#1D9E75"),
            (4,"γ=0.95 (medium)","#EF9F27"),
            (5,"γ=0.90 (myopic)","#E24B4A")]
    for run_id, label, col in runs:
        res = next(r for r in results if r["run"]==run_id)
        rw  = res["episode_rewards"]
        if len(rw)>=2:
            ax.plot(_smooth(rw), color=col, linewidth=2.0, label=label)
    ax.axhline(0, color="#888", linestyle="--", alpha=0.4, linewidth=1)
    ax.set_xlabel("Episode"); ax.set_ylabel("Reward (smoothed)")
    ax.set_title("DQN — Effect of Gamma (Discount Factor)\n"
                 "γ=0.99 values long-horizon compounding; γ=0.90 ignores future returns")
    ax.legend(); ax.grid(True, alpha=0.2)
    out = f"{DIR}/dqn_gamma_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved → {out}")


def plot_buffer_comparison(results):
    fig, ax = plt.subplots(figsize=(10,5))
    runs = [(6,"Small buffer (10k)","#E24B4A"),
            (1,"Medium buffer (50k)","#1D9E75"),
            (7,"Large buffer (100k)","#378ADD")]
    for run_id, label, col in runs:
        res = next(r for r in results if r["run"]==run_id)
        rw  = res["episode_rewards"]
        if len(rw)>=2:
            ax.plot(_smooth(rw), color=col, linewidth=2.0, label=label)
    ax.set_xlabel("Episode"); ax.set_ylabel("Reward (smoothed)")
    ax.set_title("DQN — Effect of Replay Buffer Size\n"
                 "Larger buffer = more diverse experience = more stable learning")
    ax.legend(); ax.grid(True, alpha=0.2)
    out = f"{DIR}/dqn_buffer_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved → {out}")


def plot_loss_curve(results):
    """Plot eval reward curves from EvalCallback logs as DQN objective proxy."""
    fig, ax = plt.subplots(figsize=(10,5))
    colors  = ["#1D9E75","#378ADD","#E24B4A"]
    for (run_id, col) in [(1,"#1D9E75"),(2,"#378ADD"),(7,"#7F77DD")]:
        log_dir = f"{DIR}/run_{run_id}_logs"
        npz_files = [f for f in os.listdir(log_dir) if f.endswith(".npz")] \
                    if os.path.exists(log_dir) else []
        if npz_files:
            data     = np.load(os.path.join(log_dir, npz_files[0]), allow_pickle=True)
            if "results" in data:
                evals = data["results"].mean(axis=1)
                ax.plot(evals, color=col, linewidth=1.8,
                        label=f"Run {run_id} (eval reward)")
    ax.set_xlabel("Evaluation checkpoint")
    ax.set_ylabel("Mean eval reward")
    ax.set_title("DQN — Evaluation Reward Curve (TD objective proxy)\n"
                 "Steady improvement = Q-function converging")
    ax.legend(); ax.grid(True, alpha=0.2)
    out = f"{DIR}/dqn_eval_curve.png"
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved → {out}")


def save_table(results):
    clean = [{k:v for k,v in r.items() if k!="episode_rewards"} for r in results]
    with open(f"{DIR}/dqn_results.json","w") as f:
        json.dump(clean, f, indent=2)
    print(f"\n{'─'*80}")
    print(f"  {'Run':>3}  {'LR':>7}  {'γ':>5}  {'Buffer':>7}  "
          f"{'Batch':>5}  {'Eps':>5}  {'Tgt':>5}  {'MeanR':>8}  Note")
    print(f"{'─'*80}")
    for r in clean:
        print(f"  {r['run']:>3}  {r['lr']:>7.0e}  {r['gamma']:>5.2f}  "
              f"{r['buf']:>7d}  {r['batch']:>5d}  {r['eps']:>5.2f}  "
              f"{r['tgt']:>5d}  {r['mean_reward']:>8.5f}  {r['note']}")
    best = max(clean, key=lambda x: x["mean_reward"])
    print(f"\n  Best: Run {best['run']}  mean_reward={best['mean_reward']}")
    print(f"  Saved → {DIR}/dqn_results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--run",       type=int, default=0)
    parser.add_argument("--verbose",   type=int, default=1)
    args = parser.parse_args()

    cfgs    = CONFIGS if args.run==0 else [c for c in CONFIGS if c["run"]==args.run]
    results = []
    for cfg in cfgs:
        results.append(train(cfg, timesteps=args.timesteps, verbose=args.verbose))

    if len(results)>1:
        plot_all_curves(results)
        plot_lr_comparison(results)
        plot_gamma_comparison(results)
        plot_buffer_comparison(results)
        plot_loss_curve(results)
        save_table(results)

    print("\nDQN training complete.")