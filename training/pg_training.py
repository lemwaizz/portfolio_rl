"""
pg_training.py
==============
Trains REINFORCE, PPO (standard), PPO-Asymmetric (deep actor/shallow critic),
and A2C on the Portfolio Management Environment.

PPO-Asymmetric architecture:
    Actor  : 512 → 256 → 128  (deep — complex policy decisions)
    Critic : 128 → 64          (shallow — value estimation only)
    This is compared against standard PPO with symmetric 256→256 layers.

Generates per algorithm:
    models/pg/{algo}/run_N_best/best_model.zip
    models/pg/{algo}_training_curves.png
    models/pg/{algo}_entropy_proxy.png
    models/pg/{algo}_results.json

After all algorithms:
    models/pg/algorithm_comparison.png
    models/pg/cumulative_rewards.png
    models/pg/ppo_architecture_comparison.png   (standard vs asymmetric)

Usage:
    python training/pg_training.py
    python training/pg_training.py --algo ppo
    python training/pg_training.py --algo ppo_asym
    python training/pg_training.py --timesteps 200000
"""

import os, sys, json, argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch as th

from stable_baselines3 import PPO, A2C
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticPolicy

sys.path.insert(0, ".")
from environment.custom_env import PortfolioManagementEnv

DIR = "models/pg"
os.makedirs(DIR, exist_ok=True)

# PPO standard — 10 configs
PPO_CONFIGS = [
    {"run":1,  "lr":3e-4,"gamma":0.99,"n_steps":2048,"ent":0.01,"clip":0.2,"epochs":10,"gae":0.95, "note":"Baseline PPO defaults"},
    {"run":2,  "lr":1e-4,"gamma":0.99,"n_steps":2048,"ent":0.01,"clip":0.2,"epochs":10,"gae":0.95, "note":"Lower LR — conservative updates"},
    {"run":3,  "lr":5e-4,"gamma":0.99,"n_steps":2048,"ent":0.01,"clip":0.2,"epochs":10,"gae":0.95, "note":"Higher LR — faster but less stable"},
    {"run":4,  "lr":3e-4,"gamma":0.95,"n_steps":2048,"ent":0.01,"clip":0.2,"epochs":10,"gae":0.95, "note":"Lower gamma — less future discounting"},
    {"run":5,  "lr":3e-4,"gamma":0.99,"n_steps":1024,"ent":0.05,"clip":0.2,"epochs":5, "gae":0.90, "note":"Short rollouts + high entropy"},
    {"run":6,  "lr":3e-4,"gamma":0.99,"n_steps":4096,"ent":0.001,"clip":0.2,"epochs":20,"gae":0.95,"note":"Long rollouts + many epochs — data efficient"},
    {"run":7,  "lr":3e-4,"gamma":0.99,"n_steps":2048,"ent":0.01,"clip":0.1,"epochs":10,"gae":0.95, "note":"Tight clip — very conservative updates"},
    {"run":8,  "lr":3e-4,"gamma":0.99,"n_steps":2048,"ent":0.01,"clip":0.3,"epochs":10,"gae":0.98, "note":"Loose clip + high GAE lambda"},
    {"run":9,  "lr":1e-3,"gamma":0.99,"n_steps":512, "ent":0.02,"clip":0.2,"epochs":4, "gae":0.95, "note":"High LR + short rollouts — aggressive"},
    {"run":10, "lr":3e-4,"gamma":0.97,"n_steps":2048,"ent":0.005,"clip":0.15,"epochs":10,"gae":0.92,"note":"Low entropy + tight clip — exploitation"},
]

# PPO Asymmetric — 10 configs (deep actor, shallow critic)
PPO_ASYM_CONFIGS = [
    {"run":1,  "lr":3e-4,"gamma":0.99,"n_steps":2048,"ent":0.01,"clip":0.2,"epochs":10,"gae":0.95, "note":"Asym baseline — 512/256/128 actor, 128/64 critic"},
    {"run":2,  "lr":1e-4,"gamma":0.99,"n_steps":2048,"ent":0.01,"clip":0.2,"epochs":10,"gae":0.95, "note":"Asym + lower LR"},
    {"run":3,  "lr":5e-4,"gamma":0.99,"n_steps":2048,"ent":0.01,"clip":0.2,"epochs":10,"gae":0.95, "note":"Asym + higher LR"},
    {"run":4,  "lr":3e-4,"gamma":0.95,"n_steps":2048,"ent":0.01,"clip":0.2,"epochs":10,"gae":0.95, "note":"Asym + lower gamma"},
    {"run":5,  "lr":3e-4,"gamma":0.99,"n_steps":1024,"ent":0.05,"clip":0.2,"epochs":5, "gae":0.90, "note":"Asym + short rollouts + high entropy"},
    {"run":6,  "lr":3e-4,"gamma":0.99,"n_steps":4096,"ent":0.001,"clip":0.2,"epochs":20,"gae":0.95,"note":"Asym + long rollouts"},
    {"run":7,  "lr":3e-4,"gamma":0.99,"n_steps":2048,"ent":0.01,"clip":0.1,"epochs":10,"gae":0.95, "note":"Asym + tight clip"},
    {"run":8,  "lr":3e-4,"gamma":0.99,"n_steps":2048,"ent":0.01,"clip":0.3,"epochs":10,"gae":0.98, "note":"Asym + loose clip"},
    {"run":9,  "lr":1e-3,"gamma":0.99,"n_steps":512, "ent":0.02,"clip":0.2,"epochs":4, "gae":0.95, "note":"Asym + aggressive online learning"},
    {"run":10, "lr":3e-4,"gamma":0.97,"n_steps":2048,"ent":0.005,"clip":0.15,"epochs":10,"gae":0.92,"note":"Asym + exploitation focus"},
]

# A2C — 10 configs
A2C_CONFIGS = [
    {"run":1,  "lr":7e-4,"gamma":0.99,"n_steps":5, "ent":0.01, "vf":0.5,"gae":1.0, "rms":1e-5,"note":"Baseline A2C defaults"},
    {"run":2,  "lr":3e-4,"gamma":0.99,"n_steps":5, "ent":0.01, "vf":0.5,"gae":1.0, "rms":1e-5,"note":"Lower LR — more stable"},
    {"run":3,  "lr":1e-3,"gamma":0.99,"n_steps":5, "ent":0.01, "vf":0.5,"gae":1.0, "rms":1e-5,"note":"Higher LR — faster convergence"},
    {"run":4,  "lr":7e-4,"gamma":0.95,"n_steps":5, "ent":0.01, "vf":0.5,"gae":1.0, "rms":1e-5,"note":"Lower gamma — myopic policy"},
    {"run":5,  "lr":7e-4,"gamma":0.99,"n_steps":20,"ent":0.05, "vf":0.5,"gae":0.95,"rms":1e-5,"note":"Longer rollouts + high entropy"},
    {"run":6,  "lr":7e-4,"gamma":0.99,"n_steps":5, "ent":0.001,"vf":0.25,"gae":1.0,"rms":1e-4,"note":"Low entropy + low value coef"},
    {"run":7,  "lr":7e-4,"gamma":0.99,"n_steps":10,"ent":0.01, "vf":0.75,"gae":1.0,"rms":1e-5,"note":"High value coef — critic emphasis"},
    {"run":8,  "lr":5e-4,"gamma":0.99,"n_steps":5, "ent":0.05, "vf":0.5,"gae":0.9, "rms":1e-5,"note":"High entropy — sustained exploration"},
    {"run":9,  "lr":7e-4,"gamma":0.99,"n_steps":50,"ent":0.01, "vf":0.5,"gae":1.0, "rms":1e-6,"note":"Very long rollouts"},
    {"run":10, "lr":2e-4,"gamma":0.97,"n_steps":5, "ent":0.005,"vf":0.4,"gae":0.95,"rms":1e-5,"note":"Conservative — low LR, low entropy"},
]

# REINFORCE — 10 configs (PPO with clip=1.0, epochs=1)
REINFORCE_CONFIGS = [
    {"run":1,  "lr":1e-3,"gamma":0.99,"n_steps":2048,"ent":0.0, "note":"Baseline REINFORCE"},
    {"run":2,  "lr":5e-4,"gamma":0.99,"n_steps":2048,"ent":0.0, "note":"Lower LR — stable gradients"},
    {"run":3,  "lr":2e-3,"gamma":0.99,"n_steps":2048,"ent":0.0, "note":"High LR — may diverge"},
    {"run":4,  "lr":1e-3,"gamma":0.95,"n_steps":2048,"ent":0.0, "note":"Lower gamma — myopic"},
    {"run":5,  "lr":1e-3,"gamma":0.90,"n_steps":2048,"ent":0.0, "note":"Very low gamma"},
    {"run":6,  "lr":1e-3,"gamma":0.99,"n_steps":1024,"ent":0.0, "note":"Short trajectories"},
    {"run":7,  "lr":1e-3,"gamma":0.99,"n_steps":4096,"ent":0.0, "note":"Long trajectories — lower variance"},
    {"run":8,  "lr":1e-3,"gamma":0.99,"n_steps":2048,"ent":0.01,"note":"Small entropy bonus"},
    {"run":9,  "lr":3e-4,"gamma":0.99,"n_steps":512, "ent":0.0, "note":"Low LR + short rollouts"},
    {"run":10, "lr":1e-3,"gamma":0.97,"n_steps":2048,"ent":0.02,"note":"Higher entropy + mid gamma"},
]

# Asymmetric PPO policy — deep actor, shallow critic
class AsymmetricActorCriticPolicy(ActorCriticPolicy):
    """
    Custom PPO policy with:
        Actor  network : 512 → 256 → 128  (3 layers — complex policy decisions)
        Critic network : 128 → 64          (2 layers — simpler value estimation)

    Rationale: In portfolio management, the policy (which action to take)
    requires modelling complex multi-asset correlations and momentum patterns.
    The value function (how good is this state) is a simpler regression problem.
    A deeper actor can capture richer market dynamics without over-parameterising
    the critic, which would slow learning and increase variance.
    """

    def __init__(self, *args, **kwargs):
        # Inject asymmetric architecture before parent __init__
        kwargs["net_arch"] = dict(
            pi=[512, 256, 128],   # Actor: deep
            vf=[128, 64],         # Critic: shallow
        )
        super().__init__(*args, **kwargs)

# Reward logger callback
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

# Training function
def train_algo(algo_name, cfg, timesteps=100_000, verbose=1):
    run_id   = cfg["run"]
    algo_dir = f"{DIR}/{algo_name.lower()}"
    save_dir = f"{algo_dir}/run_{run_id}_best"
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n{'─'*65}")
    print(f"  {algo_name}  Run {run_id}/10  —  {cfg['note']}")
    print(f"  lr={cfg['lr']}  γ={cfg['gamma']}  n_steps={cfg['n_steps']}")
    print(f"{'─'*65}")

    env      = Monitor(PortfolioManagementEnv())
    eval_env = Monitor(PortfolioManagementEnv())
    rl       = RewardLogger()
    ecb      = EvalCallback(eval_env,
                  best_model_save_path=save_dir,
                  log_path=f"{algo_dir}/run_{run_id}_logs",
                  eval_freq=max(timesteps//10,1000),
                  n_eval_episodes=5, verbose=0)

    if algo_name.upper() == "PPO":
        model = PPO("MlpPolicy", env,
            learning_rate=cfg["lr"], gamma=cfg["gamma"],
            n_steps=cfg["n_steps"], ent_coef=cfg["ent"],
            clip_range=cfg["clip"], n_epochs=cfg["epochs"],
            gae_lambda=cfg["gae"],
            policy_kwargs={"net_arch":[256,256]},
            verbose=verbose)

    elif algo_name.upper() == "PPO_ASYM":
        # Use the custom asymmetric policy class
        model = PPO(AsymmetricActorCriticPolicy, env,
            learning_rate=cfg["lr"], gamma=cfg["gamma"],
            n_steps=cfg["n_steps"], ent_coef=cfg["ent"],
            clip_range=cfg["clip"], n_epochs=cfg["epochs"],
            gae_lambda=cfg["gae"],
            verbose=verbose)

    elif algo_name.upper() == "A2C":
        model = A2C("MlpPolicy", env,
            learning_rate=cfg["lr"], gamma=cfg["gamma"],
            n_steps=cfg["n_steps"], ent_coef=cfg["ent"],
            vf_coef=cfg["vf"], gae_lambda=cfg["gae"],
            rms_prop_eps=cfg["rms"],
            policy_kwargs={"net_arch":[256,256]},
            verbose=verbose)

    elif algo_name.upper() == "REINFORCE":
        model = PPO("MlpPolicy", env,
            learning_rate=cfg["lr"], gamma=cfg["gamma"],
            n_steps=cfg["n_steps"], ent_coef=cfg["ent"],
            clip_range=1.0, n_epochs=1,   # disables clipping = vanilla PG
            policy_kwargs={"net_arch":[256,256]},
            verbose=verbose)

    else:
        raise ValueError(f"Unknown: {algo_name}")

    model.learn(total_timesteps=timesteps, callback=[rl, ecb], progress_bar=False)
    final_path = f"{algo_dir}/run_{run_id}_final"
    model.save(final_path)

    mr, sr = evaluate_policy(model, eval_env, n_eval_episodes=10, deterministic=True)
    print(f"  Eval → mean={mr:.5f}  std={sr:.5f}")
    env.close(); eval_env.close()

    return {**{k:v for k,v in cfg.items()},
            "algo":algo_name,
            "mean_reward":round(mr,5), "std_reward":round(sr,5),
            "episode_rewards":rl.episode_rewards, "timesteps":timesteps}

# Plotting
COLORS = {"PPO":"#1D9E75","PPO_ASYM":"#EF9F27",
          "A2C":"#7F77DD","REINFORCE":"#D85A30","DQN":"#378ADD"}


def _smooth(arr, w=10):
    if len(arr)<w: return arr
    return np.convolve(arr, np.ones(w)/w, mode="valid")


def plot_curves(algo_name, results):
    col = COLORS.get(algo_name.upper(), "#378ADD")
    fig, axes = plt.subplots(2,5,figsize=(24,9))
    axes = axes.flatten()
    for i,res in enumerate(results):
        ax = axes[i]; rw = res["episode_rewards"]
        if len(rw)>=2:
            ax.plot(rw, alpha=0.2, color=col, linewidth=0.7)
            ax.plot(_smooth(rw), color=col, linewidth=1.8)
        ax.axhline(0, color="#EF9F27", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_title(f"Run {res['run']}  μ={res['mean_reward']:.4f}\n{res['note'][:38]}",
                     fontsize=7,pad=3)
        ax.set_xlabel("Episode",fontsize=7); ax.set_ylabel("Reward",fontsize=7)
        ax.tick_params(labelsize=6); ax.grid(True,alpha=0.2)
    plt.suptitle(f"{algo_name} — 10 Hyperparameter Runs  |  Portfolio Management",
                 fontsize=12,fontweight="bold",y=1.01)
    plt.tight_layout()
    out = f"{DIR}/{algo_name.lower()}_training_curves.png"
    plt.savefig(out,dpi=150,bbox_inches="tight"); plt.close()
    print(f"  Saved → {out}")


def plot_entropy(algo_name, results):
    col = COLORS.get(algo_name.upper(), "#378ADD")
    fig, ax = plt.subplots(figsize=(10,5))
    for res in results[:5]:
        rw = res["episode_rewards"]
        if len(rw)<10: continue
        w=10
        rs = [np.std(rw[max(0,i-w):i+1]) for i in range(len(rw))]
        ax.plot(rs, linewidth=1.2, alpha=0.8,
                label=f"Run {res['run']} lr={res['lr']}")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Rolling reward std  (exploration proxy)")
    ax.set_title(f"{algo_name} — Exploration Over Training\n"
                 "Higher std = more exploration; declining std = policy converging")
    ax.legend(fontsize=9); ax.grid(True,alpha=0.2)
    out = f"{DIR}/{algo_name.lower()}_entropy_proxy.png"
    plt.savefig(out,dpi=150,bbox_inches="tight"); plt.close()
    print(f"  Saved → {out}")


def plot_ppo_architecture_comparison(std_results, asym_results):
    """
    Side-by-side comparison of standard PPO (256x256) vs
    asymmetric PPO (deep actor 512/256/128, shallow critic 128/64).
    """
    fig, axes = plt.subplots(1,2,figsize=(16,6))

    # Left: training curves overlay
    ax = axes[0]
    best_std  = max(std_results,  key=lambda r: r["mean_reward"])
    best_asym = max(asym_results, key=lambda r: r["mean_reward"])
    for rw, label, col in [
        (best_std["episode_rewards"],  "Standard PPO (256×256)",           "#1D9E75"),
        (best_asym["episode_rewards"], "Asymmetric PPO (512/256/128 actor)", "#EF9F27"),
    ]:
        if len(rw)>=2:
            ax.plot(rw, alpha=0.15, color=col, linewidth=0.7)
            ax.plot(_smooth(rw), color=col, linewidth=2.0, label=label)
    ax.axhline(0, color="#888", linestyle="--", alpha=0.4)
    ax.set_xlabel("Episode"); ax.set_ylabel("Reward (smoothed)")
    ax.set_title("Training curve — best run each architecture")
    ax.legend(); ax.grid(True,alpha=0.2)

    # Right: mean reward across all 10 runs
    ax2 = axes[1]
    std_means  = [r["mean_reward"] for r in std_results]
    asym_means = [r["mean_reward"] for r in asym_results]
    runs       = [r["run"] for r in std_results]
    x          = np.arange(len(runs))
    w          = 0.35
    ax2.bar(x-w/2, std_means,  w, label="Standard PPO", color="#1D9E75", alpha=0.8)
    ax2.bar(x+w/2, asym_means, w, label="Asymmetric PPO",color="#EF9F27", alpha=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels([f"R{r}" for r in runs], fontsize=8)
    ax2.set_ylabel("Mean eval reward")
    ax2.set_title("Mean reward per run — standard vs asymmetric")
    ax2.legend(); ax2.grid(True,alpha=0.2,axis="y")

    plt.suptitle(
        "PPO Architecture Comparison\n"
        "Standard: symmetric 256×256  |  "
        "Asymmetric: deep actor (512/256/128) + shallow critic (128/64)",
        fontsize=11, fontweight="bold")
    plt.tight_layout()
    out = f"{DIR}/ppo_architecture_comparison.png"
    plt.savefig(out,dpi=150,bbox_inches="tight"); plt.close()
    print(f"  Saved → {out}")


def plot_convergence(all_results):
    fig, ax = plt.subplots(figsize=(13,6))
    for algo, results in all_results.items():
        best = max(results, key=lambda r: r["mean_reward"])
        rw   = best["episode_rewards"]
        if len(rw)<5: continue
        sm    = _smooth(rw,20)
        col   = COLORS.get(algo.upper(),"#888")
        ax.plot(sm, color=col, linewidth=2.0,
                label=f"{algo} Run {best['run']}  μ={best['mean_reward']:.4f}")
        # convergence marker at 90% of final value
        final  = sm[-1]
        target = final*0.90 if final>0 else final*1.10
        conv   = next((i for i,v in enumerate(sm) if v>=target), len(sm)-1)
        ax.axvline(conv, color=col, linestyle=":", linewidth=1.0, alpha=0.6)
    ax.axhline(0,color="#888",linestyle="--",linewidth=0.8,alpha=0.4)
    ax.set_xlabel("Episode"); ax.set_ylabel("Reward (20-ep moving average)")
    ax.set_title("Algorithm Convergence — Best Run per Algorithm\n"
                 "(Dotted lines: episode where 90% of final reward first reached)")
    ax.legend(); ax.grid(True,alpha=0.2)
    out = f"{DIR}/algorithm_comparison.png"
    plt.savefig(out,dpi=150,bbox_inches="tight"); plt.close()
    print(f"\n  Saved → {out}")


def plot_cumulative(all_results):
    fig, ax = plt.subplots(figsize=(13,6))
    for algo, results in all_results.items():
        best = max(results, key=lambda r: r["mean_reward"])
        rw   = best["episode_rewards"]
        if not rw: continue
        ax.plot(np.cumsum(rw), color=COLORS.get(algo.upper(),"#888"),
                linewidth=2.0, label=f"{algo} Run {best['run']}")
    ax.set_xlabel("Episode"); ax.set_ylabel("Cumulative reward")
    ax.set_title("Cumulative Reward — Best Run per Algorithm")
    ax.legend(); ax.grid(True,alpha=0.2)
    out = f"{DIR}/cumulative_rewards.png"
    plt.savefig(out,dpi=150,bbox_inches="tight"); plt.close()
    print(f"  Saved → {out}")


def save_table(algo_name, results):
    clean = [{k:v for k,v in r.items() if k!="episode_rewards"} for r in results]
    out   = f"{DIR}/{algo_name.lower()}_results.json"
    with open(out,"w") as f: json.dump(clean,f,indent=2)
    print(f"\n  {algo_name} results:")
    print(f"  {'Run':>3}  {'LR':>7}  {'γ':>5}  {'steps':>6}  {'MeanR':>8}  Note")
    print(f"  {'─'*65}")
    for r in clean:
        print(f"  {r['run']:>3}  {r['lr']:>7.0e}  {r['gamma']:>5.2f}  "
              f"{r['n_steps']:>6d}  {r['mean_reward']:>8.5f}  {r['note']}")
    best = max(clean,key=lambda x:x["mean_reward"])
    print(f"\n  Best: Run {best['run']}  mean={best['mean_reward']}")
    print(f"  Saved → {out}")

# Entry point
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--algo",      type=str, default="all",
                        help="all | ppo | ppo_asym | a2c | reinforce")
    parser.add_argument("--verbose",   type=int, default=1)
    args = parser.parse_args()

    config_map = {
        "PPO":       PPO_CONFIGS,
        "PPO_ASYM":  PPO_ASYM_CONFIGS,
        "A2C":       A2C_CONFIGS,
        "REINFORCE": REINFORCE_CONFIGS,
    }

    run_algos = (list(config_map.keys()) if args.algo.lower()=="all"
                 else [args.algo.upper()])

    all_results = {}
    std_results = asym_results = None

    for algo in run_algos:
        print(f"\n{'#'*65}")
        print(f"  Training {algo} — 10 configurations")
        print(f"{'#'*65}")
        results = []
        for cfg in config_map[algo]:
            results.append(train_algo(algo, cfg,
                           timesteps=args.timesteps, verbose=args.verbose))
        plot_curves(algo, results)
        plot_entropy(algo, results)
        save_table(algo, results)
        all_results[algo] = results
        if algo == "PPO":       std_results  = results
        if algo == "PPO_ASYM":  asym_results = results

    if std_results and asym_results:
        plot_ppo_architecture_comparison(std_results, asym_results)

    if len(all_results)>1:
        plot_convergence(all_results)
        plot_cumulative(all_results)

    print("\nPolicy gradient training complete.")