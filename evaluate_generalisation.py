"""
evaluate_generalisation.py
Trains on 80% of price data, evaluates on the remaining 20%.
Generates the generalisation test plot required by the rubric.

Run after training:
    python evaluate_generalisation.py

Saves:
    models/pg/generalisation_test.png
    models/pg/generalisation_results.json
"""

import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, A2C, DQN
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
import glob

sys.path.insert(0, ".")
from environment.custom_env import PortfolioManagementEnv

MODELS = {
    "PPO":      ("PPO",  "models/pg/ppo"),
    "PPO_ASYM": ("PPO",  "models/pg/ppo_asym"),
    "A2C":      ("A2C",  "models/pg/a2c"),
    "REINFORCE":("PPO",  "models/pg/reinforce"),
    "DQN":      ("DQN",  "models/dqn"),
}


def find_best(base_dir):
    for pattern in [f"{base_dir}/*/best_model.zip",
                    f"{base_dir}/*_final.zip"]:
        m = glob.glob(pattern, recursive=True)
        if m: return m[0].replace(".zip","")
    return None


def load(cls_name, path):
    if cls_name=="DQN": return DQN.load(path)
    if cls_name=="A2C": return A2C.load(path)
    return PPO.load(path)


def run():
    env_full = PortfolioManagementEnv()
    prices   = env_full.price_data
    split    = int(len(prices)*0.8)
    train_p  = prices[:split]
    test_p   = prices[split:]

    print(f"Price data : {len(prices)} days total")
    print(f"Train      : {len(train_p)} days  (80%)")
    print(f"Test       : {len(test_p)}  days  (20%  — unseen)")
    print()

    results = {}
    for algo,(cls,base) in MODELS.items():
        path = find_best(base)
        if path is None:
            print(f"  {algo}: model not found — skip"); continue
        try:
            model     = load(cls, path)
            train_env = Monitor(PortfolioManagementEnv(price_data=train_p))
            test_env  = Monitor(PortfolioManagementEnv(price_data=test_p))
            tmr, tsr  = evaluate_policy(model, train_env, n_eval_episodes=20)
            emr, esr  = evaluate_policy(model, test_env,  n_eval_episodes=20)
            results[algo] = {"train_mean":round(tmr,4),"train_std":round(tsr,4),
                             "test_mean":round(emr,4), "test_std":round(esr,4)}
            print(f"  {algo:<12}: train={tmr:+.4f}±{tsr:.4f}  "
                  f"test={emr:+.4f}±{esr:.4f}  "
                  f"gap={abs(tmr-emr):.4f}")
            train_env.close(); test_env.close()
        except Exception as ex:
            print(f"  {algo}: {ex}")

    if not results: return

    # Save JSON
    out_json = "models/pg/generalisation_results.json"
    with open(out_json,"w") as f: json.dump(results,f,indent=2)
    print(f"\nSaved → {out_json}")

    # Plot
    algos = list(results.keys())
    tv    = [results[a]["train_mean"] for a in algos]
    ev    = [results[a]["test_mean"]  for a in algos]
    ts    = [results[a]["train_std"]  for a in algos]
    es    = [results[a]["test_std"]   for a in algos]
    x     = np.arange(len(algos))
    w     = 0.35

    fig, ax = plt.subplots(figsize=(11,6))
    ax.bar(x-w/2, tv, w, yerr=ts, label="Train set", color="#1D9E75",
           alpha=0.8, capsize=4)
    ax.bar(x+w/2, ev, w, yerr=es, label="Test set",  color="#378ADD",
           alpha=0.8, capsize=4)
    ax.set_xticks(x); ax.set_xticklabels(algos, fontsize=10)
    ax.set_ylabel("Mean reward  (± std)")
    ax.set_title("Generalisation Test — Train vs Unseen Test Set\n"
                 "Small gap = agent generalises well; large gap = overfitting")
    ax.legend(fontsize=10); ax.grid(True,alpha=0.2,axis="y")
    ax.axhline(0, color="#888", linestyle="--", alpha=0.4)

    # Annotate gap
    for i,(a,t,e) in enumerate(zip(algos,tv,ev)):
        gap = abs(t-e)
        ax.text(i, max(t,e)+0.02, f"gap\n{gap:.3f}",
                ha="center", va="bottom", fontsize=8, color="#E24B4A")

    plt.tight_layout()
    out = "models/pg/generalisation_test.png"
    plt.savefig(out,dpi=150,bbox_inches="tight"); plt.close()
    print(f"Saved → {out}")


if __name__ == "__main__":
    run()