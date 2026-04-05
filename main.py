"""
main.py
Runs the best trained agent with full pygame GUI + verbose terminal output.
Auto-detects best model. Saves JSON summary for API integration.

Usage:
    python main.py                          (auto-detects best model)
    python main.py --algo ppo
    python main.py --algo ppo_asym
    python main.py --algo dqn
    python main.py --algo ppo --steps 252
    python main.py --delay 0.1             (slower for video recording)
"""

import os, sys, time, glob, json, argparse
import pygame
sys.path.insert(0, ".")
from environment.custom_env import PortfolioManagementEnv
import random

ACTION_LABELS = [
    "Buy AAPL","Buy MSFT","Buy GOOGL",
    "Sell AAPL","Sell MSFT","Sell GOOGL",
    "Rebalance","Concentrate","Hold"
]

MODEL_DIRS = {
    "dqn":      "models/dqn",
    "ppo":      "models/pg/ppo",
    "ppo_asym": "models/pg/ppo_asym",
    "a2c":      "models/pg/a2c",
    "reinforce":"models/pg/reinforce",
}


def find_best(algo):
    base = MODEL_DIRS.get(algo.lower())
    if not base: raise ValueError(f"Unknown algo: {algo}")
    for pat in [f"{base}/*/best_model.zip", f"{base}/*_final.zip"]:
        m = sorted(glob.glob(pat, recursive=True))
        if m: return m[0].replace(".zip","")
    return None


def load_model(algo, path):
    if algo.lower()=="dqn":
        from stable_baselines3 import DQN; return DQN.load(path)
    if algo.lower()=="a2c":
        from stable_baselines3 import A2C; return A2C.load(path)
    from stable_baselines3 import PPO; return PPO.load(path)


def run(algo="ppo", model_path=None, n_steps=252, delay=0.05):
    print("="*68)
    print(f"  Portfolio RL  —  TRAINED AGENT  ({algo.upper()})")
    print("="*68)

    if model_path is None:
        model_path = find_best(algo)

    using_random = False
    if model_path and os.path.exists(model_path+".zip"):
        model = load_model(algo, model_path)
        print(f"\n  Model    : {model_path}.zip")
    else:
        print(f"\n  [WARNING] No model found for {algo.upper()}.")
        print("  Run training first. Using random agent for GUI demo.")
        model = None; using_random = True

    env  = PortfolioManagementEnv(render_mode="human")
    import random
    seed = random.randint(0, 9999)
    print(f"  Episode seed : {seed}")
    obs, info = env.reset(seed=seed)

    print(f"  Algorithm: {algo.upper()}"
          f"{'  (RANDOM — no model)' if using_random else ''}")
    print(f"  Obs dim  : {env.observation_space.shape[0]}")
    print(f"  Actions  : {env.action_space.n}")
    print(f"  Capital  : ${env.INITIAL_CAPITAL:,.2f}")
    print(f"  Assets   : {env.ASSET_NAMES}")
    print(f"\n{'─'*68}")
    print(f"  {'Step':>5}  {'Action':<14}  {'Reward':>11}  {'Portfolio':>12}  {'Return':>8}")
    print(f"{'─'*68}")

    total_reward  = 0.0
    action_counts = [0]*env.action_space.n
    peak          = env.INITIAL_CAPITAL

    for step in range(n_steps):
        if model:
            action,_ = model.predict(obs, deterministic=True)
            action   = int(action)
        else:
            action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)
        if env.renderer:
            env.renderer.log_action(step, action, reward)

        total_reward += reward
        action_counts[action] += 1
        peak = max(peak, info["portfolio_value"])

        if step % 5 == 0:
            print(f"  {step:>5}  {ACTION_LABELS[action]:<14}  "
                  f"{reward:>+11.5f}  "
                  f"${info['portfolio_value']:>11,.2f}  "
                  f"{info['total_return']:>+7.2f}%")

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                _save_json(algo,step,env,total_reward,peak,action_counts)
                env.close(); return

        time.sleep(delay)
        if terminated or truncated:
            print(f"\n  {'Drawdown limit' if terminated else 'Episode complete'}  (step {step})")
            break

    # Summary
    fv   = env.portfolio_value
    ret  = (fv/env.INITIAL_CAPITAL-1)*100
    mdd  = (peak-min(env.value_history))/peak*100 if len(env.value_history)>1 else 0

    print(f"\n{'='*68}")
    print(f"  PERFORMANCE SUMMARY  —  {algo.upper()}")
    print(f"{'='*68}")
    print(f"  Steps         : {step+1}")
    print(f"  Initial       : ${env.INITIAL_CAPITAL:>12,.2f}")
    print(f"  Final         : ${fv:>12,.2f}")
    print(f"  Total return  : {ret:>+.2f}%")
    print(f"  Total reward  : {total_reward:>+.5f}")
    print(f"  Max drawdown  : {mdd:.2f}%")
    print(f"\n  Final weights:")
    for n,w in zip(env.ASSET_NAMES, env.weights):
        bar = "█"*int(float(w)*30)
        print(f"    {n}  {float(w)*100:5.1f}%  {bar}")
    print(f"\n  Action distribution:")
    for i,(lbl,cnt) in enumerate(zip(ACTION_LABELS,action_counts)):
        pct = cnt/max(1,step+1)*100
        print(f"    [{i}] {lbl:<14}: {cnt:>4}  ({pct:.1f}%)")

    _save_json(algo, step+1, env, total_reward, peak, action_counts)

    print("\n  Close the pygame window to exit.")
    running=True
    while running:
        for e in pygame.event.get():
            if e.type==pygame.QUIT: running=False
        if env.renderer: env.renderer.render()
        pygame.time.wait(50)
    env.close()


def _save_json(algo, steps, env, total_reward, peak, action_counts):
    os.makedirs("models",exist_ok=True)
    fv  = env.portfolio_value
    ret = (fv/env.INITIAL_CAPITAL-1)*100
    mdd = (peak-min(env.value_history))/peak*100 if len(env.value_history)>1 else 0
    out = {
        "algorithm":      algo.upper(),
        "assets":         env.ASSET_NAMES,
        "steps":          steps,
        "initial_capital":env.INITIAL_CAPITAL,
        "final_value":    round(fv,2),
        "total_return_pct":round(ret,4),
        "total_reward":   round(total_reward,5),
        "max_drawdown_pct":round(mdd,4),
        "final_weights":  {n:round(float(w),4) for n,w in zip(env.ASSET_NAMES,env.weights)},
        "action_counts":  {ACTION_LABELS[i]:action_counts[i] for i in range(len(ACTION_LABELS))},
    }
    with open("models/last_run_summary.json","w") as f:
        json.dump(out,f,indent=2)
    print(f"\n  JSON summary → models/last_run_summary.json  (API-ready)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo",  type=str,   default="ppo")
    parser.add_argument("--model", type=str,   default=None)
    parser.add_argument("--steps", type=int,   default=252)
    parser.add_argument("--delay", type=float, default=0.05)
    args = parser.parse_args()
    run(algo=args.algo, model_path=args.model,
        n_steps=args.steps, delay=args.delay)