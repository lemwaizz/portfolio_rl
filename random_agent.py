"""
random_agent.py
Runs the Portfolio Management environment with PURELY RANDOM actions.
No model. No training. Satisfies rubric: "static file showing the agent
taking random actions without a model."

Also used to:
    1. Verify custom_env.py and rendering.py work
    2. Record the GUI section of the video submission
    3. Demonstrate all 9 actions are reachable

Usage:
    python random_agent.py
    python random_agent.py --steps 400 --delay 0.04
"""

import sys, time, argparse
import pygame
sys.path.insert(0, ".")
from environment.custom_env import PortfolioManagementEnv

ACTION_LABELS = [
    "Buy AAPL","Buy MSFT","Buy GOOGL",
    "Sell AAPL","Sell MSFT","Sell GOOGL",
    "Rebalance","Concentrate","Hold"
]


def run(n_steps=400, delay=0.04):
    print("="*65)
    print("  Portfolio Management  —  RANDOM AGENT DEMO")
    print("  No model · Random actions · GUI verification")
    print("="*65)

    env  = PortfolioManagementEnv(render_mode="human")
    obs, info = env.reset(seed=42)

    print(f"\nEnvironment:")
    print(f"  Obs shape    : {env.observation_space.shape}")
    print(f"  Actions      : {env.action_space.n}  {ACTION_LABELS}")
    print(f"  Capital      : ${env.INITIAL_CAPITAL:,.2f}")
    print(f"  Assets       : {env.ASSET_NAMES}")
    print(f"\n{'─'*65}")
    print(f"  {'Step':>5}  {'Action':<14}  {'Reward':>10}  {'Portfolio':>12}  {'Return':>8}")
    print(f"{'─'*65}")

    total_reward  = 0.0
    action_counts = [0]*env.action_space.n

    for step in range(n_steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        if env.renderer:
            env.renderer.log_action(step, action, reward)

        total_reward += reward
        action_counts[action] += 1

        if step % 10 == 0:
            print(f"  {step:>5}  {ACTION_LABELS[action]:<14}  "
                  f"{reward:>+10.5f}  "
                  f"${info['portfolio_value']:>11,.2f}  "
                  f"{info['total_return']:>+7.2f}%")

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                env.close(); return

        time.sleep(delay)

        if terminated or truncated:
            print(f"\n  Episode ended step {step} — resetting...\n")
            obs, info = env.reset()

    print(f"\n{'='*65}")
    print(f"  SUMMARY")
    print(f"{'='*65}")
    print(f"  Steps        : {n_steps}")
    print(f"  Total reward : {total_reward:+.5f}")
    print(f"  Portfolio    : ${env.portfolio_value:,.2f}")
    print(f"  Return       : {(env.portfolio_value/env.INITIAL_CAPITAL-1)*100:+.2f}%")
    print(f"\n  Action distribution (all 9 should appear):")
    for i,(lbl,cnt) in enumerate(zip(ACTION_LABELS,action_counts)):
        bar = "█"*int(cnt/max(n_steps,1)*50)
        print(f"    [{i}] {lbl:<14}: {cnt:>4}  {bar}")

    print("\nClose pygame window to exit.")
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT: running=False
        if env.renderer: env.renderer.render()
        pygame.time.wait(50)
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int,   default=400)
    parser.add_argument("--delay", type=float, default=0.04)
    args = parser.parse_args()
    run(n_steps=args.steps, delay=args.delay)