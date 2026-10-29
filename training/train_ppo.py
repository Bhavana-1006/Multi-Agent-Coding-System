import os
import sys
import json
import argparse
from typing import Optional

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gymnasium as gym
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from orchestrator.rl_orchestrator import MultiAgentCodingEnv
from training.benchmark_loader import load_local_benchmark

def mask_fn(env: gym.Env):
    return env.get_action_mask()

def train(
    total_timesteps: int = 10000,
    save_dir: str = "training/models",
    mode: str = "cached",
    simulated: Optional[bool] = None
):
    os.makedirs(save_dir, exist_ok=True)
    
    # Backward compatibility if simulated flag is passed directly
    if simulated is not None:
        mode = "simulated" if simulated else "live"
        
    is_simulated = (mode == "simulated")
    is_cached = (mode == "cached")
    
    try:
        problems = load_local_benchmark("train")
    except Exception:
        problems = None

    print(f"Initializing MultiAgentCodingEnv (mode='{mode}', simulated={is_simulated}, cached={is_cached}) with {len(problems) if problems else 3} problems...")
    env = MultiAgentCodingEnv(problems=problems, max_steps=8, simulated=is_simulated, cached=is_cached)
    env = ActionMasker(env, mask_fn)
    
    # MaskablePPO integrates action masking into policy training, unlike standard PPO where masks are only applied post-hoc at inference
    print("Setting up MaskablePPO Policy Network (Actor-Critic MLP)...")
    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=0.001,
        n_steps=64,
        batch_size=32,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01,
        verbose=1,
    )
    
    print(f"Training MaskablePPO Orchestrator for {total_timesteps} timesteps...")
    model.learn(total_timesteps=total_timesteps)
    
    model_path = os.path.join(save_dir, "ppo_orchestrator.zip")
    model.save(model_path)
    print(f"\n[Success] Trained MaskablePPO Policy saved to: {model_path}")
    
    return model, env

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MaskablePPO RL Orchestrator")
    parser.add_argument("--timesteps", type=int, default=3000, help="Total environment steps for training")
    parser.add_argument("--save_dir", type=str, default="training/models", help="Save directory")
    parser.add_argument("--mode", choices=["simulated", "cached", "live"], default="cached", help="Training mode")
    args = parser.parse_args()
    
    train(total_timesteps=args.timesteps, save_dir=args.save_dir, mode=args.mode)
