import os
import sys
import json
import argparse
from typing import Optional

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import gymnasium as gym
import torch.nn as nn
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from orchestrator.rl_orchestrator import MultiAgentCodingEnv
from training.benchmark_loader import load_local_benchmark
from utils.config import get_section

_TRAIN_CFG = get_section("training")
_ORCH_CFG = get_section("orchestrator")
_ACTIVATION_MAP = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
}

def mask_fn(env: gym.Env):
    return env.get_action_mask()

def train(
    total_timesteps: Optional[int] = None,
    save_dir: Optional[str] = None,
    mode: Optional[str] = None,
    simulated: Optional[bool] = None
):
    total_timesteps = int(total_timesteps if total_timesteps is not None else _TRAIN_CFG.get("total_timesteps", 3000))
    save_dir = str(save_dir if save_dir is not None else _TRAIN_CFG.get("save_dir", "training/models"))
    mode = str(mode if mode is not None else _TRAIN_CFG.get("mode", "cached"))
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
    max_steps = int(_ORCH_CFG.get("max_steps", 8))
    env = MultiAgentCodingEnv(problems=problems, max_steps=max_steps, simulated=is_simulated, cached=is_cached)
    env = ActionMasker(env, mask_fn)
    
    # MaskablePPO integrates action masking into policy training, unlike standard PPO where masks are only applied post-hoc at inference
    print("Setting up MaskablePPO Policy Network (Actor-Critic MLP)...")
    act_name = str(_TRAIN_CFG.get("activation_fn", "Tanh")).lower()
    activation_fn = _ACTIVATION_MAP.get(act_name, nn.Tanh)
    net_arch = list(_TRAIN_CFG.get("net_arch", [64, 64]))
    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=float(_TRAIN_CFG.get("learning_rate", 0.001)),
        n_steps=int(_TRAIN_CFG.get("n_steps", 64)),
        batch_size=int(_TRAIN_CFG.get("batch_size", 32)),
        n_epochs=int(_TRAIN_CFG.get("n_epochs", 10)),
        gamma=float(_TRAIN_CFG.get("gamma", 0.99)),
        gae_lambda=float(_TRAIN_CFG.get("gae_lambda", 0.95)),
        clip_range=float(_TRAIN_CFG.get("clip_range", 0.2)),
        ent_coef=float(_TRAIN_CFG.get("ent_coef", 0.01)),
        vf_coef=float(_TRAIN_CFG.get("vf_coef", 0.5)),
        policy_kwargs=dict(
            net_arch=net_arch,
            activation_fn=activation_fn,
        ),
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
    parser.add_argument("--timesteps", type=int, default=int(_TRAIN_CFG.get("total_timesteps", 3000)), help="Total environment steps for training")
    parser.add_argument("--save_dir", type=str, default=str(_TRAIN_CFG.get("save_dir", "training/models")), help="Save directory")
    parser.add_argument("--mode", choices=["simulated", "cached", "live"], default=str(_TRAIN_CFG.get("mode", "cached")), help="Training mode")
    args = parser.parse_args()
    
    train(total_timesteps=args.timesteps, save_dir=args.save_dir, mode=args.mode)
