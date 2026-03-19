#!/usr/bin/env python
# coding=utf-8

import argparse
import os
from typing import List, Optional, Tuple

import numpy as np

from agent.policy import HfPolicy
from agent.ppo import PpoBatchItem, TrlPpoUpdater
from agent.rollout import Trajectory, rollout_one_episode
from dvrl.dvrl_rl import DvrlRl, DvrlRlConfig
from webshop_utils.env import WebShopEnv
from webshop_utils.goals import GoalExample, iter_goals, try_load_upstream_goals
from webshop_utils.trajectories import load_expert_trajectories_hf
from tqdm import tqdm

"""
DVRL(Agent)项目数据流向解释:

1. 目标与初始化 (Goals & Initialization)
-------------------------------------
- 项目启动时，会从`webshop_utils/goals.py`加载WebShop任务目标（GoalExample），作为每个episode的输入目标。
- 同时初始化WebShop环境(`WebShopEnv`)和基于transformer的策略模型(`HfPolicy`)。
- PPO算法相关的updater(`TrlPpoUpdater`)和DVRL元学习器(`DvrlRl`)也会被实例化。

2. 轨迹采集 (Trajectory Collection)
-------------------------------
- 通过`collect_trajectories`函数，按目标分别运行智能体(policy)与环境(env)交互，执行rollout生成若干轨迹(Trajectory)。
- Trajectory由若干步骤(TrajectoryStep)组成，每个step包括agent观测到的prompt、model生成的action、奖励、结束符、token-level特征等。
- 这些轨迹构成了策略训练的批次数据（on-policy方式）。

3. 特征提取 (Feature Extraction)
----------------------------
- 每条Trajectory通过`.to_feature_vector()`方法变换为数值特征数组，包括累计奖励、成功标志、轨迹长度、平均logprob与熵等DVRL用于数据加权的特征。

4. DVRL元学习权重计算 (DVRL Meta-Weight Update)
---------------------------------------
- DVRL模块(`DvrlRl`)输入当前批次的轨迹特征和PPO训练反馈，学习每条轨迹的权重。
- 利用这些权重衡量哪些训练数据在本轮策略学习中最有价值，动态调整采样概率或数据权重。

5. 策略更新 (Policy Update)
--------------------------
- 根据DVRL输出的轨迹权重，调整PPO损失函数(有加权机制)。
- 批量（或分mini-batch）优化HfPolicy参数。
- DVRL自身也以元学习形式持续优化，使其权重分配策略更有效。

6. 验证与迭代 (Validation & Iteration)
-------------------------------
- 每个外层迭代后，agent在验证集（dev或test）上采集轨迹评估性能。
- 再循环回步骤2，持续迭代采集、加权、训练和验证，直至终止条件。

7. 离线/专家轨迹支持 (Offline/Expert Support)
--------------------------------------
- 可支持从HF存储加载专家演示轨迹（offline_hf），补充数据来源，便于冷启动或结果对比。

**小结:**
项目的数据流向为："目标输入 → 环境/智能体交互采集轨迹 → 提取特征 → DVRL/权重更新 → 按权重PPO训练 → 验证评估 → 下一轮迭代"。

每一环环环相扣，DVRL充当元学习数据采样与加权专家，智能体策略学习过程得到强化或加速收敛。
"""

"""
python train_webshop_dvrl_agent.py   --model_name gpt2   --device cuda   --outer_iters 3   --train_episodes_per_iter 8   --val_episodes 4 2>log.txt
"""


def parse_args():
    p = argparse.ArgumentParser("WebShop LLM-Agent PPO with DVRL trajectory weighting")
    p.add_argument("--model_name", type=str, default="gpt2")
    p.add_argument("--device", type=str, default="cuda")

    p.add_argument("--outer_iters", type=int, default=3)
    p.add_argument("--inner_iters", type=int, default=3)
    p.add_argument("--train_episodes_per_iter", type=int, default=8)
    p.add_argument("--val_episodes", type=int, default=4)
    p.add_argument("--max_steps", type=int, default=30)

    p.add_argument("--ppo_lr", type=float, default=1e-6)
    p.add_argument("--ppo_batch_size", type=int, default=4)
    p.add_argument("--ppo_minibatch_size", type=int, default=2)

    p.add_argument("--dvrl_hidden_dim", type=int, default=128)
    p.add_argument("--dvrl_layer_num", type=int, default=3)
    p.add_argument("--dvrl_lr", type=float, default=1e-3)
    p.add_argument("--dvrl_threshold", type=float, default=0.9)

    p.add_argument("--webshop_root", type=str, default="/data/dvrl_pytorch/external/WebShop")
    p.add_argument("--split_train", type=str, default="train")
    p.add_argument("--split_val", type=str, default="test")

    p.add_argument("--offline_hf", action="store_true", help="Use HF expert trajectories as fallback input") 
    p.add_argument("--offline_limit", type=int, default=64)

    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _safe_make_env(webshop_root: str, split: str, max_steps: int):
    if webshop_root.strip():
        return WebShopEnv(webshop_root=webshop_root, split=split, max_steps=max_steps)
    return WebShopEnv(split=split, max_steps=max_steps)


def collect_trajectories(env: WebShopEnv, policy: HfPolicy, goals: List[GoalExample], n: int) -> List[Trajectory]:
    """
    从给定的WebShop环境和目标列表中，利用指定policy收集n条轨迹（每条轨迹为一个episode）。

    - 对goals中的每个goal（任务/目标），运行policy完成一次rollout，收集轨迹。
    - 如果goals数量不足n，则循环复用goals，直到收集够n条轨迹。

    参数:
        env: WebShopEnv对象，代表交互的环境。
        policy: HfPolicy对象，负责生成动作。
        goals: 目标（任务说明）列表，每个目标指导一次episode。
        n: 需要收集的轨迹数量。

    返回:
        trajs: 长度为n的Trajectory对象列表。
    """
    trajs: List[Trajectory] = []
    # 遍历目标，收集每个goal对应的一条trajectory
    for i, goal in enumerate(iter_goals(goals)):
        trajs.append(rollout_one_episode(env=env, policy=policy, goal=goal))
        if len(trajs) >= n:
            break
    # 如果目标数量不足够n，循环复用goals，直到收集够n条轨迹
    if len(trajs) < n:
        j = 0
        while len(trajs) < n and goals:
            trajs.append(rollout_one_episode(env=env, policy=policy, goal=goals[j % len(goals)].goal))
            j += 1
    return trajs



def eval_policy(env: WebShopEnv, policy: HfPolicy, goals: List[GoalExample], n: int) -> float:
    trajs = collect_trajectories(env, policy, goals, n)
    returns = [t.total_reward for t in trajs]
    return float(np.mean(returns)) if returns else 0.0


def build_ppo_items(trajs: List[Trajectory], weights: np.ndarray) -> List[PpoBatchItem]:
    items: List[PpoBatchItem] = []
    for t, w in zip(trajs, weights.tolist()):
        # Use per-step rewards; keep it simple by assigning the env reward to each step.
        for s in t.steps:
            items.append(PpoBatchItem(query=s.prompt, response=s.response, reward=float(s.reward), weight=float(w)))
    return items



# def train_ppo_from_scratch(args, env_train, train_goals)
#     policy = HfPolicy(model_name=args.model_name, device=args.device)
#     print("loading model...")
#     model, tokenizer = policy.get_model_and_tokenizer()
#     ppo = TrlPpoUpdater(
#         model=model,
#         tokenizer=tokenizer,
#         learning_rate=args.ppo_lr,
#         batch_size=args.ppo_batch_size,
#         mini_batch_size=args.ppo_minibatch_size,
#     )
#     for it in range(args.inner_iters):
        
#         trajs = collect_trajectories(env_train, policy, train_goals, args.train_episodes_per_iter)




def main():
    args = parse_args()
    np.random.seed(args.seed)

    policy = HfPolicy(model_name=args.model_name, device=args.device)
    print("loading model...")
    model, tokenizer = policy.get_model_and_tokenizer()
    ppo = TrlPpoUpdater(
        model=model,
        tokenizer=tokenizer,
        learning_rate=args.ppo_lr,
        batch_size=args.ppo_batch_size,
        mini_batch_size=args.ppo_minibatch_size,
        device=args.device
    )

    dvrl = DvrlRl(
        cfg=DvrlRlConfig(
            input_dim=5,  # rollout.Trajectory.to_feature_vector() length
            hidden_dim=args.dvrl_hidden_dim,
            layer_num=args.dvrl_layer_num,
            learning_rate=args.dvrl_lr,
            threshold=args.dvrl_threshold,
        ),
        device=args.device,
    )

    baseline_val: Optional[float] = None

    if args.offline_hf:
        expert = load_expert_trajectories_hf(limit=args.offline_limit)
        print(f"[offline] loaded {len(expert)} expert trajectories from HF.")
        print("This mode is only for data-pipeline smoke testing; interactive env PPO is recommended.")
        return

    env_train = _safe_make_env(args.webshop_root, split=args.split_train, max_steps=args.max_steps)
    env_val = _safe_make_env(args.webshop_root, split=args.split_val, max_steps=args.max_steps)

    # Best-effort goals from upstream dataset.
    train_goals = try_load_upstream_goals(args.split_train, webshop_root=args.webshop_root or None)
    val_goals = try_load_upstream_goals(args.split_val, webshop_root=args.webshop_root or None)
    
    # PPO
    baseline = ppo.update()


    for it in tqdm(range(args.outer_iters)):
        
        trajs = collect_trajectories(env_train, policy, train_goals, args.train_episodes_per_iter) #no_grad
        
        feats = np.stack([t.to_feature_vector() for t in trajs], axis=0)

        probs = dvrl.estimate(feats)
        sel = dvrl.sample_selection(probs)
        weights = probs  # soft weighting for PPO reward scaling
        
        ppo_items = build_ppo_items(trajs, weights=weights)
        
        if ppo_items:
            
            stats = ppo.update(ppo_items)
            
        else:
            stats = {}

        val_return = eval_policy(env_val, policy, val_goals, args.val_episodes)
        print("=============================================")
        if baseline_val is None:
            baseline_val = val_return
        reward = float(val_return - baseline_val)

        dvrl_loss = dvrl.update(probs=probs, selection=sel, reward=reward)

        print(
            f"[iter {it}] val_return={val_return:.4f} baseline={baseline_val:.4f} "
            f"dvrl_reward={reward:.4f} dvrl_loss={dvrl_loss:.4f} "
            f"p(mean)={float(np.mean(probs)):.3f} p(max)={float(np.max(probs)):.3f}"
        )
        if stats:
            # Print a small subset of stats keys to avoid noise.
            keys = ["objective/kl", "ppo/returns/mean", "ppo/policy/entropy"]
            shown = {k: float(stats[k]) for k in keys if k in stats}
            if shown:
                print(f"  ppo_stats={shown}")


if __name__ == "__main__":
    main()

