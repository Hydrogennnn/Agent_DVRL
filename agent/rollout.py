from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from agent.policy import HfPolicy
from webshop_utils.env import WebShopEnv


@dataclass
class TrajectoryStep:
    prompt: str
    response: str
    reward: float
    done: bool
    logprob_mean: float
    entropy_mean: float


@dataclass
class Trajectory:
    goal: str
    steps: List[TrajectoryStep]
    total_reward: float
    success: float

    def to_feature_vector(self) -> np.ndarray:
        """
        Compact numeric features for DVRL.
        Shape: [F]
        """
        length = len(self.steps)
        lp = np.mean([s.logprob_mean for s in self.steps]) if length else 0.0
        ent = np.mean([s.entropy_mean for s in self.steps]) if length else 0.0
        rew = self.total_reward
        succ = self.success
        return np.asarray([rew, succ, float(length), float(lp), float(ent)], dtype=np.float32)


def rollout_one_episode(
    env: WebShopEnv,
    policy: HfPolicy,
    goal: str,
    max_steps: Optional[int] = None,
) -> Trajectory:
    # 数据流向讲解:
    # rollout_one_episode函数是 agent 与 WebShop 环境交互的入口。核心数据流步骤如下:
    # 1. 首先调用 env.reset(goal)，重置环境并设定目标，获得初始 observation（obs）。
    # 2. 进入主循环，每一轮 step:
    #    - 组装 policy prompt，内容包括 goal、当前 observation 和历史对话（history_lines）。
    #    - policy.generate_action 接收 prompt，生成 agent 的动作（action），并统计动作 token 的平均 logprob 和熵用于后续统计。
    #    - 将该动作送入 env.step(action)，环境返回: 新 observation（observation）、reward、done 标志和 info。
    #    - 更新历史（history_lines），添加本次 action 和观察信息，形成下一步决策的上下文。
    #    - 构造 TrajectoryStep，存储每一步的 prompt、response（action）、reward、done、logprob_mean、entropy_mean。
    #    - 累计 total_reward，如果 done=True（任务完成或超出步数），提前退出循环。
    # 3. 循环结束后，统计完整 episode 的数据:
    #    - Heuristic success 标志: 只要累计 total_reward > 0，则认为 agent 本轮达标（success=1.0）。
    #    - 返回 Trajectory: 包含本 episode 的目标 goal、全部步骤 steps、累计奖励 total_reward、成功标志 success。
    #
    # 这种数据流形式实现了 RL 中的: "目标输入 → (环境/智能体)实时交互采样步骤 → 环节统计与封装 → (上游)策略训练算法"
    obs = env.reset(goal)
    history_lines: List[str] = []
    steps: List[TrajectoryStep] = []
    total_reward = 0.0

    for _t in range(max_steps or env.max_steps):
        history = "\n".join(history_lines[-8:])  # keep prompt bounded
        prompt = policy.format_prompt(goal=goal, observation=obs, history=history)
        print("prompt",prompt)
        out = policy.generate_action(goal=goal, observation=obs, history=history)
        action = out.action_text
        step = env.step(action)

        history_lines.append(f"Action: {action}")
        history_lines.append(f"Obs: {step.observation[:500]}")

        steps.append(
            TrajectoryStep(
                prompt=prompt,
                response=action,
                reward=step.reward,
                done=step.done,
                logprob_mean=out.logprob_mean,
                entropy_mean=out.entropy_mean,
            )
        )
        total_reward += float(step.reward)
        obs = step.observation
        if step.done:
            break

    # Heuristic success: if total_reward > 0, treat as success for now.
    success = 1.0 if total_reward > 0 else 0.0
    return Trajectory(goal=goal, steps=steps, total_reward=total_reward, success=success)

