import json
import os
from dataclasses import dataclass
from typing import Iterable, List, Optional


@dataclass(frozen=True)
class GoalExample:
    """表示 WebShop 目标（任务、指令或查询）的数据类。"""
    goal: str  # 目标文本，描述要在WebShop环境中实现的任务。


def _default_webshop_root() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(__file__)), "external", "WebShop")


def load_goals_jsonl(path: str, limit: Optional[int] = None) -> List[GoalExample]:
    goals: List[GoalExample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            goal = obj.get("goal") or obj.get("instruction") or obj.get("query")
            if goal is None:
                raise ValueError(f"Goal field not found in line: {line[:200]}")
            goals.append(GoalExample(goal=str(goal)))
            if limit is not None and len(goals) >= limit:
                break
    return goals


def try_load_upstream_goals(split: str, webshop_root: Optional[str] = None) -> List[GoalExample]:
    """
    Best-effort loader for upstream WebShop goal files. The exact file names
    can vary by version, so this function tries common locations.
    """
    root = webshop_root or _default_webshop_root()
    candidates = [
        os.path.join(root, "data", f"{split}.jsonl"),
        os.path.join(root, "data", "splits", f"{split}.jsonl"),
        os.path.join(root, "data", "goals", f"{split}.jsonl"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return load_goals_jsonl(p)
    raise FileNotFoundError(
        f"Could not find upstream goals for split={split}. "
        f"Tried: {candidates}. You may need to create your own goals jsonl."
    )


def iter_goals(goals: List[GoalExample]) -> Iterable[str]:
    for g in goals:
        yield g.goal

