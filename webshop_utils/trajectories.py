from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ExpertTrajectory:
    goal: str
    actions: List[str]
    metadata: Dict[str, Any]


def load_expert_trajectories_hf(
    name: str = "lclan/webshop_expert_trajectories",
    split: str = "train",
    limit: Optional[int] = None,
) -> List[ExpertTrajectory]:
    """
    Fallback when the interactive WebShop environment isn't available.
    Loads expert trajectories from HuggingFace datasets.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as e:  # noqa: BLE001
        raise ImportError("Please install datasets: pip install datasets") from e

    ds = load_dataset(name, split=split)
    out: List[ExpertTrajectory] = []
    for ex in ds:
        goal = ex.get("instruction") or ex.get("goal") or ex.get("query")
        if goal is None:
            continue
        # Common keys: 'traj' (list of dicts), or 'actions' list.
        actions: List[str] = []
        if isinstance(ex.get("actions"), list):
            actions = [str(a) for a in ex["actions"]]
        elif isinstance(ex.get("traj"), list):
            for step in ex["traj"]:
                if isinstance(step, dict) and "action" in step:
                    actions.append(str(step["action"]))
        out.append(ExpertTrajectory(goal=str(goal), actions=actions, metadata=dict(ex)))
        if limit is not None and len(out) >= limit:
            break
    return out

