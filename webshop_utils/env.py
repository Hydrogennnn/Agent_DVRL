import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass
class StepResult:
    observation: str
    reward: float
    done: bool
    info: Dict[str, Any]


class WebShopEnv:
    """
    Minimal wrapper around the upstream WebShop environment.

    This repo does NOT vendor WebShop. You must download it first:
      bash webshop_utils/download_webshop.sh small

    Then ensure the upstream repo is importable (we do this by default by
    injecting external/WebShop into sys.path).
    """

    def __init__(
        self,
        webshop_root: Optional[str] = None,
        split: str = "train",
        max_steps: int = 50,
        **kwargs: Any,
    ):
        self.webshop_root = webshop_root
        self.split = split
        self.max_steps = max_steps
        self.kwargs = kwargs

        self._env = self._make_env()

    # def _make_env(self):
    #     if not os.path.isdir(self.webshop_root):
    #         raise FileNotFoundError(
    #             f"WebShop repo not found at {self.webshop_root}. "
    #             f"Run: bash webshop_utils/download_webshop.sh small"
    #         )

    #     if self.webshop_root not in sys.path:
    #         sys.path.insert(0, self.webshop_root)
    #     sys.path.insert(0, os.path.join(self.webshop_root, "web_agent_site"))
    #     print(f"Insert path: {os.path.join(self.webshop_root, 'web_agent_site')}")
    #     # Upstream API location may change; we try a few common import paths.
    #     import_errors = []
    #     candidates = [
    #         ("webshop", "WebShop"),  # some forks expose a package
    #         ("web_agent_site.envs.webshop_env", "WebShopEnv"),
    #         ("web_agent_site.envs", "WebShopEnv"),
    #     ]
    #     for mod, attr in candidates:
    #         try:
    #             m = __import__(mod, fromlist=[attr])
    #             cls = getattr(m, attr)
    #             return cls(split=self.split, max_steps=self.max_steps, **self.kwargs)
    #         except Exception as e:  # noqa: BLE001
    #             import_errors.append((mod, attr, repr(e)))

    #     detail = "\n".join([f"- {m}.{a}: {err}" for m, a, err in import_errors])
    #     raise ImportError(
    #         "Failed to import upstream WebShop environment. "
    #         "Please ensure external/WebShop is the official repo and its python deps are installed.\n"
    #         f"Tried:\n{detail}"
    #     )
    def _make_env(self):
        import sys
        env_path = os.path.join(self.webshop_root)
        print("env_path", env_path)
        if env_path not in sys.path:
            sys.path.insert(0, env_path)

        from web_agent_site.envs import WebAgentTextEnv
        return WebAgentTextEnv(split=self.split, max_steps=self.max_steps, **self.kwargs)

    def reset(self, goal: str) -> str:
        # Upstream envs generally accept a goal/instruction on reset.
        out = self._env.reset(goal=goal) if "goal" in self._env.reset.__code__.co_varnames else self._env.reset(goal)
        # Some envs return (obs, info)
        if isinstance(out, tuple) and len(out) == 2:
            obs, _info = out
            return str(obs)
        return str(out)

    def step(self, action: str) -> StepResult:
        out = self._env.step(action)
        if isinstance(out, tuple) and len(out) == 4:
            obs, reward, done, info = out
            if info is None:
                info = {}
            return StepResult(str(obs), float(reward), bool(done), dict(info))
        if isinstance(out, tuple) and len(out) == 5:
            obs, reward, terminated, truncated, info = out
            done = bool(terminated) or bool(truncated)
            if info is None:
                info = {}
            return StepResult(str(obs), float(reward), done, dict(info))
        raise RuntimeError(f"Unexpected env.step() return: {type(out)} {out}")

