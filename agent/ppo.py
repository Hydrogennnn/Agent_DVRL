from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
from collections import defaultdict
import torch
from torch.nn.utils.rnn import pad_sequence
    
from torch.utils.data import Dataset, DataLoader

@dataclass
class PpoBatchItem:
    query: str
    response: str
    reward: float
    weight: float = 1.0


class TrlPpoUpdater:
    """
    PPO updater based on TRL's PPOTrainer.

    We apply DVRL weights by scaling the reward for each sample (reward * weight).
    This keeps integration simple and works with TRL's API.
    """
    # PPOTrainer（TRL库内部）会在step()/训练循环中自动调用model.train()，从而解除eval状态。
    def __init__(
        self,
        model,
        tokenizer,
        learning_rate: float = 1e-6,
        batch_size: int = 4,
        mini_batch_size: int = 2,
        device="cuda"
    ):
        try:
            from trl import PPOConfig, PPOTrainer  # type: ignore
        except Exception as e:  # noqa: BLE001
            raise ImportError(
                "TRL is required for PPO. Install: pip install trl accelerate"
            ) from e

        self.tokenizer = tokenizer
        config = PPOConfig(
            learning_rate=learning_rate,
            batch_size=batch_size,
            mini_batch_size=mini_batch_size,
        )
        self.device = torch.device(device)
        self.trainer = PPOTrainer(config=config, model=model, tokenizer=tokenizer)

    # def update(self, items: List[PpoBatchItem]) -> dict:
    #     # TRL expects tokenized tensors.
    #     queries = [it.query for it in items]
    #     responses = [it.response for it in items]
    #     rewards = [float(it.reward) * float(it.weight) for it in items]

    #     q_tensors = [self.tokenizer(q, return_tensors="pt").input_ids[0] for q in queries]
    #     r_tensors = [self.tokenizer(r, return_tensors="pt").input_ids[0] for r in responses]
    #     reward_tensors = [torch.tensor(r, dtype=torch.float32) for r in rewards]

    #     stats = self.trainer.step(q_tensors, r_tensors, reward_tensors)
    #     return stats
    
    
    

    def update(self, items: List[PpoBatchItem]) -> dict:
        
        dataset = PpoDataset(items, self.tokenizer)
        loader = DataLoader(
            dataset,
            batch_size=self.trainer.config.batch_size,
            shuffle=False,
            collate_fn=lambda b: ppo_collate_fn(b)
        )
        # 提取内容
        # queries = [it.query for it in items]
        # responses = [it.response for it in items]
        # rewards = [float(it.reward) * float(it.weight) for it in items]
        
        # # 模型最大长度
        # max_total_len = 1024
        # max_new_tokens = getattr(self.trainer.model.config, "max_new_tokens", 32)
        # max_query_len = max_total_len - max_new_tokens

        # # tokenize 并截断
        # q_tensors = [
        #     self.tokenizer(q, return_tensors="pt", truncation=True, max_length=max_query_len).input_ids
        #     for q in queries
        # ]
        # r_tensors = [
        #     self.tokenizer(r, return_tensors="pt", truncation=True, max_length=max_new_tokens).input_ids
        #     for r in responses
        # ]
        


        # # reward_tensors = torch.tensor(rewards, dtype=torch.float32)
        # reward_tensors = [torch.tensor(r, dtype=torch.float32) for r in rewards]

        # stats = self.trainer.step(q_tensors, r_tensors, reward_tensors)
        # return stats
        all_stats = []
        for q_batch, r_batch, reward_batch in loader:
            # 调整到 GPU
            # q_batch = q_batch.to(self.device)
            # r_batch = r_batch.to(self.device)
            # reward_batch = reward_batch.to(self.device)
            q_batch = [q.to(self.device) for q in q_batch]
            r_batch = [r.to(self.device) for r in r_batch]
            reward_batch = [r.to(self.device) for r in reward_batch]
            # TRL PPO step
            stats = self.trainer.step(q_batch, r_batch, reward_batch)
            all_stats.append(stats)

        # 可以把多批次 stats 做平均或合并
        return merge_stats(all_stats)
        

    
def merge_stats(stats_list: list[dict]) -> dict:
    merged = defaultdict(list)
    for s in stats_list:
        for k, v in s.items():
            merged[k].append(v)
    # 对数值字段取平均
    merged_avg = {k: float(torch.tensor(v).mean()) if isinstance(v[0], (float, int)) else v for k, v in merged.items()}
    return merged_avg
    


class PpoDataset(Dataset):
    def __init__(self, items: list[PpoBatchItem], tokenizer, max_total_len=1024, max_new_tokens=32):
        self.items = items
        self.tokenizer = tokenizer
        self.max_total_len = max_total_len
        self.max_new_tokens = max_new_tokens

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        max_query_len = self.max_total_len - self.max_new_tokens

        q_ids = self.tokenizer(
            item.query, truncation=True, max_length=max_query_len, return_tensors="pt"
        ).input_ids.squeeze(0)  # [query_len]

        r_ids = self.tokenizer(
            item.response, truncation=True, max_length=self.max_new_tokens, return_tensors="pt"
        ).input_ids.squeeze(0)  # [resp_len]

        reward = torch.tensor(float(item.reward) * float(item.weight), dtype=torch.float32)

        return q_ids, r_ids, reward
    


# def ppo_collate_fn(batch, pad_id):
#     """
#     batch: List[Tuple[q_tensor, r_tensor, reward_tensor]]
#     pad_id: tokenizer.pad_token_id
#     """
#     q_list, r_list, rewards = zip(*batch)  # 拆开
#     # pad_sequence 会把每个序列 pad 到 batch 内最长的长度
#     q_batch = pad_sequence(q_list, batch_first=True, padding_value=pad_id)
#     r_batch = pad_sequence(r_list, batch_first=True, padding_value=pad_id)
#     reward_batch = torch.stack(rewards)  # [B]
#     return q_batch, r_batch, reward_batch

def ppo_collate_fn(batch):
    q_list, r_list, reward_list = zip(*batch)
    return list(q_list), list(r_list), list(reward_list)