from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import AutoModelForCausalLMWithValueHead


@dataclass
class PolicyOutputs:
    action_text: str
    response_ids: torch.Tensor  # [1, resp_len]
    logprob_mean: float
    entropy_mean: float


class HfPolicy:
    """
    Minimal text policy for WebShop-style environments:
    given (goal, observation, history) -> generate an action string.

    Notes:
    - This is intentionally lightweight; PPO is implemented in agent/ppo.py via TRL.
    - We also compute token-level logprob/entropy statistics for DVRL trajectory features.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        torch_dtype: Optional[str] = "auto",
        max_new_tokens: int = 32,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ):
        self.model_name = "/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/zskj-hub/models--openai-community--gpt2/"
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        
        dtype = None
        if torch_dtype == "auto":
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        elif torch_dtype is not None:
            dtype = getattr(torch, torch_dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True, local_files_only=True)
        if self.tokenizer.pad_token is None:
            # TRL PPO can require padding; set to eos for causal LM.
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=dtype, local_files_only=True)
        self.model = AutoModelForCausalLMWithValueHead.from_pretrained(self.model) #trl
        self.model.to(self.device)
        self.model.eval()

    def format_prompt(self, goal: str, observation: str, history: str = "") -> str:
        # WebShop actions are usually strings like:
        # - search[...]
        # - click[...]
        # - think[...]
        # We keep the template minimal and stable for PPO.
        history_block = f"\nHistory:\n{history.strip()}\n" if history.strip() else ""
        return (
            "You are a web shopping agent.\n"
            "You must output exactly one action.\n\n"
            f"Goal:\n{goal}\n"
            f"{history_block}"
            f"Observation:\n{observation}\n\n"
            "Action:\n"
        )

    # @torch.no_grad()
    # def generate_action(self, goal: str, observation: str, history: str = "") -> PolicyOutputs:
    #     prompt = self.format_prompt(goal=goal, observation=observation, history=history)
    #     inputs = self.tokenizer(prompt, return_tensors="pt", max_length=1024,  truncation=True).to(self.device)

    #     gen = self.model.generate(
    #         **inputs,
    #         max_new_tokens=self.max_new_tokens,
    #         do_sample=True,
    #         temperature=self.temperature,
    #         top_p=self.top_p,
    #         pad_token_id=self.tokenizer.pad_token_id,
    #         eos_token_id=self.tokenizer.eos_token_id,
    #         return_dict_in_generate=True,
    #         output_scores=True,
    #     )

    #     seq = gen.sequences  # [1, prompt_len + resp_len]
    #     prompt_len = inputs["input_ids"].shape[1]
    #     response_ids = seq[:, prompt_len:]
    #     action_text = self.tokenizer.decode(response_ids[0], skip_special_tokens=True).strip()
    #     action_text = action_text.splitlines()[0].strip() if action_text else ""

    #     logprob_mean, entropy_mean = self._logprob_entropy(prompt, response_ids)
    #     return PolicyOutputs(
    #         action_text=action_text,
    #         response_ids=response_ids,
    #         logprob_mean=float(logprob_mean),
    #         entropy_mean=float(entropy_mean),
    #     )
    
    
    
    @torch.no_grad()  # 推理阶段，不记录计算图，不保留梯度
    def generate_action(self, goal: str, observation: str, history: str = "") -> PolicyOutputs:
        self.model.eval()
        # 1️⃣ 构造文本 prompt（纯字符串）
        # 例如：
        # "You are a web shopping agent...
        #  Goal:
        #  buy a red dress
        #  Observation:
        #  ..."
        prompt = self.format_prompt(goal=goal, observation=observation, history=history)
        

        # 2️⃣ tokenizer 编码
        # 返回:
        #   input_ids:      [1, prompt_len]
        #   attention_mask: [1, prompt_len]
        #
        
        max_prompt_len = 1024 - self.max_new_tokens

        # 1 表示 batch_size = 1
        # prompt_len <= 1024（因为 truncation=True）
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=max_prompt_len,
            truncation=True
        ).to(self.device)  #[B, seq_len]
        
        vocab_size = self.tokenizer.vocab_size
        if vocab_size <= inputs["input_ids"].max():
            print("v_size", vocab_size, "ids",inputs["input_ids"].max())
            
        print("start")
        # 3️⃣ 调用模型生成
        # model.generate 内部会 autoregressive 地生成新 token
        #
        # max_new_tokens 表示最多生成多少个新 token
        # print(inputs)
        # print("pad:", self.tokenizer.pad_token_id)
        # print("eos:", self.tokenizer.eos_token_id)
        
        # out = self.model(**inputs, do_sample=False)
        # logits = out[0]

        # print("nan:", torch.isnan(logits).any())
        # print("inf:", torch.isinf(logits).any())
        # print("max:", logits.max())
        # print("min:", logits.min())
        
        gen = self.model.generate(
            **inputs,                     # input_ids: [1, prompt_len]
            max_new_tokens=self.max_new_tokens,
            do_sample=False,               # 采样（而不是贪心）
            temperature=self.temperature, # 控制随机性
            top_p=self.top_p,             # nucleus sampling
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True, # 返回结构化对象
            output_scores=True,           # 保存每步生成的 logits
        )
        print("end")
        # 4️⃣ 生成结果
        # gen.sequences shape:
        #   [1, prompt_len + resp_len]
        #
        # 其中：
        #   prompt_len = 原输入长度
        #   resp_len   = 实际生成长度（<= max_new_tokens）
        seq = gen.sequences  
        
        # 原 prompt 长度
        # shape: scalar int
        prompt_len = inputs["input_ids"].shape[1]

        # 5️⃣ 截取生成部分
        # response_ids shape:
        #   [1, resp_len]
        #
        # 只保留新生成 token
        response_ids = seq[:, prompt_len:]
        print("response_ids shape:", response_ids.shape)
        print("response_ids:", response_ids)
        
        # 6️⃣ 解码成字符串
        # response_ids[0] shape:
        #   [resp_len]
        #
        # decode 后是字符串
        action_text = self.tokenizer.decode(
            response_ids[0],
            skip_special_tokens=True
        ).strip()

        # 只取第一行（WebShop action 只允许一条）
        action_text = action_text.splitlines()[0].strip() if action_text else ""


        # 7️⃣ 计算 logprob 和 entropy（用于 RL 特征）
        # response_ids: [1, resp_len]
        logprob_mean, entropy_mean = self._logprob_entropy(prompt, response_ids) # 生成每个token, 分布特征

        
        
        
        # 8️⃣ 返回结果
        return PolicyOutputs(
            action_text=action_text,       # str
            response_ids=response_ids,     # [1, resp_len]
            logprob_mean=float(logprob_mean),  # 标量
            entropy_mean=float(entropy_mean),  # 标量
        )

    @torch.no_grad()
    def _logprob_entropy(self, prompt: str, response_ids: torch.Tensor) -> Tuple[float, float]:
        # logprob_mean（平均token log概率）和entropy_mean（平均token熵）主要是作为RL训练中用于表示生成response的置信度和不确定性的特征，
        # 它们后续会被收集进Trajectory对象，通过Trajectory.to_feature_vector()这类函数转为DVRL元学习的数据加权输入特征之一。
        # 在train_webshop_dvrl_agent.py中，采集的每个episode rollout会记录logprob_mean和entropy_mean，
        # 这些特征用于DVRL判别那些数据“更有价值”以分配不同的采样概率或reward加权，从而辅助policy的高效训练。
        # Compute mean token logprob and entropy over the response tokens.
        # We do it by running the model on prompt+response and extracting next-token distributions.
        max_position = self.model.config.n_positions
        resp_len = response_ids.shape[1]
        max_prompt_len = max_position - resp_len
        full = self.tokenizer(prompt, return_tensors="pt", max_length=max_prompt_len, truncation=True).to(self.device)
        prompt_len = full["input_ids"].shape[1]
        full_ids = torch.cat([full["input_ids"], response_ids.to(self.device)], dim=1)
        attn = torch.ones_like(full_ids, device=self.device)

        out = self.model(input_ids=full_ids, attention_mask=attn)
        logits = out[0]  # [1, T, V]

        # Next-token logits for response positions are at indices [prompt_len-1 .. prompt_len+resp_len-2]
        # resp_len = response_ids.shape[1]
        if resp_len == 0:
            return 0.0, 0.0

        start = prompt_len - 1
        end = start + resp_len
        step_logits = logits[:, start:end, :]  # [1, resp_len, V]
        step_logprobs = torch.log_softmax(step_logits, dim=-1)

        target = response_ids.to(self.device).unsqueeze(-1)  # [1, resp_len, 1]
        token_logprob = torch.gather(step_logprobs, dim=-1, index=target).squeeze(-1)  # [1, resp_len]

        probs = torch.softmax(step_logits, dim=-1)
        entropy = -(probs * step_logprobs).sum(dim=-1)  # [1, resp_len]

        return token_logprob.mean().item(), entropy.mean().item()

    def get_model_and_tokenizer(self):
        return self.model, self.tokenizer

