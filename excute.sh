export CUDA_LAUNCH_BLOCKING=1
python train_webshop_dvrl_agent.py   --model_name gpt2   --device cuda   --outer_iters 3   --train_episodes_per_iter 8   --val_episodes 4 > log.txt 2>&1