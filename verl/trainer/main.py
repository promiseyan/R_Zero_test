# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import ray
from omegaconf import OmegaConf

from ..single_controller.ray import RayWorkerGroup
from ..utils.tokenizer import get_processor, get_tokenizer
from ..workers.fsdp_workers import FSDPWorker
from ..workers.reward import BatchFunctionRewardManager, SequentialFunctionRewardManager
from .config import PPOConfig
from .data_loader import create_dataloader
from .ray_trainer import RayPPOTrainer, ResourcePoolManager, Role


# please make sure main_task is not scheduled on head
@ray.remote(num_cpus=1)
class Runner:
    """A runner for RL training."""

    def run(self, config: PPOConfig):
        # print config
        print(json.dumps(config.to_dict(), indent=2))

        # instantiate tokenizer / processor
        tokenizer = get_tokenizer(
            config.worker.actor.model.model_path,
            override_chat_template=config.data.override_chat_template,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
        )
        # processor 大多用于 chat template 格式化。
        processor = get_processor(
            config.worker.actor.model.model_path,
            override_chat_template=config.data.override_chat_template,
            trust_remote_code=config.worker.actor.model.trust_remote_code,
            use_fast=True,
        )

        # define worker classes 定义 worker 类型
        ray_worker_group_cls = RayWorkerGroup
        # 三种 worker（利用 FSDP 在多 GPU 上分布式训练 Actor/Critic）：
        #    角色	              作用
        # ActorRollout	负责 rollout（生成回答）
        # Critic	    负责计算 value / advantage
        # RefPolicy	    参考模型，用于 KL 散度计算（PPO 必须要）
        role_worker_mapping = {
            Role.ActorRollout: ray.remote(FSDPWorker),
            Role.Critic: ray.remote(FSDPWorker),
            Role.RefPolicy: ray.remote(FSDPWorker),
        }
        # 定义资源池 ResourcePoolManager
        global_pool_id = "global_pool"
        # 假如 n_gpus=4，则表示一个节点上有 4 个 GPU，被 Actor/Critic/RefPolicy 共享。
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
            Role.RefPolicy: global_pool_id,
        }
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

        if config.worker.reward.reward_type == "sequential":
            RewardManager = SequentialFunctionRewardManager
        elif config.worker.reward.reward_type == "batch":
            RewardManager = BatchFunctionRewardManager
        else:
            raise NotImplementedError(f"Unknown reward type {config.worker.reward.reward_type}.")

        # RewardManager 实际调用你训练脚本中指定的 reward function：
        # rollout 接受问题、答案
        # 调用 solver vLLM 服务
        # 计算 reward（例如 caller_penalty）
        RemoteRewardManager = ray.remote(RewardManager).options(num_cpus=config.worker.reward.num_cpus)
        reward_fn = RemoteRewardManager.remote(config.worker.reward, tokenizer)
        val_reward_fn = RemoteRewardManager.remote(config.worker.reward, tokenizer)

        # 创建数据集
        train_dataloader, val_dataloader = create_dataloader(config.data, tokenizer, processor)

        # 构建 PPO Trainer
        trainer = RayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
        )
        # 初始化 workers，具体是：
        # 为 ActorRollout 创建 Ray FSDPWorker
        # 为 Critic 创建 Ray FSDPWorker
        # 为 RefPolicy 创建 Ray FSDPWorker
        # 把模型分片 load 进 FSDP
        trainer.init_workers()
        
        # 开始训练，包括：
        # rollout（Actor 调用 vLLM 或本地模型）
        # reward 评估（调用 RewardManager）
        # 优化 PPO（Actor + Critic）
        # 保存模型
        # 循环

        # 这个训练周期由 config 里的：trainer.max_steps；trainer.total_epochs；trainer.save_freq控制。
        trainer.fit()


def main():
    #  OmegaConf: 分层配置管理
    # “类型安全的分层配置瑞士军刀”，让你告别 argparse 地狱和无数 if key in dict 手工合并。

    # 把用户在命令行里敲的 --actor.rollout.n=4 --trainer.total_epochs=10 这类键值对解析成 扁平 dict
    cli_args = OmegaConf.from_cli()
    # PPOConfig 是一个 dataclass + nested dataclass 的强类型配置骨架（含默认值、类型检查、可选/必填字段）。
    # OmegaConf.structured 会把它转成 分层结构的 DictConfig，后续合并时能保证 类型安全（例如字符串不会意外覆盖整数）。
    default_config = OmegaConf.structured(PPOConfig())
    with open('tokens.json', 'r') as f:
        tokens = json.load(f)
    # 把 Hugging Face Hub 与 Weights & Biases 的私钥一次性加载，避免硬编码；
    os.environ['HF_TOKEN'] = tokens['huggingface']
    os.environ['WANDB_API_KEY'] = tokens['wandb']
    # 可选：再载入一份 YAML 配置文件
    if hasattr(cli_args, "config"):
        config_path = cli_args.pop("config", None)
        file_config = OmegaConf.load(config_path)
        # yaml 高于默认，cli 高于yaml
        default_config = OmegaConf.merge(default_config, file_config)

    # 再次合并命令行剩余参数（最高优先级）在冲突时以命令行为优先
    ppo_config = OmegaConf.merge(default_config, cli_args)
    # 把 OmegaConf 转回 真正的 Python 对象
    # 递归地把 DictConfig 还原成 dataclass 实例（及其嵌套实例）
    ppo_config: PPOConfig = OmegaConf.to_object(ppo_config)
    # 这是 verl 自己写的 顶层后处理钩子，里面对一些 跨模块依赖 做最终校验/补全
    # 只要这里通过，配置就 100% 合法且完整，后面代码不再做二次检查。
    ppo_config.deep_post_init()

    if not ray.is_initialized():
        runtime_env = {
            "env_vars": {
                "TOKENIZERS_PARALLELISM": "true",
                "NCCL_DEBUG": "WARN",
                "VLLM_LOGGING_LEVEL": "WARN",
                "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
                "PYTHONUNBUFFERED": "1",
            }
        }
        # 初始化 Ray
        ray.init(runtime_env=runtime_env,num_cpus=16)
    # 启动 Runner（Ray Actor）
    runner = Runner.remote()
    ray.get(runner.run.remote(ppo_config))


if __name__ == "__main__":
    main()
