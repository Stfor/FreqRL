import torch
from torch.utils.data import DataLoader
import numpy as np
import os
from PIL import Image
import argparse
import torchvision.models as models
from typing import Callable
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, CallbackList
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, DummyVecEnv, VecNormalize
from stable_baselines3.common.running_mean_std import RunningMeanStd
import multiprocessing as mp
from PPO_model import FrequencyPolicyNetwork
from utils import seed_all, calculate_dct_statistics, make_dataloader_env, ImageNetDataset
from config import config

def linear_schedule(initial_value: float) -> Callable[[float], float]:
    """
    线性学习率调度函数。

    :param initial_value: 初始学习率
    :return: 一个函数，根据训练剩余进度progress_remaining计算当前学习率
    """
    def func(progress_remaining: float) -> float:
        """
        训练进度从1递减到0。

        :param progress_remaining: 剩余训练进度，范围[0,1]
        :return: 当前学习率
        """
        return progress_remaining * initial_value

    return func

class RMSResetCallback(BaseCallback):
    def __init__(self, rms, verbose=2):
        super(RMSResetCallback, self).__init__(verbose)
        self.rms = rms

    def _on_rollout_start(self) -> None:
        shape = self.rms.mean.shape
        self.rms.mean = np.zeros(shape, np.float64)
        self.rms.var = np.ones(shape, np.float64)
        self.rms.count = 1e-4
    def _on_step(self) -> bool:
        # 不需要做任何事，直接返回True
        return True

class SaveSuccessfulAttacksCallback(BaseCallback):
    """保存所有环境中攻击成功的对抗样本回调，并在文件名中包含累积奖励"""
    def __init__(self, env, save_path, verbose=0):
        super(SaveSuccessfulAttacksCallback, self).__init__(verbose)
        self.env = env
        self.save_path = save_path

        # 为每个环境单独跟踪
        self.env_episode_counts = {}  # 每个环境的episode计数
        self.env_success_counts = {}  # 每个环境的成功攻击计数

        # 跟踪每个环境当前episode的累积奖励
        self.env_episode_rewards = {}

        # 创建保存目录（如果不存在）
        os.makedirs(self.save_path, exist_ok=True)

        # 打印初始化信息
        if self.verbose > 0:
            print(f"初始化攻击样本保存回调，保存路径: {self.save_path}")

    def _init_callback(self) -> None:
        # 在训练开始时为所有环境初始化奖励累积器
        num_envs = self.env.num_envs
        for env_idx in range(num_envs):
            self.env_episode_rewards[env_idx] = 0.0
            self.env_episode_counts[env_idx] = 0
            self.env_success_counts[env_idx] = 0

    def _on_step(self) -> bool:
        # 获取环境信息
        dones = self.locals.get('dones', [False])
        rewards = self.locals.get('rewards', [0.0])
        infos = self.locals.get('infos', [{}])

        # 遍历所有环境
        for env_idx in range(len(dones)):
            # 累积当前步骤的奖励
            self.env_episode_rewards[env_idx] += rewards[env_idx]

            # 检查当前环境是否完成episode
            done = dones[env_idx]
            if done:
                # 获取最终累积奖励
                final_reward = self.env_episode_rewards[env_idx]

                # 增加episode计数
                self.env_episode_counts[env_idx] += 1

                # 获取当前环境的信息
                info = infos[env_idx]

                # 检查攻击是否成功
                if info.get('success', False):
                    # 增加该环境的成功计数
                    self.env_success_counts[env_idx] += 1
                    # print(f"环境{env_idx}成功攻击，累积成功次数: { self.env_success_counts[env_idx]:.2f}", flush=True)
                    if self.env_success_counts[env_idx] % 100 == 0:
                        # 获取对抗样本
                        adv_tensor = info['adv_image'].clone()

                        # 创建文件名，包含详细信息和累积奖励
                        # 使用格式化的奖励值，保留两位小数
                        reward_str = f"{final_reward:.2f}".replace('-', 'neg')
                        filename = f"adv_env{env_idx}_ep{self.env_episode_counts[env_idx]}_succ{self.env_success_counts[env_idx]}_reward{reward_str}.png"
                        save_path = os.path.join(self.save_path, filename)
                        # 转换为适合保存的格式
                        adv_img = adv_tensor.squeeze(0).permute(1, 2, 0).numpy()
                        # 确保值在0-255范围内
                        adv_img = np.clip(adv_img * 255, 0, 255).astype(np.uint8)
                        Image.fromarray(adv_img).save(save_path)
                # 重置该环境的累积奖励
                self.env_episode_rewards[env_idx] = 0.0
        return True


def get_args():
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("--model", type=str, default="ResNet50", help="目标模型名称")
    arg("--total_timesteps", type=int, default=5000000, help="总训练步数")
    arg("--save_freq", type=int, default=50000, help="保存频率(按episode计数)")
    arg("--num_envs", type=int, default=8, help="并行环境数量 16")
    arg("--k_points", type=int, default=1, help="攻击频带系数点的个数 3")
    #奖励权重参数
    arg("--f_weight", type=float, default=10, help="奖励的权重")
    arg("--linf_weight", type=float, default=0.1, help="惩罚项权重")
    arg("--action_scale", type=float, default=1, help="噪声的缩小权重 0.01")
    arg("--save_name", type=str, default='PPO_1', help="保存pt文件和对抗样本的文件名")

    arg("--lr", type=float, default=1e-4, help="PPO学习率")
    arg("--filter_threshold", type=float, default=0.5, help="过滤阈值")
    arg("--block_size", type=int, default=8, help="DCT块大小")
    arg("--mlp_size", type=int, default=16, help="mlp隐藏层大小")
    return parser.parse_args()


def main():
    # 解析参数
    args = get_args()

    # 更新配置
    config.update({
        'lr': args.lr,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_epsilon': 0.2,
        'entropy_coef': 0.01, #商损失权重
        'classifier': args.model,
        'total_timesteps' : args.total_timesteps,
        'num_envs' : args.num_envs,
        'device': torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        'max_steps': 1000,

        'prob_dim': 1000,
        "img_h" : 224,
        "img_w" : 224,
        'channels' : 3,
        'num_blocks' : None,
        'action_dim': 2,
        'block_size': args.block_size,
        'mlp_out_dim': args.mlp_size,
        'dct_feature_dim': 256, #DCTEncoder的输出维度
        'prob_feature_dim': 256, # ProbEncoder的输出维度
        'feature_dim': 256, # 输入状态特征维度
        'se_reduction': 1,
        'trans_layers': 1, #transformer encoder层数
        'trans_heads' : 2, # transformer encoder头数

        'k_points' : args.k_points,
        'f_weight' : args.f_weight,
        'linf_weight' : args.linf_weight,
        'filter_threshold' : args.filter_threshold,

        'spatial_feature_dim': 192,  # 二维卷积后3*mlp_out_dim变成spatial_feature_dim数目 一般设置成3*mlp_out_dim
    })
    #计算num_blocks
    config['num_blocks'] = int(config['img_w'] / config['block_size']) ** 2
    # 设置种子
    seed = 42
    seed_all(seed)

    # 创建结果目录
    fix_path = os.path.abspath(os.getcwd())

    # 权重文件目录以及运行时对抗样本目录
    result_pt_path = f'./results/{args.save_name}/train_pt_sb3/{config["classifier"]}'
    adv_run_patch = f'./results/{args.save_name}/train_result_sb3/{config["classifier"]}'

    # 创建目录
    os.makedirs(result_pt_path, exist_ok=True)
    os.makedirs(adv_run_patch, exist_ok=True)

    # 构造模型的映射字典
    model_mapping = {
        "ResNet50": models.resnet50,
        "VIT-B": models.vit_b_16,
        "ResNeXt50": models.resnext50_32x4d,
        "RegNetX-32GF": models.regnet_x_32gf,
        "DenseNet161": models.densenet161,
        "MNASNet": models.mnasnet1_0,
        "MobileNet-V3": models.mobilenet_v3_large,
        "VGG-16": models.vgg16,
        "Inception-V3" : models.inception_v3
    }

    # 准备目标模型
    model_builder = model_mapping[config["classifier"]]
    model = model_builder(pretrained=True).to(config["device"])
    model = model.to(config["device"])
    model.eval()

    # 准备数据集
    file_path = 'dataset'
    img_dir = os.path.join(file_path, 'resize_img')
    label_path = os.path.join(file_path, 'labels.pt')
    # 创建数据集实例
    dataset = ImageNetDataset(img_dir, label_path)

    # 计算或加载DCT统计信息
    stats_path = os.path.join(fix_path, 'results', 'stats_norm.pt')
    if os.path.exists(stats_path):
        config["dct_means"], config["dct_stds"] = torch.load(stats_path)
    else:
        # 创建DataLoader用于计算统计信息，使用较大的批次大小以加速计算
        stats_loader = DataLoader(dataset, batch_size=1024, shuffle=False, num_workers=8)
        config["dct_means"], config["dct_stds"] = calculate_dct_statistics(stats_loader, config=config)
        torch.save((config["dct_means"], config["dct_stds"]), stats_path)

    # 创建一个RunningMeanStd对象来计算奖励的均值和标准差

    rms = RunningMeanStd(shape=(1,))
    # 创建多进程向量化环境，使用 DataLoader
    env_fns = [make_dataloader_env(model, dataset, config, i, rms) for i in range(args.num_envs)]
    vec_env = SubprocVecEnv(env_fns)
    env = VecMonitor(vec_env)
    env = VecNormalize(env, norm_reward=False, norm_obs=False, clip_reward=5.0)
    # 创建PPO模型的策略参数
    policy_kwargs = {
        'custom_config': config,
    }

    ppo_kwargs = {
        "policy": FrequencyPolicyNetwork,
        "env": env,
        "n_epochs": 5,
        "learning_rate": linear_schedule(config['lr']),
        "n_steps": 1024,
        "batch_size": 256,
        "gamma": config['gamma'],
        "gae_lambda": config['gae_lambda'],
        "clip_range": config['clip_epsilon'],
        "clip_range_vf": None,
        "ent_coef": config['entropy_coef'],
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "policy_kwargs": policy_kwargs,
        "tensorboard_log": f"./logs/{config['classifier']}_PPO_SM",
        "verbose": 2,
    }
    ppo_model = PPO(**ppo_kwargs)
    #创建正则化R的回调
    rms_callback = RMSResetCallback(rms, verbose=1)
    # 创建保存对抗样本回调
    adv_callback = SaveSuccessfulAttacksCallback(env, adv_run_patch, verbose=1)
    # 创建保存模型回调
    checkpoint_callback = CheckpointCallback(save_freq=args.save_freq, save_path=result_pt_path,name_prefix="model_sm", verbose=2)
    # 组合回调函数
    callback = CallbackList([adv_callback, checkpoint_callback, rms_callback])
    # 训练模型
    ppo_model.learn(total_timesteps=args.total_timesteps, callback=callback)
    # 保存最终模型
    ppo_model.save(f"{result_pt_path}/final_model_sm")


if __name__ == "__main__":
    # 启用多处理支持
    mp.set_start_method('spawn', force=True)
    main()