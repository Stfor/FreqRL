import gymnasium as gym
from gymnasium import spaces
import torch
import numpy as np
import torch.nn.functional as F
from utils import normalize, block_dct, block_idct, get_zigzag_coords, normalize_dct, denormalize_dct, zigzag_filter
from stable_baselines3.common.running_mean_std import RunningMeanStd
from torch.profiler import profile, record_function, ProfilerActivity
import time
import sys
#进行奖励的正则化，初始化传入相同的RunningMeanStd实例，每个环境reset时对自己的RewardScaling进行reset，初始化环境传入一个共同的RunningMeanStd方法 RunningMeanStd记录本轮所有经验的内容，下一轮之前需要清空
class RewardScaling:
    def __init__(self, shape, gamma, rms):
        self.shape = shape  # reward shape=1
        self.gamma = gamma  # discount factor
        self.running_ms = rms
        self.R = np.zeros(self.shape)

    def __call__(self, x):
        # 如果x是torch张量，转为numpy
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        # 如果x是list，转为numpy
        if isinstance(x, list):
            x = np.array(x, dtype=np.float64)
        self.R = self.gamma * self.R + x
        self.running_ms.update(self.R)
        x = x / (np.sqrt(self.running_ms.var) + 1e-8)  # Only divided std
        return torch.from_numpy(x).float()

    def reset(self):  # When an episode is done,we should reset 'self.R'
        self.R = np.zeros(self.shape)

class FrequencyAttackEnv(gym.Env):
    """与stable-baselines3兼容的频域攻击环境"""

    def __init__(self, model, dataloader, config, rms,env_id=0):
        super(FrequencyAttackEnv, self).__init__()
        # 添加环境ID
        self.env_id = env_id
        #计算当前环境奖励的均值和标准差
        self.reward_scaling = RewardScaling(shape=1, gamma=config.get('gamma', 0.99), rms=rms)

        # 保存模型、数据集和配置
        self.model = model
        self.config = config
        self.dataiter = iter(dataloader)

        # 不同阶段的奖励权重
        self.f_weight = config.get('f_weight', 10.0)  # 分类性能权重
        self.linf_weight = config.get('linf_weight', 100.0)  # 扰动大小权重
        self.action_scale = config.get('action_scale', 1)

        # 状态跟踪
        self.current_dct_state = None  # 当前未经过过滤的DCT样本
        self.current_filter_state = None  # 当前经过过滤的DCT样本
        self.current_image = None  # 当前episode的基准图像
        self.current_label = None  # 当前episode的原始标签
        self.pre_step_prob = None  # 前一个对抗样本的置信度
        self.current_step = 0  # 记录当前的step位置
        self.pre_linf = 0
        self.prev_f = None  # 存储前一步的f(x,y)
        # 计算zigzag坐标
        self.zigzag_coords = get_zigzag_coords(self.config['block_size']).to(config['device'])

        # 计算状态和动作空间的维度
        img_h, img_w = config['img_h'], config['img_w']
        num_blocks = (img_h // config['block_size']) ** 2
        block_size_sq = config['block_size'] ** 2
        self.dct_shape = (3, num_blocks, block_size_sq)  # DCT系数的形状

        # 状态空间：DCT系数 + 概率分布
        self.dct_dim = np.prod(self.dct_shape)
        self.prob_dim = 1000  # ImageNet类别数
        self.observation_space = spaces.Dict({
            'dct': spaces.Box(low=-np.inf, high=np.inf, shape=(self.dct_dim,), dtype=np.float32),
            'probs': spaces.Box(low=0.0, high=1.0, shape=(self.prob_dim,), dtype=np.float32)
        })
        # 动作空间：噪声均值、噪声标准差、频带均值、频带标准差
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )


    def reset(self, seed=None):
        """重置环境并返回初始状态"""
        self.reward_scaling.reset()
        self.current_step = 0
        # 从 DataLoader 获取下一个样本
        try:
            image_tensor, self.current_label = next(self.dataiter)
        except StopIteration:
            # 如果迭代结束，重新创建迭代器
            self.dataiter = iter(self.dataloader)
            image_tensor, self.current_label = next(self.dataiter)
        image_tensor = image_tensor.to(self.config['device'])
        self.current_label = self.current_label.to(self.config['device'])
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)

        # 转换到设备并归一化
        self.current_image = image_tensor.clone()
        dct_state = block_dct(image_tensor.clone(), self.config['block_size'], self.zigzag_coords)
        # 对DCT系数进行归一化
        normalized_dct = normalize_dct(dct_state, self.config['dct_means'], self.config['dct_stds'])
        # 对正则化后的数据进行高频过滤
        self.current_dct_state = normalized_dct.clone()
        self.current_filter_state = zigzag_filter(normalized_dct.clone(), self.config['filter_threshold'])

        # 获取初始置信度
        with torch.no_grad():
            ori_norm = normalize(image_tensor, self.config)
            logits = self.model(ori_norm)
            probs = F.softmax(logits, dim=1)
            self.pre_step_prob = probs

            # 计算初始f值
            target = self.current_label.view(-1)
            true_conf = probs[range(len(target)), target]
            other_conf = probs.clone()
            other_conf[range(len(target)), target] = -torch.inf
            other_max_conf = other_conf.max(dim=1).values

            self.prev_f = torch.clamp(true_conf - other_max_conf, min=0.0)
            self.pre_linf = 0

        # 转换为gym空间格式 将高频过滤后的数据作为当前的状态进行返回
        dct_flat = self.current_filter_state.view(1, -1).cpu().numpy()[0].astype(np.float32)
        probs_flat = self.pre_step_prob.view(1, -1).cpu().numpy()[0].astype(np.float32)
        # 创建观测字典
        observation = {
            'dct': dct_flat,
            'probs': probs_flat
        }

        # 返回观测和信息
        info = {}
        return observation, info

    def step(self, action):
        """执行一步环境交互"""
        action_tensor = torch.tensor(action, device=self.config['device']).view(-1, 3)  # (1, 3)
        # 只处理第一个batch（通常batch=1）
        channel_selection = float(action_tensor[0, 0].item())  # 标量
        band_selected = float(action_tensor[0, 1].item())      # 标量
        noise = float(action_tensor[0, 2].item()) * self.action_scale  # 标量
        # 将通道选择从[-1,1]映射到[0,2]的整数
        channel_selection = int(np.clip(channel_selection + 1, 0, 2))
        # 将频带选择从[-1,1]映射到[0,1]范围
        band_selected = band_selected + 1
        max_band = self.config['block_size'] * self.config['block_size'] * self.config['filter_threshold'] - 1
        band_selected = int(np.clip(band_selected * max_band, 0, max_band))

        #———————————————————————————————————————噪声的添加 向量化———————————————————————————————————————————————————
        # 采用未过滤的DCT系数 进行动作的添加 然后计算奖励值
        next_dct_state = self.current_dct_state.clone()
        # 创建一个与next_dct_state相同形状的零张量
        noise_tensor = torch.zeros_like(next_dct_state)
        # 使用scatter_操作一次性添加所有噪声
        noise_tensor[:, channel_selection, :, band_selected] = noise
        next_dct_state += noise_tensor

        self.current_dct_state = next_dct_state.clone()
        self.current_filter_state = zigzag_filter(next_dct_state.clone(), self.config['filter_threshold'])
        # 反归一化用于计算奖励
        denormalized_dct = denormalize_dct(next_dct_state,self.config['dct_means'],self.config['dct_stds'])
        cur_adv = block_idct(denormalized_dct, self.config['block_size'], self.zigzag_coords)
        # 计算新状态和奖励
        with torch.no_grad():
            reward, done = self.calc_reward(cur_adv)
            reward = self.reward_scaling(reward)
        # 更新内部状态
        self.current_step += 1

        # 超过最大步数则终止
        if self.current_step >= self.config.get('max_steps', 1000):
            done = True

        # 准备下一个状态
        next_dct_flat = self.current_filter_state.view(1, -1).cpu().numpy()[0].astype(np.float32)
        next_probs_flat = self.pre_step_prob.view(1, -1).cpu().numpy()[0].astype(np.float32)

        # 创建观测字典
        observation = {
            'dct': next_dct_flat,
            'probs': next_probs_flat
        }
        # 准备信息字典
        info = {
            'linf_norm': self.pre_linf.item(),
            'success': done and not (self.current_step >= self.config.get('max_steps', 1000)),
            # 只在成功时包含对抗样本，以节省内存
            'adv_image': cur_adv.clone().detach().cpu() if done else None,  # 确保这里正确传递了对抗样本
            'original_image': self.current_image.clone().detach().cpu() if done else None  # 确保这里正确传递了原始图像
        }
        # SB3要求返回截断标志
        truncated = self.current_step >= self.config.get('max_steps', 1000)
        return observation, reward.item(), done, truncated, info

    def calc_reward(self, cur_adv):
        """严格遵循论文公式的奖励计算"""
        target = self.current_label.view(-1).to(self.config['device'])

        with torch.no_grad():
            # ===== 1. 计算当前状态f值和L2 =====
            adv_norm = normalize(cur_adv, self.config)
            adv_logits = self.model(adv_norm)
            adv_probs = F.softmax(adv_logits, dim=1)

            # 当前真实类置信度
            current_true_conf = adv_probs[range(len(target)), target]

            # 其他类最大置信度（排除真实类）
            other_conf = adv_probs.clone()
            other_conf[range(len(target)), target] = -torch.inf
            other_max_conf = other_conf.max(dim=1).values

            # 计算当前f值: max(true_conf - other_max, 0)
            current_f = current_true_conf - other_max_conf

            # 计算当前扰动
            diff = cur_adv - self.current_image
            current_linf = diff.abs().max()

            # ===== 2. 计算Δf和Δδ =====
            delta_f = self.prev_f - current_f
            delta_delta = self.pre_linf - current_linf  # 注意符号：扰动减少应为正奖励

            # ===== 3. 组合奖励 =====
            reward = self.f_weight * delta_f + self.linf_weight * delta_delta

            # ===== 4. 更新存储状态 =====
            self.prev_f = current_f.clone()
            self.pre_linf = current_linf.clone()
            self.pre_step_prob = adv_probs.detach().clone()

            # ===== 5. 终止判断 =====
            done = (adv_probs.argmax(dim=1) != target).item()

        return reward, done

    def reset_val(self, image_tensor, label):
        """用于测试时直接传入单样本"""
        self.current_step = 0
        image_tensor = image_tensor.to(self.config['device'])
        self.current_label = label.to(self.config['device'])
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)

        self.current_image = image_tensor.clone()
        dct_state = block_dct(image_tensor.clone(), self.config['block_size'], self.zigzag_coords)
        normalized_dct = normalize_dct(dct_state, self.config['dct_means'], self.config['dct_stds'])
        self.current_dct_state = normalized_dct
        self.current_filter_state = zigzag_filter(normalized_dct.clone(), self.config['filter_threshold'])

        with torch.no_grad():
            ori_norm = normalize(image_tensor, self.config)
            logits = self.model(ori_norm)
            probs = F.softmax(logits, dim=1)
            self.pre_step_prob = probs

            target = self.current_label.view(-1)
            true_conf = probs[range(len(target)), target]
            other_conf = probs.clone()
            other_conf[range(len(target)), target] = -torch.inf
            other_max_conf = other_conf.max(dim=1).values

            self.prev_f = torch.clamp(true_conf - other_max_conf, min=0.0)
            self.pre_linf = 0

        dct_flat = self.current_filter_state.view(1, -1).cpu().numpy()[0].astype(np.float32)
        probs_flat = self.pre_step_prob.view(1, -1).cpu().numpy()[0].astype(np.float32)

        observation = {
            'dct': dct_flat,
            'probs': probs_flat
        }
        return observation, {}

    # def reset_val(self, idx):
    #     # 从数据集随机采样
    #     image_tensor, self.current_label = self.dataset[idx]
    #     image_tensor = image_tensor.to(self.config['device'])
    #     self.current_label = self.current_label.to(self.config['device'])
    #     if image_tensor.dim() == 3:
    #         image_tensor = image_tensor.unsqueeze(0)
    #     self.current_step = 0
    #     # 转换到设备并归一化
    #     self.current_image = image_tensor.clone()
    #     dct_state = block_dct(image_tensor, self.config['block_size'], self.zigzag_coords)
    #     # 对DCT系数进行归一化
    #     normalized_dct = normalize_dct(dct_state, self.config['dct_means'], self.config['dct_stds'])
    #     self.current_dct_state = normalized_dct
    #
    #     # 获取初始置信度
    #     with torch.no_grad():
    #         ori_norm = normalize(image_tensor, self.config)
    #         logits = self.model(ori_norm)
    #         probs = F.softmax(logits, dim=1)
    #         self.pre_step_prob = probs
    #
    #         # 计算初始f值
    #         target = self.current_label.view(-1)
    #         true_conf = probs[range(len(target)), target]
    #         other_conf = probs.clone()
    #         other_conf[range(len(target)), target] = -torch.inf
    #         other_max_conf = other_conf.max(dim=1).values
    #
    #         self.prev_f = torch.clamp(true_conf - other_max_conf, min=0.0)
    #         self.pre_l2 = 0
    #
    #     # 转换为gym空间格式
    #     dct_flat = normalized_dct.view(1, -1).cpu().numpy()[0].astype(np.float32)
    #     probs_flat = self.pre_step_prob.view(1, -1).cpu().numpy()[0].astype(np.float32)
    #     # 创建观测字典
    #     observation = {
    #         'dct': dct_flat,
    #         'probs': probs_flat
    #     }
    #
    #     # 返回观测和信息
    #     info = {}
    #     return observation, info

    def render(self):
        """渲染当前状态"""
        pass  # 可以实现可视化功能，但不是必须的

    def close(self):
        """关闭环境，释放资源"""
        pass