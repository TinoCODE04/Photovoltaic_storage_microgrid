"""
强化学习智能体模块
实现PPO算法，包含策略网络、价值网络、训练过程
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import json
import os
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass


@dataclass
class TrainingMetrics:
    """训练指标"""
    episode: int
    total_reward: float
    avg_reward: float
    policy_loss: float
    value_loss: float
    entropy: float
    explained_variance: float


class PolicyNetwork(nn.Module):
    """策略网络 (Actor)"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        # 初始化权重
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0)
    
    def forward(self, state):
        """前向传播，返回动作概率分布"""
        logits = self.network(state)
        return torch.softmax(logits, dim=-1)
    
    def get_action(self, state, deterministic=False):
        """采样动作"""
        probs = self.forward(state)
        dist = Categorical(probs)
        
        if deterministic:
            action = torch.argmax(probs, dim=-1)
        else:
            action = dist.sample()
        
        log_prob = dist.log_prob(action)
        return action, log_prob, probs
    
    def evaluate(self, state, action):
        """评估动作"""
        probs = self.forward(state)
        dist = Categorical(probs)
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return log_prob, entropy, probs


class ValueNetwork(nn.Module):
    """价值网络 (Critic)"""
    
    def __init__(self, state_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # 初始化
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0)
    
    def forward(self, state):
        """返回状态价值估计"""
        return self.network(state).squeeze(-1)


class PPOAgent:
    """
    PPO (Proximal Policy Optimization) 智能体
    
    特点:
    - 策略网络 + 价值网络
    - 重要性采样比率裁剪
    - 广义优势估计 (GAE)
    """
    
    def __init__(self, state_dim: int = 5, action_dim: int = 5,
                 hidden_dim: int = 128, lr: float = 3e-4,
                 gamma: float = 0.99, gae_lambda: float = 0.95,
                 clip_epsilon: float = 0.2, value_coef: float = 0.5,
                 entropy_coef: float = 0.01, device: str = None):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        
        # 设备
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        # 网络
        self.policy_net = PolicyNetwork(state_dim, action_dim, hidden_dim).to(self.device)
        self.value_net = ValueNetwork(state_dim, hidden_dim).to(self.device)
        
        # 优化器
        self.policy_optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.value_optimizer = optim.Adam(self.value_net.parameters(), lr=lr)
        
        # 训练历史
        self.training_history = []
        self.episode_rewards = []
        
        # 当前episode数据
        self.reset_buffer()
    
    def reset_buffer(self):
        """重置数据缓冲区"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
    
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[int, float, float]:
        """
        选择动作
        
        Returns:
            action: 动作索引
            log_prob: 动作对数概率
            value: 状态价值估计
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action, log_prob, probs = self.policy_net.get_action(state_tensor, deterministic)
            value = self.value_net(state_tensor)
            
            # 获取Q值（用于可视化）
            q_values = probs * value.unsqueeze(-1)
        
        return action.item(), log_prob.item(), value.item()
    
    def store_transition(self, state, action, reward, value, log_prob, done):
        """存储转移"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
    
    def compute_gae(self, next_value: float) -> Tuple[List, List]:
        """
        计算广义优势估计 (GAE)
        
        Returns:
            advantages: 优势函数值
            returns: 回报值
        """
        advantages = []
        gae = 0
        
        # 反向计算
        values = self.values + [next_value]
        for t in reversed(range(len(self.rewards))):
            delta = self.rewards[t] + self.gamma * values[t+1] * (1 - self.dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)
        
        # 计算回报
        returns = [adv + val for adv, val in zip(advantages, self.values)]
        
        return advantages, returns
    
    def update(self, next_state: np.ndarray, update_epochs: int = 4, batch_size: int = 32) -> Dict:
        """
        更新策略和价值网络
        
        Returns:
            metrics: 训练指标
        """
        # 获取下一状态价值
        with torch.no_grad():
            next_state_tensor = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
            next_value = self.value_net(next_state_tensor).item()
        
        # 计算优势和回报
        advantages, returns = self.compute_gae(next_value)
        
        # 转换为tensor
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.LongTensor(self.actions).to(self.device)
        old_log_probs = torch.FloatTensor(self.log_probs).to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        # 归一化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 多轮更新
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        n_updates = 0
        
        dataset_size = len(self.states)
        indices = np.arange(dataset_size)
        
        for _ in range(update_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, dataset_size, batch_size):
                end = start + batch_size
                batch_idx = indices[start:end]
                
                batch_states = states[batch_idx]
                batch_actions = actions[batch_idx]
                batch_old_log_probs = old_log_probs[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]
                
                # 评估当前策略
                new_log_probs, entropy, probs = self.policy_net.evaluate(batch_states, batch_actions)
                values = self.value_net(batch_states)
                
                # 策略损失 (PPO裁剪)
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # 价值损失
                value_loss = nn.MSELoss()(values, batch_returns)
                
                # 总损失
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy.mean()
                
                # 更新
                self.policy_optimizer.zero_grad()
                self.value_optimizer.zero_grad()
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), 0.5)
                
                self.policy_optimizer.step()
                self.value_optimizer.step()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                n_updates += 1
        
        # 清空缓冲区
        self.reset_buffer()
        
        # 计算解释方差
        with torch.no_grad():
            values = self.value_net(states).cpu().numpy()
        explained_var = 1 - np.var(returns.cpu().numpy() - values) / np.var(returns.cpu().numpy())
        
        return {
            'policy_loss': total_policy_loss / n_updates,
            'value_loss': total_value_loss / n_updates,
            'entropy': total_entropy / n_updates,
            'explained_variance': explained_var
        }
    
    def train_episode(self, env, max_steps: int = 24) -> Tuple[float, Dict]:
        """
        训练一个episode
        
        Returns:
            total_reward: 总奖励
            metrics: 训练指标
        """
        state = env.reset()
        total_reward = 0
        
        for step in range(max_steps):
            # 选择动作
            action, log_prob, value = self.select_action(state)
            
            # 执行动作
            next_state, reward, done, info = env.step(action)
            
            # 存储
            self.store_transition(state, action, reward, value, log_prob, done)
            
            total_reward += reward
            state = next_state
            
            if done:
                break
        
        # 更新网络
        metrics = self.update(next_state)
        
        self.episode_rewards.append(total_reward)
        
        return total_reward, metrics
    
    def train(self, env, episodes: int = 1000, log_interval: int = 10, 
              save_interval: int = 100, save_path: str = 'models/ppo_model.pt') -> List[Dict]:
        """
        完整训练过程
        
        Returns:
            history: 训练历史
        """
        print(f"\n开始训练 {episodes} 回合...")
        print("="*50)
        
        best_reward = -float('inf')
        history = []
        
        for episode in range(1, episodes + 1):
            # 训练一个episode
            total_reward, metrics = self.train_episode(env)
            
            # 记录
            record = {
                'episode': episode,
                'reward': total_reward,
                **metrics
            }
            history.append(record)
            self.training_history.append(record)
            
            # 打印进度
            if episode % log_interval == 0:
                avg_reward = np.mean(self.episode_rewards[-log_interval:])
                print(f"Episode {episode:4d} | "
                      f"Reward: {total_reward:8.2f} | "
                      f"Avg: {avg_reward:8.2f} | "
                      f"Policy Loss: {metrics['policy_loss']:8.4f} | "
                      f"Value Loss: {metrics['value_loss']:8.4f}")
            
            # 保存最佳模型
            if total_reward > best_reward:
                best_reward = total_reward
                self.save(save_path.replace('.pt', '_best.pt'))
            
            # 定期保存
            if episode % save_interval == 0:
                self.save(save_path)
                print(f"模型已保存到 {save_path}")
        
        # 保存最终模型
        self.save(save_path)
        print(f"\n训练完成！最佳奖励: {best_reward:.2f}")
        
        return history
    
    def predict(self, state: np.ndarray, deterministic: bool = True) -> Tuple[int, np.ndarray]:
        """
        预测动作（用于部署）
        
        Returns:
            action: 动作索引
            probs: 动作概率分布
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action, _, probs = self.policy_net.get_action(state_tensor, deterministic)
        
        return action.item(), probs.cpu().numpy()[0]
    
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """获取Q值（用于可视化）"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            probs = self.policy_net(state_tensor)
            value = self.value_net(state_tensor)
            q_values = probs * value.unsqueeze(-1)
        
        return q_values.cpu().numpy()[0]
    
    def save(self, path: str):
        """保存模型"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'policy_state_dict': self.policy_net.state_dict(),
            'value_state_dict': self.value_net.state_dict(),
            'policy_optimizer': self.policy_optimizer.state_dict(),
            'value_optimizer': self.value_optimizer.state_dict(),
            'training_history': self.training_history
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        if os.path.exists(path):
            # Try normal load first; on PyTorch >=2.6 newer defaults may block
            # untrusted pickles. If that fails, retry with weights_only=False
            # for backward compatibility (only do this for trusted files).
            try:
                checkpoint = torch.load(path, map_location=self.device)
            except Exception as e:
                try:
                    checkpoint = torch.load(path, map_location=self.device, weights_only=False)
                    print("警告: 使用 weights_only=False 加载模型（兼容模式）")
                except Exception as e2:
                    print(f"模型加载失败: {e2}")
                    raise
            self.policy_net.load_state_dict(checkpoint['policy_state_dict'])
            self.value_net.load_state_dict(checkpoint['value_state_dict'])
            self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer'])
            self.value_optimizer.load_state_dict(checkpoint['value_optimizer'])
            self.training_history = checkpoint.get('training_history', [])
            print(f"模型已加载: {path}")
            return True
        return False
    
    def get_network_structure(self) -> Dict:
        """获取网络结构信息（用于可视化）"""
        return {
            'policy_network': str(self.policy_net),
            'value_network': str(self.value_net),
            'total_params': sum(p.numel() for p in self.policy_net.parameters()) +
                          sum(p.numel() for p in self.value_net.parameters())
        }


if __name__ == '__main__':
    # 测试智能体
    print("="*50)
    print("测试PPO智能体")
    print("="*50)
    
    agent = PPOAgent(state_dim=5, action_dim=5)
    
    # 测试网络结构
    structure = agent.get_network_structure()
    print(f"\n网络结构:")
    print(f"  总参数量: {structure['total_params']}")
    
    # 测试前向传播
    test_state = np.array([0.5, 0.3, 0.4, 0.6, 0.5])
    action, probs = agent.predict(test_state)
    q_values = agent.get_q_values(test_state)
    
    print(f"\n测试状态: {test_state}")
    print(f"选择动作: {action}")
    print(f"动作概率: {probs}")
    print(f"Q值: {q_values}")
