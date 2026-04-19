"""
纯NumPy实现的PPO强化学习智能体
不依赖PyTorch，使用简单的神经网络
"""

import numpy as np
import json
import os
from config import RL_CONFIG, ACTION_SPACE, ACTION_NAMES

class SimpleNetwork:
    """简单的全连接网络"""
    
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # Xavier初始化
        self.W1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, output_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(output_dim)
        
    def forward(self, x):
        """前向传播"""
        self.z1 = np.dot(x, self.W1) + self.b1
        self.a1 = np.maximum(0, self.z1)  # ReLU
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        return self.z2
    
    def backward(self, x, grad_output, lr=0.001):
        """反向传播"""
        m = x.shape[0] if len(x.shape) > 1 else 1
        
        # 输出层梯度
        grad_W2 = np.dot(self.a1.T, grad_output) / m
        grad_b2 = np.mean(grad_output, axis=0)
        
        # 隐藏层梯度
        grad_a1 = np.dot(grad_output, self.W2.T)
        grad_z1 = grad_a1 * (self.z1 > 0)  # ReLU导数
        
        grad_W1 = np.dot(x.T, grad_z1) / m
        grad_b1 = np.mean(grad_z1, axis=0)
        
        # 更新参数
        self.W2 -= lr * grad_W2
        self.b2 -= lr * grad_b2
        self.W1 -= lr * grad_W1
        self.b1 -= lr * grad_b1
        
        return grad_W1, grad_b1, grad_W2, grad_b2
    
    def get_params(self):
        """获取参数"""
        return {
            'W1': self.W1.tolist(),
            'b1': self.b1.tolist(),
            'W2': self.W2.tolist(),
            'b2': self.b2.tolist()
        }
    
    def set_params(self, params):
        """设置参数"""
        self.W1 = np.array(params['W1'])
        self.b1 = np.array(params['b1'])
        self.W2 = np.array(params['W2'])
        self.b2 = np.array(params['b2'])


class PPOAgentNumPy:
    """纯NumPy实现的PPO智能体"""
    
    def __init__(self, state_dim=None, action_dim=None, hidden_dim=None, 
                 lr=None, gamma=None, gae_lambda=None, clip_epsilon=None):
        self.state_dim = state_dim or RL_CONFIG['STATE_DIM']
        self.action_dim = action_dim or RL_CONFIG['ACTION_DIM']
        self.hidden_dim = hidden_dim or RL_CONFIG['HIDDEN_DIM']
        
        # 策略网络 (Actor)
        self.policy_net = SimpleNetwork(
            self.state_dim, self.hidden_dim, self.action_dim
        )
        
        # 价值网络 (Critic)
        self.value_net = SimpleNetwork(
            self.state_dim, self.hidden_dim, 1
        )
        
        self.lr = RL_CONFIG['LR']
        self.gamma = RL_CONFIG['GAMMA']
        self.gae_lambda = RL_CONFIG['GAE_LAMBDA']
        self.clip_epsilon = RL_CONFIG['CLIP_EPSILON']
        self.epsilon = RL_CONFIG.get('EPSILON', 0.2)  # 探索率
        
        # 训练指标
        self.training_history = []
        self.current_episode = 0
        
    def select_action(self, state, deterministic=False):
        """选择动作"""
        state = np.array(state).reshape(1, -1)
        
        # 获取动作概率
        logits = self.policy_net.forward(state)
        probs = self._softmax(logits)
        
        # 获取状态价值
        value = self.value_net.forward(state)[0, 0]
        
        if deterministic:
            action = np.argmax(probs[0])
        else:
            action = np.random.choice(self.action_dim, p=probs[0])
        
        # 计算log概率
        log_prob = np.log(probs[0, action] + 1e-10)
        
        return action, log_prob, value, probs[0]
    
    def _softmax(self, x):
        """Softmax函数"""
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    def compute_gae(self, rewards, values, next_values, dones):
        """计算广义优势估计"""
        advantages = []
        gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = next_values[-1]
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        return np.array(advantages)
    
    def update(self, states, actions, old_log_probs, advantages, returns):
        """更新策略和价值网络"""
        states = np.array(states)
        actions = np.array(actions)
        old_log_probs = np.array(old_log_probs)
        advantages = np.array(advantages)
        returns = np.array(returns)
        
        # 归一化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 策略更新
        for _ in range(10):  # 简化：固定10次迭代
            # 前向传播
            logits = self.policy_net.forward(states)
            probs = self._softmax(logits)
            
            # 获取选中动作的概率
            action_probs = probs[np.arange(len(actions)), actions]
            new_log_probs = np.log(action_probs + 1e-10)
            
            # 计算比率
            ratio = np.exp(new_log_probs - old_log_probs)
            
            # PPO损失
            surr1 = ratio * advantages
            surr2 = np.clip(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            policy_loss = -np.mean(np.minimum(surr1, surr2))
            
            # 策略梯度（简化版）
            grad = np.zeros_like(logits)
            for i in range(len(actions)):
                grad[i, actions[i]] = -advantages[i] * ratio[i]
            grad /= len(actions)
            
            # 更新策略网络（简化SGD）
            self.policy_net.W2 -= self.lr * np.dot(self.policy_net.a1.T, grad)
        
        # 价值更新
        for _ in range(10):
            values = self.value_net.forward(states).flatten()
            value_loss = np.mean((values - returns) ** 2)
            
            # 价值梯度
            grad = 2 * (values - returns).reshape(-1, 1) / len(returns)
            self.value_net.W2 -= self.lr * np.dot(self.value_net.a1.T, grad)
        
        # 计算熵
        logits = self.policy_net.forward(states)
        probs = self._softmax(logits)
        entropy = -np.mean(np.sum(probs * np.log(probs + 1e-10), axis=-1))
        
        # 解释方差
        explained_var = 1 - np.var(returns - values) / (np.var(returns) + 1e-8)
        
        return {
            'policy_loss': float(policy_loss),
            'value_loss': float(value_loss),
            'entropy': float(entropy),
            'explained_variance': float(explained_var)
        }
    
    def save(self, path):
        """保存模型"""
        model_data = {
            'policy': self.policy_net.get_params(),
            'value': self.value_net.get_params(),
            'config': RL_CONFIG,
            'training_history': self.training_history
        }
        
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        with open(path, 'w') as f:
            json.dump(model_data, f)
    
    def load(self, path):
        """加载模型"""
        if not os.path.exists(path):
            return False
        
        with open(path, 'r') as f:
            model_data = json.load(f)
        
        self.policy_net.set_params(model_data['policy'])
        self.value_net.set_params(model_data['value'])
        self.training_history = model_data.get('training_history', [])
        
        return True
    
    def train_episode(self, env):
        """训练一个回合"""
        obs = env.reset()
        done = False
        
        states = []
        actions = []
        rewards = []
        values = []
        log_probs = []
        dones = []
        
        total_reward = 0
        
        while not done:
            # 选择动作
            action, log_prob, value, probs = self.select_action(obs)
            
            # 执行动作
            next_obs, reward, done, info = env.step(action)
            
            # 存储数据
            states.append(obs)
            actions.append(action)
            rewards.append(reward)
            values.append(value)
            log_probs.append(log_prob)
            dones.append(float(done))
            
            total_reward += reward
            obs = next_obs
        
        # 计算GAE
        next_values = values[1:] + [0]
        advantages = self.compute_gae(rewards, values, next_values, dones)
        
        # 计算回报
        returns = []
        R = 0
        for r, done in zip(reversed(rewards), reversed(dones)):
            R = r + self.gamma * R * (1 - done)
            returns.insert(0, R)
        
        # 更新网络
        metrics = self.update(states, actions, log_probs, advantages, returns)
        
        # 记录历史
        self.current_episode += 1
        self.training_history.append({
            'episode': self.current_episode,
            'reward': total_reward,
            **metrics
        })
        
        return total_reward, metrics
    
    def get_q_values(self, state):
        """获取Q值（动作价值估计）"""
        state = np.array(state).reshape(1, -1)
        logits = self.policy_net.forward(state)
        # 使用logits作为Q值估计
        return logits[0]
    
    def predict(self, state, deterministic=False, temperature=1.5):
        """预测接口（兼容torch版本）
        返回: (action_index, probs)  动作索引(0-4)和概率分布
        temperature: 温度参数，>1增加随机性，让策略更灵活
        """
        state = np.array(state).reshape(1, -1)
        logits = self.policy_net.forward(state)
        
        # 应用温度参数
        logits = logits / temperature
        probs = self._softmax(logits)[0]
        
        if deterministic:
            action = np.argmax(probs)
        else:
            # epsilon贪婪 + 概率采样
            if np.random.random() < self.epsilon:
                action = np.random.choice(self.action_dim)
            else:
                action = np.random.choice(self.action_dim, p=probs)
        
        # 返回动作索引(0-4)和概率，不是功率值！
        return action, probs
    
    def get_network_structure(self):
        """获取网络结构信息"""
        return {
            'input_dim': self.state_dim,
            'hidden_dim': self.hidden_dim,
            'output_dim': self.action_dim,
            'policy_params': self._count_params(self.policy_net),
            'value_params': self._count_params(self.value_net)
        }
    
    def _count_params(self, net):
        """计算参数数量"""
        return (net.W1.size + net.b1.size + net.W2.size + net.b2.size)


class RuleAgent:
    """规则策略智能体（用于对比）"""
    
    def __init__(self):
        self.actions = ACTION_SPACE
        self.action_names = ACTION_NAMES
    
    def select_action(self, state):
        """基于规则选择动作"""
        hour, pv, load, soc, price = state
        
        net_power = pv - load
        
        # 规则逻辑
        if net_power > 10:  # 光伏富余
            if soc < 0.8:
                return 4 if net_power > 20 else 3  # 大功率/小功率充电
            else:
                return 2  # 待机
        elif net_power < -10:  # 负荷大于光伏
            if soc > 0.3:
                return 0 if abs(net_power) > 20 else 1  # 大功率/小功率放电
            else:
                return 2  # 待机
        else:
            # 根据电价调整
            if price > 0.8 and soc > 0.4:
                return 1  # 小功率放电（峰时用电）
            elif price < 0.4 and soc < 0.9:
                return 3  # 小功率充电（谷时充电）
            else:
                return 2  # 待机
    
    def predict(self, state):
        """预测接口"""
        action = self.select_action(state)
        return {
            'action': action,
            'action_name': self.action_names[action],
            'power': self.actions[action]
        }
