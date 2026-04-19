"""
微电网环境模块
实现Gym风格的强化学习环境
"""

import numpy as np
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass


@dataclass
class MicrogridState:
    """微电网状态数据类"""
    hour: int
    pv_power: float
    load_power: float
    battery_soc: float
    electricity_price: float
    temperature: float = 25.0
    
    def to_array(self) -> np.ndarray:
        """转换为numpy数组（用于RL输入）"""
        return np.array([
            self.hour / 24.0,
            self.pv_power / 50.0,
            self.load_power / 60.0,
            self.battery_soc,
            self.electricity_price / 1.2
        ], dtype=np.float32)
    
    def to_dict(self) -> Dict:
        """转换为字典（用于显示）"""
        return {
            'hour': self.hour,
            'pv_power': round(self.pv_power, 2),
            'load_power': round(self.load_power, 2),
            'battery_soc': round(self.battery_soc, 4),
            'electricity_price': round(self.electricity_price, 3),
            'temperature': round(self.temperature, 1)
        }


class MicrogridEnvironment:
    """
    微电网强化学习环境
    
    状态空间: [hour, pv, load, soc, price]
    动作空间: 离散5个动作 [-20, -10, 0, 10, 20] kW
    
    奖励函数: -成本 - SOC偏离惩罚
    """
    
    def __init__(self, config: Dict = None, data_loader=None):
        self.config = config or {
            'PV_MAX': 50.0,
            'BATTERY_CAPACITY': 100.0,
            'BATTERY_MAX_POWER': 20.0,
            'BATTERY_EFFICIENCY': 0.95,
            'BATTERY_MIN_SOC': 0.1,
            'BATTERY_MAX_SOC': 0.9,
            'ELECTRICITY_PRICE': [0.3] * 24,
        }
        
        self.data_loader = data_loader
        self.current_date = None
        self.day_data = None
        
        # 动作定义
        self.actions = {
            0: {'name': '大功率放电', 'power': -20, 'desc': '电池大功率放电供应负荷'},
            1: {'name': '小功率放电', 'power': -10, 'desc': '电池小功率放电供应负荷'},
            2: {'name': '待机', 'power': 0, 'desc': '电池不工作'},
            3: {'name': '小功率充电', 'power': 10, 'desc': '电池小功率充电储能'},
            4: {'name': '大功率充电', 'power': 20, 'desc': '电池大功率充电储能'},
        }
        
        self.reset()
    
    def set_date(self, date_str: str):
        """设置运行日期（使用真实数据）"""
        self.current_date = date_str
        if self.data_loader:
            self.day_data = self.data_loader.get_day_data(date_str)
    
    def reset(self, seed: Optional[int] = None, date: Optional[str] = None) -> np.ndarray:
        """重置环境"""
        if seed is not None:
            np.random.seed(seed)
        
        if date:
            self.set_date(date)
        
        self.hour = 0
        self.soc = 0.5
        self.total_cost = 0.0
        self.total_reward = 0.0
        self.done = False
        self.history = []
        self.episode_data = {
            'states': [],
            'actions': [],
            'rewards': [],
            'costs': [],
            'q_values': []  # 存储Q值用于可视化
        }
        
        return self._get_obs()
    
    def _get_pv(self, hour: int) -> float:
        """获取光伏出力"""
        if self.day_data and self.day_data['pv'] is not None:
            return self.day_data['pv'][hour]
        
        # 模拟数据
        if 6 <= hour <= 18:
            return self.config['PV_MAX'] * np.sin(np.pi * (hour - 6) / 12)
        return 0.0
    
    def _get_load(self, hour: int) -> float:
        """获取负荷功率"""
        if self.day_data and self.day_data['load'] is not None:
            return self.day_data['load'][hour]
        
        # 模拟数据
        base = 30.0
        if 8 <= hour <= 22:
            peak = 20.0
        else:
            peak = 5.0
        return max(10.0, base + peak + np.random.normal(0, 2.0))
    
    def _get_price(self, hour: int) -> float:
        """获取电价"""
        if self.day_data and self.day_data['price'] is not None:
            return self.day_data['price'][hour]
        
        prices = self.config.get('ELECTRICITY_PRICE', [0.3] * 24)
        return prices[min(hour, 23)]
    
    def _get_temperature(self, hour: int) -> float:
        """获取温度"""
        if self.day_data and self.day_data['temperature'] is not None:
            return self.day_data['temperature'][hour]
        return 25.0
    
    def _get_obs(self) -> np.ndarray:
        """获取当前观测"""
        hour = min(self.hour, 23)
        
        state = MicrogridState(
            hour=self.hour,
            pv_power=self._get_pv(hour),
            load_power=self._get_load(hour),
            battery_soc=self.soc,
            electricity_price=self._get_price(hour),
            temperature=self._get_temperature(hour)
        )
        
        self.current_state = state
        return state.to_array()
    
    def get_state_dict(self) -> Dict:
        """获取当前状态字典"""
        return self.current_state.to_dict()
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        执行动作，返回 (next_obs, reward, done, info)
        """
        # 获取动作对应的功率
        power = self.actions[action]['power']
        
        # 约束功率
        power = np.clip(power, 
                       -self.config['BATTERY_MAX_POWER'],
                       self.config['BATTERY_MAX_POWER'])
        
        # 获取当前状态
        hour = min(self.hour, 23)
        pv = self._get_pv(hour)
        load = self._get_load(hour)
        price = self._get_price(hour)
        
        # 考虑充放电效率
        if power > 0:  # 充电
            actual_power = power * self.config['BATTERY_EFFICIENCY']
        else:  # 放电
            actual_power = power / self.config['BATTERY_EFFICIENCY']
        
        # 功率平衡计算
        net_power = pv + power - load
        
        # 更新SOC
        self.soc += actual_power / self.config['BATTERY_CAPACITY']
        self.soc = np.clip(self.soc, 
                          self.config['BATTERY_MIN_SOC'],
                          self.config['BATTERY_MAX_SOC'])
        
        # 计算成本
        if net_power < 0:  # 从电网购电
            cost = -net_power * price
            grid_status = 'buying'
        else:  # 向电网售电
            cost = -net_power * price * 0.8
            grid_status = 'selling'
        
        self.total_cost += cost
        
        # 奖励函数设计
        # 1. 经济奖励（负成本）
        economic_reward = -cost
        
        # 2. SOC管理奖励（放宽到30%-70%为舒适区）
        # 降低惩罚，允许更灵活的SOC范围
        if 0.3 <= self.soc <= 0.7:
            soc_penalty = 0  # 舒适区内无惩罚
        else:
            # 超出舒适区才惩罚
            soc_penalty = -0.05 * (abs(self.soc - 0.5) - 0.2)
        
        # 3. 光伏利用奖励（鼓励在光伏充足时充电）
        pv_utilization_reward = 0
        if pv > load and action >= 3:  # 光伏富余且充电
            pv_utilization_reward = 0.1 * (pv - load) / 10  # 奖励利用光伏
        
        # 4. 放电激励（在光伏不足时鼓励放电）
        discharge_incentive = 0
        if pv < load * 0.5 and action <= 1:  # 光伏不足且放电
            discharge_incentive = 0.15 * (load - pv) / 20  # 奖励放电降低成本
        
        # 5. 动作平滑奖励（避免频繁切换）
        smooth_penalty = 0
        if len(self.history) > 0:
            last_action = self.history[-1]['action']
            if abs(action - last_action) > 2:
                smooth_penalty = -0.03  # 降低平滑惩罚
        
        reward = economic_reward + soc_penalty + pv_utilization_reward + discharge_incentive + smooth_penalty
        self.total_reward += reward
        
        # 记录历史
        step_data = {
            'hour': self.hour,
            'pv': pv,
            'load': load,
            'action': action,
            'action_name': self.actions[action]['name'],
            'power': power,
            'soc': self.soc,
            'net_power': net_power,
            'grid_status': grid_status,
            'price': price,
            'cost': cost,
            'reward': reward,
            'economic_reward': economic_reward,
            'soc_penalty': soc_penalty
        }
        
        self.history.append(step_data)
        self.episode_data['states'].append(self.current_state.to_array())
        self.episode_data['actions'].append(action)
        self.episode_data['rewards'].append(reward)
        self.episode_data['costs'].append(cost)
        
        # 时间推进
        self.hour += 1
        self.done = (self.hour >= 24)
        
        # 额外信息
        info = {
            'cost': cost,
            'total_cost': self.total_cost,
            'total_reward': self.total_reward,
            'grid_status': grid_status,
            'step_data': step_data
        }
        
        return self._get_obs(), reward, self.done, info
    
    def get_episode_summary(self) -> Dict:
        """获取回合摘要"""
        if len(self.history) == 0:
            return {}
        
        total_cost = sum(h['cost'] for h in self.history)
        total_reward = sum(h['reward'] for h in self.history)
        avg_soc = sum(h['soc'] for h in self.history) / len(self.history)
        
        # 统计动作使用
        action_counts = {}
        for h in self.history:
            action = h['action']
            action_counts[action] = action_counts.get(action, 0) + 1
        
        # 购售电统计
        buy_cost = sum(h['cost'] for h in self.history if h['grid_status'] == 'buying')
        sell_revenue = sum(-h['cost'] for h in self.history if h['grid_status'] == 'selling')
        
        return {
            'total_cost': round(total_cost, 2),
            'total_reward': round(total_reward, 2),
            'avg_soc': round(avg_soc * 100, 2),
            'action_counts': action_counts,
            'buy_cost': round(buy_cost, 2),
            'sell_revenue': round(sell_revenue, 2),
            'net_cost': round(total_cost, 2),
            'history': self.history
        }
    
    def render(self) -> str:
        """文本渲染当前状态"""
        state = self.get_state_dict()
        return f"""
        Time: {state['hour']:02d}:00
        PV: {state['pv_power']:6.2f} kW
        Load: {state['load_power']:6.2f} kW
        SOC: {state['battery_soc']*100:6.2f}%
        Price: {state['electricity_price']:6.3f} $/kWh
        Total Cost: {self.total_cost:8.2f} $
        """


class MicrogridEnvVec:
    """向量化环境（用于并行训练）"""
    
    def __init__(self, num_envs: int = 4, config: Dict = None):
        self.num_envs = num_envs
        self.envs = [MicrogridEnvironment(config) for _ in range(num_envs)]
    
    def reset(self):
        """重置所有环境"""
        obs = [env.reset() for env in self.envs]
        return np.array(obs)
    
    def step(self, actions):
        """并行执行动作"""
        results = [env.step(a) for env, a in zip(self.envs, actions)]
        obs, rewards, dones, infos = zip(*results)
        return np.array(obs), np.array(rewards), np.array(dones), infos


if __name__ == '__main__':
    # 测试环境
    print("="*50)
    print("测试微电网环境")
    print("="*50)
    
    env = MicrogridEnvironment()
    obs = env.reset()
    
    print(f"初始观测: {obs}")
    print(f"状态: {env.get_state_dict()}")
    
    total_reward = 0
    for t in range(24):
        action = np.random.randint(0, 5)
        obs, reward, done, info = env.step(action)
        total_reward += reward
        
        if t < 3:  # 只打印前3步
            print(f"\nStep {t}:")
            print(f"  Action: {action} ({env.actions[action]['name']})")
            print(f"  Reward: {reward:.2f}")
            print(f"  Cost: {info['cost']:.2f}")
            print(f"  SOC: {env.soc:.2f}")
    
    print(f"\n总奖励: {total_reward:.2f}")
    
    summary = env.get_episode_summary()
    print(f"\n回合摘要:")
    for key, value in summary.items():
        if key != 'history':
            print(f"  {key}: {value}")
