"""
Flask Web应用主文件
提供RESTful API和Web界面
"""

from flask import Flask, render_template, jsonify, request, send_file
from flask_cors import CORS
import os
import json
import numpy as np
from datetime import datetime, timedelta
import threading
import pandas as pd

from config import GRID_CONFIG, RL_CONFIG, ACTIONS
from data_loader import DataLoader
from environment import MicrogridEnvironment

# 尝试导入torch版本，失败则使用numpy版本
# 默认使用NumPy版本，除非环境变量 MICROGRID_USE_TORCH 被设置为 '1' 或 'true'
USE_TORCH = str(os.environ.get('MICROGRID_USE_TORCH', '0')).lower() in ('1', 'true', 'yes')

if USE_TORCH:
    try:
        import torch
        from rl_agent import PPOAgent
        USE_TORCH = True
        print("使用PyTorch版本 (MICROGRID_USE_TORCH=1)")
    except Exception:
        # 无法使用 torch 时回退到 NumPy 版本
        from rl_agent_numpy import PPOAgentNumPy as PPOAgent
        USE_TORCH = False
        print("无法加载PyTorch，回退到NumPy版本")
else:
    from rl_agent_numpy import PPOAgentNumPy as PPOAgent
    USE_TORCH = False
    print("强制使用NumPy版本（未启用MICROGRID_USE_TORCH）")

app = Flask(__name__)
CORS(app)

# 全局变量
env = None
agent = None
data_loader = None
training_thread = None
training_status = {'running': False, 'progress': 0, 'episode': 0}


def init_system():
    """初始化系统"""
    global env, agent, data_loader
    
    # 创建目录
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    # 初始化数据加载器
    data_loader = DataLoader('data')
    
    # 生成数据（如果不存在）
    if not os.path.exists('data/pv_data.csv'):
        print("生成数据集...")
        data_loader.generate_pv_data(days=365)
        data_loader.generate_load_data(days=365)
        data_loader.generate_price_data(days=365)
        data_loader.generate_weather_data(days=365)
    
    # 初始化环境
    env = MicrogridEnvironment(GRID_CONFIG, data_loader)
    
    # 初始化或加载智能体
    agent = PPOAgent(
        state_dim=RL_CONFIG['STATE_DIM'],
        action_dim=RL_CONFIG['ACTION_DIM'],
        hidden_dim=RL_CONFIG['HIDDEN_DIM'],
        lr=RL_CONFIG['LR'],
        gamma=RL_CONFIG['GAMMA']
    )
    
    # 尝试加载已有模型，但使用新策略（探索模式）
    if os.path.exists('models/ppo_model.pt'):
        try:
            loaded = agent.load('models/ppo_model.pt')
        except Exception as e:
            loaded = False
            print(f"加载模型时出现错误: {e}")

        if loaded:
            print("已加载预训练模型（启用探索模式）")
            # 增加探索，让策略更灵活
            try:
                agent.epsilon = 0.5  # 提高探索率
            except Exception:
                pass
        else:
            print("存在模型文件但加载失败，继续使用随机策略")
    else:
        print("未找到模型，将使用随机策略")
    
    print("系统初始化完成")


# ==================== 页面路由 ====================

@app.route('/')
def index():
    """主页面"""
    return render_template('index.html')


@app.route('/training')
def training_page():
    """训练监控页面"""
    return render_template('training.html')


@app.route('/visualization')
def visualization_page():
    """可视化页面"""
    return render_template('visualization.html')


@app.route('/comparison')
def comparison_page():
    """策略对比页面"""
    return render_template('comparison.html')


# ==================== API路由 ====================

@app.route('/api/status')
def get_status():
    """获取系统状态"""
    return jsonify({
        'status': 'ok',
        'model_loaded': agent is not None,
        'training': training_status,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/config')
def get_config():
    """获取系统配置"""
    return jsonify({
        'grid': GRID_CONFIG,
        'rl': RL_CONFIG,
        'actions': ACTIONS
    })


@app.route('/api/data/statistics')
def get_data_statistics():
    """获取数据统计"""
    stats = data_loader.get_statistics()
    return jsonify(stats)


@app.route('/api/data/<data_type>')
def get_data(data_type):
    """获取指定类型的数据"""
    date = request.args.get('date')
    df = data_loader.load_data(data_type, date)
    
    # 限制返回数量
    if len(df) > 1000:
        df = df.sample(1000)
    
    return jsonify({
        'type': data_type,
        'count': len(df),
        'data': df.to_dict('records')
    })


@app.route('/api/data/dates')
def get_available_dates():
    """获取可用日期列表"""
    df = data_loader.load_data('pv')
    dates = df['date'].unique().tolist()
    return jsonify({'dates': dates})  # 返回所有日期


@app.route('/api/environment/reset', methods=['POST'])
def reset_environment():
    """重置环境 - 使用全局环境（用于初始化状态显示）"""
    data = request.json or {}
    date = data.get('date')
    
    if date:
        env.set_date(date)
    else:
        # 随机选择一天
        import random
        all_dates = data_loader.load_data('pv')['date'].unique().tolist()
        if all_dates:
            env.set_date(random.choice(all_dates))
    
    obs = env.reset()
    
    return jsonify({
        'success': True,
        'state': env.get_state_dict(),
        'observation': obs.tolist()
    })


@app.route('/api/environment/step', methods=['POST'])
def environment_step():
    """执行一步"""
    data = request.json or {}
    action = data.get('action', 2)
    
    obs, reward, done, info = env.step(action)
    
    # 获取Q值
    q_values = agent.get_q_values(obs).tolist()
    
    return jsonify({
        'success': True,
        'state': env.get_state_dict(),
        'observation': obs.tolist(),
        'reward': reward,
        'done': done,
        'info': info,
        'q_values': q_values,
        'action_probs': agent.predict(obs)[1].tolist()
    })


@app.route('/api/environment/run', methods=['POST'])
def run_episode():
    """运行完整一天 - 每个请求独立环境，避免互相干扰"""
    data = request.json or {}
    agent_type = data.get('agent', 'rl')  # 'rl' or 'rule'
    date = data.get('date')
    
    # 为每个请求创建独立的环境实例
    from environment import MicrogridEnvironment
    local_env = MicrogridEnvironment(data_loader=data_loader)
    
    if date:
        local_env.set_date(date)
    
    local_env.reset()
    history = []
    
    while not local_env.done:
        state = local_env._get_obs()
        
        if agent_type == 'rl':
            action, _ = agent.predict(state)
        else:
            # 规则策略
            hour = int(state[0] * 24)
            soc = state[3]
            price = state[4] * 1.2
            
            if price < 0.5 and soc < 0.7:
                action = 4
            elif price > 0.8 and soc > 0.3:
                action = 0
            else:
                action = 2
        
        obs, reward, done, info = local_env.step(action)
        
        # 获取Q值、动作概率和状态价值
        q_values = agent.get_q_values(obs).tolist()
        _, probs = agent.predict(obs)
        
        # 获取状态价值
        if USE_TORCH:
            state_value = agent.value_net(torch.FloatTensor(obs).unsqueeze(0).to(agent.device)).item()
        else:
            _, _, state_value, _ = agent.select_action(obs)
        
        history.append({
            **info['step_data'],
            'q_values': q_values,
            'action_probs': probs.tolist(),
            'state_value': float(state_value)
        })
    
    summary = local_env.get_episode_summary()
    
    return jsonify({
        'success': True,
        'agent': agent_type,
        'history': history,
        'summary': summary
    })


@app.route('/api/agent/predict', methods=['POST'])
def agent_predict():
    """智能体预测"""
    data = request.json or {}
    state = np.array(data.get('state', [0, 0, 0, 0, 0]))
    
    action, probs = agent.predict(state)
    q_values = agent.get_q_values(state).tolist()
    
    # 兼容torch和numpy版本
    if USE_TORCH:
        value = agent.value_net(torch.FloatTensor(state).unsqueeze(0).to(agent.device)).item()
    else:
        _, _, value, _ = agent.select_action(state)
    
    return jsonify({
        'action': int(action),
        'action_name': ACTIONS[int(action)]['name'],
        'probabilities': probs.tolist(),
        'q_values': q_values,
        'state_value': float(value)
    })


@app.route('/api/agent/network')
def get_network_structure():
    """获取网络结构"""
    structure = agent.get_network_structure()
    return jsonify(structure)


@app.route('/api/agent/qvalues', methods=['POST'])
def get_qvalues():
    """获取Q值可视化数据"""
    data = request.json or {}
    
    # 生成不同SOC下的Q值
    soc_range = np.linspace(0.1, 0.9, 20)
    hour = data.get('hour', 12)
    pv = data.get('pv', 25)
    load = data.get('load', 35)
    price = data.get('price', 0.8)
    
    q_values_list = []
    for soc in soc_range:
        state = np.array([hour/24, pv/50, load/60, soc, price/1.2])
        q_values = agent.get_q_values(state)
        q_values_list.append({
            'soc': soc,
            'q_values': q_values.tolist()
        })
    
    return jsonify({
        'soc_range': soc_range.tolist(),
        'q_values': q_values_list
    })


@app.route('/api/training/start', methods=['POST'])
def start_training():
    """开始训练"""
    global training_thread, training_status
    
    if training_status['running']:
        return jsonify({'success': False, 'message': '训练已在进行中'})
    
    data = request.json or {}
    episodes = data.get('episodes', 100)
    
    def train():
        training_status['running'] = True
        training_status['progress'] = 0
        training_status['episode'] = 0
        
        for episode in range(1, episodes + 1):
            total_reward, metrics = agent.train_episode(env)
            
            training_status['episode'] = episode
            training_status['progress'] = int(episode / episodes * 100)
            training_status['last_reward'] = total_reward
            training_status['last_metrics'] = metrics
            
            # 每10回合保存
            if episode % 10 == 0:
                agent.save('models/ppo_model.pt')
        
        training_status['running'] = False
        agent.save('models/ppo_model.pt')
    
    training_thread = threading.Thread(target=train)
    training_thread.start()
    
    return jsonify({'success': True, 'message': '训练已开始'})


@app.route('/api/training/stop', methods=['POST'])
def stop_training():
    """停止训练"""
    training_status['running'] = False
    return jsonify({'success': True, 'message': '训练已停止'})


@app.route('/api/training/progress')
def get_training_progress():
    """获取训练进度"""
    return jsonify(training_status)


@app.route('/api/training/history')
def get_training_history():
    """获取训练历史"""
    return jsonify({
        'history': agent.training_history
    })


@app.route('/api/compare', methods=['POST'])
def compare_agents():
    """对比两种策略"""
    data = request.json or {}
    date = data.get('date')
    n_runs = data.get('n_runs', 5)
    
    results = {'rl': [], 'rule': []}
    
    for agent_type in ['rl', 'rule']:
        for run in range(n_runs):
            if date:
                env.set_date(date)
            env.reset()
            
            while not env.done:
                state = env._get_obs()
                
                if agent_type == 'rl':
                    action, _ = agent.predict(state)
                else:
                    hour = int(state[0] * 24)
                    soc = state[3]
                    price = state[4] * 1.2
                    
                    if price < 0.5 and soc < 0.7:
                        action = 4
                    elif price > 0.8 and soc > 0.3:
                        action = 0
                    else:
                        action = 2
                
                env.step(action)
            
            summary = env.get_episode_summary()
            results[agent_type].append(summary)
    
    # 计算统计
    rl_costs = [r['total_cost'] for r in results['rl']]
    rule_costs = [r['total_cost'] for r in results['rule']]
    
    comparison = {
        'rl': {
            'mean_cost': np.mean(rl_costs),
            'std_cost': np.std(rl_costs),
            'min_cost': np.min(rl_costs),
            'max_cost': np.max(rl_costs),
            'runs': results['rl']
        },
        'rule': {
            'mean_cost': np.mean(rule_costs),
            'std_cost': np.std(rule_costs),
            'min_cost': np.min(rule_costs),
            'max_cost': np.max(rule_costs),
            'runs': results['rule']
        },
        'savings': (1 - np.mean(rl_costs) / np.mean(rule_costs)) * 100
    }
    
    return jsonify({
        'success': True,
        'comparison': comparison
    })


# ==================== 主程序 ====================

if __name__ == '__main__':
    print("="*60)
    print("光储微电网能量管理系统 - Web服务")
    print("="*60)
    
    # 初始化
    init_system()
    
    print("\n启动Web服务...")
    print("访问: http://localhost:5000")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
