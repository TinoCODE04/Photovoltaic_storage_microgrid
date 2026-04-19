"""
系统配置文件
"""

# 微电网参数配置
GRID_CONFIG = {
    # 光伏参数
    'PV_MAX': 50.0,  # kW
    'PV_EFFICIENCY': 0.18,
    
    # 电池参数
    'BATTERY_CAPACITY': 100.0,  # kWh
    'BATTERY_MAX_POWER': 20.0,  # kW
    'BATTERY_EFFICIENCY': 0.95,
    'BATTERY_MIN_SOC': 0.1,
    'BATTERY_MAX_SOC': 0.9,
    
    # 分时电价 (24小时)
    'ELECTRICITY_PRICE': [
        0.3, 0.3, 0.3, 0.3, 0.3,  # 0-4点 (谷)
        0.5, 0.8, 1.0, 1.0,        # 5-8点 (峰)
        0.8, 0.6, 0.5, 0.5, 0.5,   # 9-13点 (平)
        0.6, 0.8, 1.0, 1.2, 1.2,   # 14-18点 (峰)
        1.0, 0.8, 0.5, 0.3, 0.3    # 19-23点 (谷)
    ],
    
    # 时间参数
    'TIME_STEP': 1,  # 小时
    'DAY_HOURS': 24,
}

# RL训练参数
RL_CONFIG = {
    'STATE_DIM': 5,
    'ACTION_DIM': 5,
    'HIDDEN_DIM': 128,
    'GAMMA': 0.99,
    'GAE_LAMBDA': 0.95,
    'LR': 0.001,
    'CLIP_EPSILON': 0.2,
    'EPSILON': 0.3,  # 增加探索率，让策略更灵活
    'ENTROPY_COEF': 0.05,  # 增加熵奖励，鼓励探索
    'BATCH_SIZE': 32,
    'EPISODES': 1000,
    'MAX_STEPS': 24,
}

# 数据文件路径
DATA_PATHS = {
    'pv_data': 'data/pv_data.csv',
    'load_data': 'data/load_data.csv',
    'price_data': 'data/price_data.csv',
    'weather_data': 'data/weather_data.csv',
    'model_save': 'models/rl_model.pth',
    'training_log': 'logs/training.log',
}

# 动作空间定义
ACTIONS = {
    0: {'name': '大功率放电', 'power': -20, 'color': '#e74c3c'},
    1: {'name': '小功率放电', 'power': -10, 'color': '#e67e22'},
    2: {'name': '待机', 'power': 0, 'color': '#95a5a6'},
    3: {'name': '小功率充电', 'power': 10, 'color': '#27ae60'},
    4: {'name': '大功率充电', 'power': 20, 'color': '#2ecc71'},
}

# 动作空间数组（用于numpy版本）
ACTION_SPACE = [-20, -10, 0, 10, 20]
ACTION_NAMES = ['大功率放电', '小功率放电', '待机', '小功率充电', '大功率充电']
