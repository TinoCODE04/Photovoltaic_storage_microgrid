# 光储微电网能量管理系统

基于深度强化学习（PPO算法）的智能微电网能量调度系统。

## 系统架构

```
microgrid_system/
├── app.py              # Flask Web应用主文件
├── config.py           # 系统配置参数
├── data_loader.py      # 数据加载和生成模块
├── environment.py      # 微电网环境（RL环境）
├── rl_agent.py         # PPO强化学习智能体
├── run.py              # 系统启动脚本
├── requirements.txt    # Python依赖
├── data/               # 数据集目录
│   ├── pv_data.csv     # 光伏数据
│   ├── load_data.csv   # 负荷数据
│   ├── price_data.csv  # 电价数据
│   └── weather_data.csv # 天气数据
├── models/             # 模型保存目录
├── templates/          # HTML模板
│   ├── index.html      # 主页面
│   ├── training.html   # 训练监控
│   ├── visualization.html # 可视化分析
│   └── comparison.html # 策略对比
└── README.md           # 项目文档
```

## 功能特性

### 1. 强化学习核心功能
- **PPO算法实现**：完整的策略网络和价值网络
- **实时Q值可视化**：显示每个动作的Q值估计
- **动作概率分布**：展示策略网络输出的动作概率
- **训练过程监控**：实时显示奖励曲线和损失曲线
- **神经网络结构可视化**：展示Actor-Critic网络架构

### 2. 数据集
- **光伏数据**：365天模拟数据，考虑季节和天气因素
- **负荷数据**：365天模拟数据，区分工作日/周末
- **电价数据**：分时电价，峰谷平三段
- **天气数据**：温度、湿度、太阳辐射

### 3. Web界面
- **实时监控**：功率曲线、SOC变化、累计成本
- **RL决策可视化**：Q值条形图、动作概率、状态价值
- **训练监控**：实时训练进度、损失曲线
- **策略对比**：RL vs 规则策略性能对比

## 安装运行

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动系统

```bash
python run.py
```

### 3. 访问系统

打开浏览器访问：`http://localhost:5000`

## 使用说明

### 首页 - 实时调度
1. 选择日期（或随机）
2. 选择调度策略（RL/规则）
3. 点击"运行调度"
4. 查看实时图表和RL决策可视化

### 训练监控
1. 设置训练回合数
2. 点击"开始训练"
3. 实时监控训练进度
4. 查看奖励曲线和损失曲线

### 策略对比
1. 设置测试次数
2. 点击"开始对比"
3. 查看成本对比、SOC曲线对比

## 强化学习相关功能

### 状态空间
- 时间（小时）
- 光伏出力
- 负荷功率
- 电池SOC
- 电价

### 动作空间
- 0: 大功率放电 (-20kW)
- 1: 小功率放电 (-10kW)
- 2: 待机 (0kW)
- 3: 小功率充电 (+10kW)
- 4: 大功率充电 (+20kW)

### 奖励函数
```
Reward = -成本 - 0.1×|SOC-0.5| - 动作平滑惩罚
```

### 网络结构
- **策略网络（Actor）**：输入5维 → 隐藏层128 → 输出5维
- **价值网络（Critic）**：输入5维 → 隐藏层128 → 输出1维

## API接口

### 环境控制
- `POST /api/environment/reset` - 重置环境
- `POST /api/environment/run` - 运行完整调度

### 智能体
- `POST /api/agent/predict` - 智能体预测
- `GET /api/agent/network` - 获取网络结构

### 训练
- `POST /api/training/start` - 开始训练
- `GET /api/training/progress` - 获取训练进度

### 数据
- `GET /api/data/statistics` - 数据统计
- `GET /api/data/<type>` - 获取指定类型数据

## 技术栈

- **后端**：Flask + Python
- **前端**：HTML5 + JavaScript + ECharts
- **RL框架**：PyTorch + 自定义PPO
- **数据处理**：Pandas + NumPy

## 项目特点

1. **完整的RL流程**：从环境定义到训练部署
2. **丰富的可视化**：Q值、概率、网络结构
3. **真实数据集**：365天多维度数据
4. **Web界面**：直观易用的操作界面
5. **模块化设计**：代码结构清晰，易于扩展
