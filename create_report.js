const { Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType } = require('docx');
const fs = require('fs');

const doc = new Document({
  styles: {
    default: {
      document: {
        run: { font: '宋体', size: 24 }
      }
    },
    paragraphStyles: [
      {
        id: 'Heading1',
        name: 'Heading 1',
        basedOn: 'Normal',
        next: 'Normal',
        quickFormat: true,
        run: { size: 32, bold: true, font: '黑体' },
        paragraph: { spacing: { before: 240, after: 120 } }
      },
      {
        id: 'Heading2',
        name: 'Heading 2',
        basedOn: 'Normal',
        next: 'Normal',
        quickFormat: true,
        run: { size: 28, bold: true, font: '黑体' },
        paragraph: { spacing: { before: 200, after: 100 } }
      }
    ]
  },
  sections: [{
    properties: {
      page: {
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 }
      }
    },
    children: [
      // 3.1 概述
      new Paragraph({
        heading: HeadingLevel.HEADING_1,
        children: [new TextRun('3.1 概述')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('随着全球能源结构转型和"双碳"目标的推进，分布式光伏发电与储能系统的协同优化调度成为电力系统领域的研究热点。传统的微电网能量管理主要依赖人工经验或固定规则进行调度，难以应对源荷双侧的不确定性，导致能源利用效率低下、运行成本偏高。')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('本实验设计并实现了一套基于深度强化学习（Deep Reinforcement Learning, DRL）的光储微电网能量管理系统。系统以微电网为研究对象，综合考虑光伏发电、储能电池、负荷需求及分时电价等多源异构信息，构建强化学习环境，采用近端策略优化（Proximal Policy Optimization, PPO）算法训练智能体，实现电池充放电策略的自主优化决策。')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('系统核心功能包括：（1）基于物理模型的365天多维度数据集生成，涵盖光伏出力、负荷需求、分时电价及天气信息；（2）Gym风格的微电网强化学习环境，定义状态空间、动作空间及奖励函数；（3）PPO算法实现，包括策略网络和价值网络；（4）Web可视化界面，支持实时调度监控、训练过程可视化、策略对比分析等功能。通过对比强化学习策略与传统规则策略，验证智能调度在降低运行成本、提升能源利用效率方面的优势。')]
      }),
      
      // 3.2 相关技术
      new Paragraph({
        heading: HeadingLevel.HEADING_1,
        children: [new TextRun('3.2 相关技术')]
      }),
      
      // 3.2.1 微电网能量管理
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun('3.2.1 微电网能量管理')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('微电网（Microgrid）是由分布式电源、储能装置、能量转换装置、负荷及监控保护装置组成的小型发配电系统，可实现自我控制、保护和管理。能量管理是微电网的核心功能，其目标是在满足负荷需求的前提下，优化分布式电源出力和储能调度，实现经济运行。')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('传统能量管理方法主要包括：（1）基于规则的调度，如"光伏优先、储能平抑"等启发式策略，简单易实现但难以全局优化；（2）基于数学规划的优化方法，如线性规划、混合整数规划，计算复杂度高且难以处理不确定性；（3）基于预测模型的滚动优化，依赖预测精度，模型失配时性能下降。')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('本系统采用强化学习方法，将能量管理建模为马尔可夫决策过程（MDP），通过与环境交互学习最优策略，无需精确数学模型，对源荷不确定性具有更强的适应能力。')]
      }),
      
      // 3.2.2 深度强化学习
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun('3.2.2 深度强化学习')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('强化学习（Reinforcement Learning, RL）是机器学习的重要分支，智能体通过与环境交互，根据奖励信号学习最优行为策略。深度强化学习（Deep RL）将深度学习与强化学习结合，利用神经网络近似价值函数或策略函数，解决高维状态空间的决策问题。')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('本系统采用的PPO（Proximal Policy Optimization）算法是OpenAI提出的策略梯度算法，具有以下特点：（1）使用Actor-Critic架构，策略网络输出动作概率，价值网络估计状态价值；（2）引入重要性采样比率裁剪，限制策略更新幅度，保证训练稳定性；（3）采用广义优势估计（GAE）计算优势函数，平衡偏差与方差；（4）支持离散和连续动作空间，适用于微电网功率调度场景。')]
      }),
      
      // 3.2.3 系统架构与技术栈
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun('3.2.3 系统架构与技术栈')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('系统采用前后端分离架构，技术栈如下：')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('（1）后端：Python + Flask框架，提供RESTful API服务，实现强化学习算法、数据处理及业务逻辑。核心依赖包括NumPy（数值计算）、Pandas（数据处理）、Flask（Web服务）。')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('（2）前端：HTML5 + JavaScript + ECharts，实现交互式可视化界面。ECharts用于绘制功率曲线、SOC变化、成本分析等图表。')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('（3）算法实现：纯NumPy实现PPO算法，包括策略网络、价值网络、GAE计算、PPO更新等核心模块，降低依赖复杂度。')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('（4）数据生成：基于物理模型和统计规律生成365天模拟数据，考虑季节因子、天气因子、峰谷电价等真实特征。')]
      }),
      
      // 3.2.4 状态空间与动作空间设计
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun('3.2.4 状态空间与动作空间设计')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('状态空间设计为5维向量，经归一化处理：')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('• s₀ = hour/24：当前时刻（0-23时），反映时段特征')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('• s₁ = pv/50：光伏出力归一化（0-50kW），反映可再生能源 availability')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('• s₂ = load/60：负荷功率归一化（0-60kW），反映用电需求')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('• s₃ = soc：电池荷电状态（0.1-0.9），反映储能可用容量')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('• s₄ = price/1.2：电价归一化（0.3-1.2元/kWh），反映购电成本')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('动作空间设计为离散5档功率指令：')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('• a=0：大功率放电（-20kW），SOC高且电价高峰时采用')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('• a=1：小功率放电（-10kW），适度放电场景')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('• a=2：待机（0kW），供需平衡或策略保守时采用')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('• a=3：小功率充电（+10kW），光伏富余时采用')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('• a=4：大功率充电（+20kW），光伏高峰且SOC低时采用')]
      }),
      
      // 3.2.5 奖励函数设计
      new Paragraph({
        heading: HeadingLevel.HEADING_2,
        children: [new TextRun('3.2.5 奖励函数设计')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('奖励函数是强化学习的核心，直接影响策略学习效果。本系统采用多目标加权奖励：')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        alignment: AlignmentType.CENTER,
        children: [new TextRun('r = -C_grid - 0.1×|soc - 0.5| - 0.01×|a_t - a_{t-1}|')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('其中：')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('• -C_grid：负的购电成本，鼓励降低电费支出')]
      }),
      new Paragraph({
        spacing: { after: 100 },
        children: [new TextRun('• -0.1×|soc - 0.5|：SOC偏离惩罚，鼓励维持电池在50%附近，延长寿命')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('• -0.01×|a_t - a_{t-1}|：动作平滑惩罚，避免频繁切换，减少设备损耗')]
      }),
      new Paragraph({
        spacing: { after: 200 },
        children: [new TextRun('该奖励函数兼顾经济性、电池健康性和设备稳定性，引导智能体学习综合最优策略。')]
      })
    ]
  }]
});

Packer.toBuffer(doc).then(buffer => {
  fs.writeFileSync('C:/Users/madina/Desktop/实验报告_3.1概述与3.2相关技术.docx', buffer);
  console.log('文档已保存到桌面');
}).catch(err => {
  console.error('错误:', err);
});
