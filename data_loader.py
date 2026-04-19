"""
数据加载和生成模块
支持多种数据源：模拟数据、真实数据集、天气数据
"""

import numpy as np
import pandas as pd
import os
import requests
from datetime import datetime, timedelta


class DataLoader:
    """数据加载器"""
    
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
    def generate_pv_data(self, days=365, save=True):
        """
        生成光伏出力数据（基于真实光照模型）
        考虑季节变化、天气影响
        """
        np.random.seed(42)
        data = []
        
        base_date = datetime(2024, 1, 1)
        
        for day in range(days):
            date = base_date + timedelta(days=day)
            day_of_year = date.timetuple().tm_yday
            
            # 季节因子（夏季高，冬季低）
            seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
            
            # 天气因子（随机 cloudy/sunny）
            weather = np.random.choice(['sunny', 'cloudy', 'rainy'], p=[0.6, 0.3, 0.1])
            if weather == 'sunny':
                weather_factor = np.random.uniform(0.9, 1.0)
            elif weather == 'cloudy':
                weather_factor = np.random.uniform(0.4, 0.7)
            else:
                weather_factor = np.random.uniform(0.1, 0.3)
            
            for hour in range(24):
                # 光伏出力曲线（正弦形状）
                if 6 <= hour <= 18:
                    # 正午最大
                    time_factor = np.sin(np.pi * (hour - 6) / 12)
                    pv_power = 50 * seasonal_factor * weather_factor * time_factor
                    pv_power += np.random.normal(0, 1)  # 噪声
                    pv_power = max(0, pv_power)
                else:
                    pv_power = 0
                
                data.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'hour': hour,
                    'pv_power': round(pv_power, 2),
                    'seasonal_factor': round(seasonal_factor, 3),
                    'weather': weather,
                    'weather_factor': round(weather_factor, 3)
                })
        
        df = pd.DataFrame(data)
        
        if save:
            df.to_csv(f'{self.data_dir}/pv_data.csv', index=False)
            print(f"光伏数据已生成: {len(df)} 条记录")
        
        return df
    
    def generate_load_data(self, days=365, save=True):
        """
        生成负荷数据（基于真实用电模式）
        考虑工作日/周末、季节、随机波动
        """
        np.random.seed(43)
        data = []
        
        base_date = datetime(2024, 1, 1)
        
        for day in range(days):
            date = base_date + timedelta(days=day)
            is_weekend = date.weekday() >= 5
            month = date.month
            
            # 季节因子（夏季空调、冬季取暖）
            if month in [6, 7, 8]:  # 夏季
                seasonal_factor = 1.3
            elif month in [12, 1, 2]:  # 冬季
                seasonal_factor = 1.2
            else:
                seasonal_factor = 1.0
            
            for hour in range(24):
                # 基础负荷
                base_load = 25
                
                # 时段特征
                if is_weekend:
                    # 周末：上午晚起，下午活跃
                    if 10 <= hour <= 22:
                        time_factor = 1.3
                    else:
                        time_factor = 0.7
                else:
                    # 工作日：早高峰、晚高峰
                    if 7 <= hour <= 9:  # 早高峰
                        time_factor = 1.5
                    elif 18 <= hour <= 22:  # 晚高峰
                        time_factor = 1.6
                    elif 0 <= hour <= 5:  # 深夜
                        time_factor = 0.5
                    else:
                        time_factor = 1.0
                
                # 随机波动
                noise = np.random.normal(0, 2)
                
                load = base_load * seasonal_factor * time_factor + noise
                load = max(10, load)
                
                data.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'hour': hour,
                    'load_power': round(load, 2),
                    'is_weekend': is_weekend,
                    'seasonal_factor': round(seasonal_factor, 2),
                    'time_factor': round(time_factor, 2)
                })
        
        df = pd.DataFrame(data)
        
        if save:
            df.to_csv(f'{self.data_dir}/load_data.csv', index=False)
            print(f"负荷数据已生成: {len(df)} 条记录")
        
        return df
    
    def generate_price_data(self, days=365, save=True):
        """
        生成电价数据（分时电价 + 实时波动）
        """
        np.random.seed(44)
        data = []
        
        base_date = datetime(2024, 1, 1)
        
        # 基础分时电价
        base_prices = [
            0.3, 0.3, 0.3, 0.3, 0.3,  # 0-4
            0.5, 0.8, 1.0, 1.0,        # 5-8
            0.8, 0.6, 0.5, 0.5, 0.5,   # 9-13
            0.6, 0.8, 1.0, 1.2, 1.2,   # 14-18
            1.0, 0.8, 0.5, 0.3, 0.3    # 19-23
        ]
        
        for day in range(days):
            date = base_date + timedelta(days=day)
            month = date.month
            
            # 季节调整（夏季电价略高）
            if month in [6, 7, 8]:
                season_adjust = 1.1
            else:
                season_adjust = 1.0
            
            for hour in range(24):
                base_price = base_prices[hour]
                
                # 实时波动
                fluctuation = np.random.normal(0, 0.05)
                price = base_price * season_adjust + fluctuation
                price = max(0.2, price)
                
                # 电价类型
                if price < 0.4:
                    price_type = 'valley'
                elif price < 0.8:
                    price_type = 'flat'
                else:
                    price_type = 'peak'
                
                data.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'hour': hour,
                    'price': round(price, 3),
                    'price_type': price_type,
                    'base_price': base_price,
                    'season_adjust': season_adjust
                })
        
        df = pd.DataFrame(data)
        
        if save:
            df.to_csv(f'{self.data_dir}/price_data.csv', index=False)
            print(f"电价数据已生成: {len(df)} 条记录")
        
        return df
    
    def generate_weather_data(self, days=365, save=True):
        """
        生成天气数据（温度、湿度、辐射）
        影响光伏出力和负荷
        """
        np.random.seed(45)
        data = []
        
        base_date = datetime(2024, 1, 1)
        
        for day in range(days):
            date = base_date + timedelta(days=day)
            day_of_year = date.timetuple().tm_yday
            
            # 温度（正弦变化 + 随机）
            base_temp = 15 + 15 * np.sin(2 * np.pi * (day_of_year - 100) / 365)
            
            for hour in range(24):
                # 日内温度变化
                hour_factor = np.sin(np.pi * (hour - 6) / 12) if 6 <= hour <= 18 else -0.5
                temperature = base_temp + 5 * hour_factor + np.random.normal(0, 1)
                
                # 湿度（与温度负相关）
                humidity = 80 - 2 * (temperature - 15) + np.random.normal(0, 5)
                humidity = np.clip(humidity, 20, 95)
                
                # 太阳辐射（白天有，晚上无）
                if 6 <= hour <= 18:
                    radiation = 800 * np.sin(np.pi * (hour - 6) / 12) + np.random.normal(0, 50)
                    radiation = max(0, radiation)
                else:
                    radiation = 0
                
                # 天气状况
                if radiation > 600:
                    weather = 'sunny'
                elif radiation > 300:
                    weather = 'cloudy'
                else:
                    weather = 'rainy'
                
                data.append({
                    'date': date.strftime('%Y-%m-%d'),
                    'hour': hour,
                    'temperature': round(temperature, 1),
                    'humidity': round(humidity, 1),
                    'radiation': round(radiation, 1),
                    'weather': weather
                })
        
        df = pd.DataFrame(data)
        
        if save:
            df.to_csv(f'{self.data_dir}/weather_data.csv', index=False)
            print(f"天气数据已生成: {len(df)} 条记录")
        
        return df
    
    def load_data(self, data_type='pv', date=None):
        """
        加载指定类型的数据
        
        Args:
            data_type: 'pv', 'load', 'price', 'weather'
            date: 指定日期，None则返回全部
        """
        file_map = {
            'pv': 'pv_data.csv',
            'load': 'load_data.csv',
            'price': 'price_data.csv',
            'weather': 'weather_data.csv'
        }
        
        file_path = f"{self.data_dir}/{file_map.get(data_type, 'pv_data.csv')}"
        
        if not os.path.exists(file_path):
            # 数据不存在，生成
            if data_type == 'pv':
                self.generate_pv_data()
            elif data_type == 'load':
                self.generate_load_data()
            elif data_type == 'price':
                self.generate_price_data()
            elif data_type == 'weather':
                self.generate_weather_data()
        
        df = pd.read_csv(file_path)
        
        if date:
            df = df[df['date'] == date]
        
        return df
    
    def get_day_data(self, date_str, noise=True):
        """
        获取指定日期的完整数据
        
        Returns:
            dict: 包含pv, load, price, weather的24小时数据
        """
        pv_df = self.load_data('pv', date_str)
        load_df = self.load_data('load', date_str)
        price_df = self.load_data('price', date_str)
        weather_df = self.load_data('weather', date_str)
        
        return {
            'pv': pv_df['pv_power'].values if len(pv_df) > 0 else None,
            'load': load_df['load_power'].values if len(load_df) > 0 else None,
            'price': price_df['price'].values if len(price_df) > 0 else None,
            'temperature': weather_df['temperature'].values if len(weather_df) > 0 else None,
            'weather': weather_df['weather'].values if len(weather_df) > 0 else None,
        }
    
    def get_statistics(self):
        """获取数据统计信息"""
        stats = {}
        
        for data_type in ['pv', 'load', 'price']:
            df = self.load_data(data_type)
            if len(df) > 0:
                value_col = f"{data_type}_power" if data_type != 'price' else 'price'
                if value_col in df.columns:
                    stats[data_type] = {
                        'mean': df[value_col].mean(),
                        'max': df[value_col].max(),
                        'min': df[value_col].min(),
                        'std': df[value_col].std(),
                        'total_records': len(df)
                    }
        
        return stats


if __name__ == '__main__':
    # 测试数据生成
    loader = DataLoader()
    
    print("="*50)
    print("生成模拟数据集")
    print("="*50)
    
    loader.generate_pv_data(days=365)
    loader.generate_load_data(days=365)
    loader.generate_price_data(days=365)
    loader.generate_weather_data(days=365)
    
    print("\n数据统计:")
    stats = loader.get_statistics()
    for data_type, stat in stats.items():
        print(f"\n{data_type.upper()}:")
        for key, value in stat.items():
            print(f"  {key}: {value:.2f}")
