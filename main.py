"""
颗粒阻尼器仿真 - 主入口
"""
from physics_engine import GranularDamperEngine
from visualizer import RealtimeVisualizer

CONFIG = {
    # 材料参数
    'rho0': 1150.0,      # 橡胶密度 (kg/m³)
    'm_total': 0.015,    # 总质量 (kg)
    'theta': 36.36,      # 安息角 (°)
    'w': 0.5,           # 密度缩放因子
    'fixed_kr': 2500.0, # 固定粒子DEM弹簧刚度 (N/m)
    # 容器参数
    'R': 0.02,           # 半径 (m)
    'H': 0.055,          # 高度 (m)
    'fill': 0.6,        # 填充比例
    
    # 振动参数
    'A': 0,              # 振幅 (m)
    'freq': 0,           # 频率 (Hz)
    
    # 数值参数
    'dt': 0.0005,        # 时间步长 (s)
    'sigma_ib': 0.3,     # 人工粘度系数
    
    # DEM 参数
    'dem_restitution': 0.3,  # 恢复系数
    'dem_friction': 0.5,     # 摩擦系数
    'enable_dem': True,
}

if __name__ == "__main__":
    engine = GranularDamperEngine(CONFIG)
    viz = RealtimeVisualizer(engine, CONFIG, mode='clean')
    viz.start()