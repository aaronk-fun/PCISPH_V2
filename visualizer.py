import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

class RealtimeVisualizer:
    def __init__(self, engine, config, mode='analysis'):
        self.engine, self.config, self.mode = engine, config, mode
        # 调整画布比例，使其更适合横向对比
        figsize = (12, 6) if mode == 'analysis' else (6, 8)
        self.fig = plt.figure(figsize=figsize)
        
        if mode == 'analysis':
            self.ax2d = self.fig.add_subplot(121)
            self.ax_force = self.fig.add_subplot(122)
            self._init_force_view()
        else:
            self.ax2d = self.fig.add_subplot(111)
            
        self._init_2d_view()
        self.time_history, self.force_history = [], []

    def _init_2d_view(self):
        R, H, A = self.config['R'], self.config['H'], self.config['A']
        vr = R * 1.2
        # 设定显示范围，确保看到整个容器及振动余量
        self.ax2d.set_xlim(-vr, vr)
        self.ax2d.set_ylim(-A*2, H + A*2)
        
        # 关键：锁定纵横比，防止圆柱体变成椭圆
        self.ax2d.set_aspect('equal')
        self.ax2d.set_xlabel("X (m)")
        self.ax2d.set_ylabel("Y (Vertical, m)")
        self.ax2d.set_title("Front View (X-Y Plane)")

        # 绘制容器轮廓（2D 矩形框）
        # 初始位置：底边、左墙、右墙、顶盖
        self.line_bottom, = self.ax2d.plot([-R, R], [0, 0], 'r-', lw=3, label="Floor")
        self.line_left, = self.ax2d.plot([-R, -R], [0, H], 'r-', lw=2, alpha=0.5)
        self.line_right, = self.ax2d.plot([R, R], [0, H], 'r-', lw=2, alpha=0.5)
        self.line_top, = self.ax2d.plot([-R, R], [H, H], 'r-', lw=2, alpha=0.5)

        if self.mode == 'analysis':
            self.norm = Normalize(vmin=0, vmax=1.0)
            self.scatter = self.ax2d.scatter([], [], s=20, cmap='jet', norm=self.norm, edgecolors='none')
            plt.colorbar(ScalarMappable(norm=self.norm, cmap='jet'), ax=self.ax2d, shrink=0.6, label="Dissipation(W)")
        else:
            self.scatter = self.ax2d.scatter([], [], s=15, c='royalblue', alpha=0.6, edgecolors='none')
            
        self.time_text = self.ax2d.text(0.05, 0.95, "", transform=self.ax2d.transAxes, fontsize=10)

    def _init_force_view(self):
        self.f_line, = self.ax_force.plot([], [], 'g-', lw=1.5)
        self.ax_force.set_title("Real-time Force Sensor")
        self.ax_force.set_xlabel("Time (s)")
        self.ax_force.set_ylabel("Bottom Force (N)")
        self.ax_force.grid(True, alpha=0.3)

    def update_frame(self, frame):
        # 物理计算：每帧执行 5 次计算
        f_val = 0
        for _ in range(5):
            f_val = self.engine.step()
        
        # 更新颗粒位置 (取 X 和 Y 坐标)
        pos = self.engine.pos
        self.scatter.set_offsets(pos[:, :2])
        
        # 更新颜色映射
        if self.mode == 'analysis':
            self.scatter.set_array(self.engine.dissipation_p)
            self.time_history.append(self.engine.time)
            self.force_history.append(f_val)
            # 仅显示最近 100 个点，保证曲线流畅
            self.f_line.set_data(self.time_history[-100:], self.force_history[-100:])
            self.ax_force.set_xlim(max(0, self.engine.time - 0.5), self.engine.time + 0.05)
            # 动态调整力传感器的纵轴范围
            if len(self.force_history) > 0:
                self.ax_force.set_ylim(0, max(max(self.force_history[-100:]), 1.0) * 1.2)
        
        # 更新容器随振动的位置
        y_w = self.engine.current_wall_y
        H = self.config['H']
        R = self.config['R']
        self.line_bottom.set_ydata([y_w, y_w])
        self.line_top.set_ydata([H + y_w, H + y_w])
        self.line_left.set_ydata([y_w, H + y_w])
        self.line_right.set_ydata([y_w, H + y_w])
        
        self.time_text.set_text(f"Time: {self.engine.time:.3f}s\nGrains: {len(pos)}\nWall Y: {y_w:.4f}m")
        return self.scatter, self.line_bottom, self.line_top, self.line_left, self.line_right

    def start(self):
        # 提高帧率：将 interval 从 25ms 减小到 10ms (理想帧率 100fps)
        self.ani = animation.FuncAnimation(
            self.fig, 
            self.update_frame, 
            interval=10, 
            blit=False, 
            cache_frame_data=False  # <--- 添加这个参数
        )
        plt.tight_layout()
        plt.show()