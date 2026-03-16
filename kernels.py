"""
SPH 核函数模块 - Taichi GPU 版本
包含核函数及其梯度计算
所有函数以 @ti.func 实现，可在 Taichi Kernel 中调用
"""
import taichi as ti
import numpy as np


@ti.data_oriented
class SPHKernels:
    """SPH 核函数类 - Taichi 版本"""

    def __init__(self, h: float):
        self.h = h
        self.alpha = 1.0 / (np.pi * h ** 3)
        # 将标量存为 Taichi 字段，以便在 @ti.func 中访问
        self._h = ti.field(dtype=ti.f64, shape=())
        self._alpha = ti.field(dtype=ti.f64, shape=())
        self._h[None] = h
        self._alpha[None] = self.alpha

    # ------------------------------------------------------------------
    # Taichi 内核函数（在 @ti.kernel / @ti.func 中调用）
    # ------------------------------------------------------------------

    @ti.func
    def cubic_spline_ti(self, r: ti.f64) -> ti.f64:
        """三次样条核函数（Taichi 版，标量输入）"""
        q = r / self._h[None]
        val = 0.0
        if q < 1.0:
            val = self._alpha[None] * (1.0 - 1.5 * q * q + 0.75 * q * q * q)
        elif q < 2.0:
            t = 2.0 - q
            val = self._alpha[None] * 0.25 * t * t * t
        return val

    @ti.func
    def cubic_spline_gradient_ti(self, r_vec: ti.math.vec3, r: ti.f64) -> ti.math.vec3:
        """核函数梯度（Taichi 版，单粒子对）"""
        grad = ti.math.vec3(0.0, 0.0, 0.0)
        if r > 1e-9:
            q = r / self._h[None]
            dw = 0.0
            if q < 1.0:
                dw = self._alpha[None] * (-3.0 * q + 2.25 * q * q) / self._h[None]
            elif q < 2.0:
                dw = self._alpha[None] * (-0.75 * (2.0 - q) ** 2) / self._h[None]
            grad = (dw / r) * r_vec
        return grad

    # ------------------------------------------------------------------
    # NumPy 兼容接口（用于初始化阶段，非热点路径）
    # ------------------------------------------------------------------

    def cubic_spline(self, r_norm: np.ndarray) -> np.ndarray:
        """三次样条核函数（NumPy 版，批量��入，用于初始化）"""
        q = r_norm / self.h
        res = np.zeros_like(q, dtype=np.float64)
        m1 = q < 1.0
        res[m1] = self.alpha * (1 - 1.5 * q[m1] ** 2 + 0.75 * q[m1] ** 3)
        m2 = (q >= 1.0) & (q < 2.0)
        res[m2] = self.alpha * 0.25 * (2 - q[m2]) ** 3
        return res

    def cubic_spline_gradient(self, r_vec: np.ndarray, r_norm: np.ndarray) -> np.ndarray:
        """核函数梯度（NumPy 版，批量输入，用于初始化）"""
        q = r_norm / self.h
        grad = np.zeros_like(r_vec, dtype=np.float64)
        mask = r_norm > 1e-9
        q_m = q[mask]
        dw = np.zeros_like(q_m)
        m1 = q_m < 1.0
        dw[m1] = self.alpha * (-3 * q_m[m1] + 2.25 * q_m[m1] ** 2) / self.h
        m2 = (q_m >= 1.0) & (q_m < 2.0)
        dw[m2] = self.alpha * (-0.75 * (2 - q_m[m2]) ** 2) / self.h
        grad[mask] = (dw / r_norm[mask])[:, None] * r_vec[mask]
        return grad