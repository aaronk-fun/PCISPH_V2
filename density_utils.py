"""
密度计算模块 - Taichi GPU 版本
集中处理所有密度相关的计算
热点路径（compute_density_gpu）使用 Taichi Kernel 并行计算
保留 NumPy 版本用于初始化阶段
"""
import taichi as ti
import numpy as np
from scipy.spatial import cKDTree


# ==============================================================
# Taichi GPU 密度计算 Kernel
# ==============================================================

@ti.data_oriented
class TaichiDensityCalculator:
    """Taichi GPU 密度计算器"""

    def __init__(self, max_particles: int, max_boundary: int,
                 max_neighbors: int, kernels):
        self.max_particles = max_particles
        self.max_boundary = max_boundary
        self.max_neighbors = max_neighbors
        self.kernels = kernels  # SPHKernels 实例

        # 密度输出
        self.rho = ti.field(dtype=ti.f64, shape=max_particles)

        # 标量参数
        self._m_p = ti.field(dtype=ti.f64, shape=())

    def set_params(self, m_p: float):
        self._m_p[None] = m_p

    @ti.kernel
    def compute_density_kernel(self,
                               num_p: int,
                               pos_f: ti.template(),
                               pos_b: ti.template(),
                               psi_b: ti.template(),
                               neighbors_ff: ti.template(),
                               neighbor_count_ff: ti.template(),
                               neighbors_fb: ti.template(),
                               neighbor_count_fb: ti.template()):
        """
        GPU 并行密度计算
        ρ_i = Σ_j m_j W(r_ij) + Σ_b ψ_b W(r_ib)
        """
        for i in range(num_p):
            rho_i = 0.0
            # 流体贡献
            for k in range(neighbor_count_ff[i]):
                j = neighbors_ff[i, k]
                r = (pos_f[i] - pos_f[j]).norm()
                rho_i += self._m_p[None] * self.kernels.cubic_spline_ti(r)
            # 边界贡献
            for k in range(neighbor_count_fb[i]):
                b = neighbors_fb[i, k]
                r = (pos_f[i] - pos_b[b]).norm()
                rho_i += psi_b[b] * self.kernels.cubic_spline_ti(r)
            self.rho[i] = rho_i

    def compute(self, num_p: int, ns: "TaichiNeighborSearch",
                pos_b_field: ti.template(), psi_b_field: ti.template()):
        """调用 GPU kernel 计算密度，返回 numpy 数组"""
        self.compute_density_kernel(
            num_p,
            ns.pos_f, pos_b_field, psi_b_field,
            ns.neighbors_ff, ns.neighbor_count_ff,
            ns.neighbors_fb, ns.neighbor_count_fb
        )
        return self.rho.to_numpy()[:num_p]


# ==============================================================
# 原始接口兼容层（初始化阶段使用，保持原有 API）
# ==============================================================

class DensityCalculator:
    """密度计算工具类 - 兼容层"""

    @staticmethod
    def compute_density_single_particle(pos_i, pos_all, boundary_pos,
                                        m_p, psi_b, kernel_func, search_radius):
        p_tree = cKDTree(pos_all)
        b_tree = cKDTree(boundary_pos)
        idx_p = p_tree.query_ball_point(pos_i, search_radius)
        idx_b = b_tree.query_ball_point(pos_i, search_radius)
        r_pp = pos_i - pos_all[idx_p]
        d_pp = np.linalg.norm(r_pp, axis=1)
        rho_fluid = np.sum(m_p * kernel_func(d_pp))
        r_pb = pos_i - boundary_pos[idx_b]
        d_pb = np.linalg.norm(r_pb, axis=1)
        rho_boundary = np.sum(psi_b[idx_b] * kernel_func(d_pb))
        return rho_fluid + rho_boundary

    @staticmethod
    def compute_density_batch(pos_all, boundary_pos, m_p, psi_b,
                              kernel_func, search_radius):
        num_particles = len(pos_all)
        rho = np.zeros(num_particles)
        p_tree = cKDTree(pos_all)
        b_tree = cKDTree(boundary_pos)
        for i in range(num_particles):
            idx_p = p_tree.query_ball_point(pos_all[i], search_radius)
            idx_b = b_tree.query_ball_point(pos_all[i], search_radius)
            r_pp = pos_all[i] - pos_all[idx_p]
            d_pp = np.linalg.norm(r_pp, axis=1)
            rho_fluid = np.sum(m_p * kernel_func(d_pp))
            r_pb = pos_all[i] - boundary_pos[idx_b]
            d_pb = np.linalg.norm(r_pb, axis=1)
            rho_boundary = np.sum(psi_b[idx_b] * kernel_func(d_pb))
            rho[i] = rho_fluid + rho_boundary
        return rho

    @staticmethod
    def compute_density_at_trees(pos_all, boundary_pos, m_p, psi_b,
                                  kernel_func, search_radius, p_tree, b_tree,
                                  frame=-1):
        num_particles = len(pos_all)
        rho = np.zeros(num_particles)
        max_total_rho = 0.0
        target_rho_fluid = 0.0
        target_rho_boundary = 0.0
        for i in range(num_particles):
            idx_p = p_tree.query_ball_point(pos_all[i], search_radius)
            idx_b = b_tree.query_ball_point(pos_all[i], search_radius)
            r_pp = pos_all[i] - pos_all[idx_p]
            d_pp = np.linalg.norm(r_pp, axis=1)
            rho_fluid = np.sum(m_p * kernel_func(d_pp))
            r_pb = pos_all[i] - boundary_pos[idx_b]
            d_pb = np.linalg.norm(r_pb, axis=1)
            rho_boundary = np.sum(psi_b[idx_b] * kernel_func(d_pb))
            current_total_rho = rho_fluid + rho_boundary
            rho[i] = current_total_rho
            if current_total_rho > max_total_rho:
                max_total_rho = current_total_rho
                target_rho_fluid = rho_fluid
                target_rho_boundary = rho_boundary
        if frame >= 3:
            with open("debug_density_components.txt", "a", encoding="utf-8") as f:
                f.write(
                    f"Frame {frame:4d} | Max Total Rho: {max_total_rho:8.2f} "
                    f"-> (Fluid: {target_rho_fluid:8.2f}, "
                    f"Boundary: {target_rho_boundary:8.2f})\n"
                )
        return rho