"""
邻域查询模块 - Taichi GPU 版本
使用均匀网格空间哈希替代 cKDTree，实现 GPU 并行邻域查询
保持与原始接口兼容（用于初始化等非热点路径）
"""
import taichi as ti
import numpy as np
from scipy.spatial import cKDTree  # 仅用于初始化阶段


# ==============================================================
# Taichi 均匀网格邻域搜索器（GPU 并行）
# ==============================================================

@ti.data_oriented
class TaichiNeighborSearch:
    """
    基于均匀网格哈希的 Taichi GPU 邻域搜索器
    替代 cKDTree，用于热点路径（每步迭代）
    """

    def __init__(self, max_particles: int, max_boundary: int,
                 search_radius: float, domain_size: float = 0.2,
                 max_neighbors: int = 128):
        self.max_particles = max_particles
        self.max_boundary = max_boundary
        self.search_radius = search_radius
        self.cell_size = search_radius  # 网格单元大小 = 搜索半径
        self.domain_size = domain_size
        self.max_neighbors = max_neighbors

        # 网格维度
        n_cells_1d = int(np.ceil(domain_size / self.cell_size)) + 4
        self.n_cells_1d = n_cells_1d
        self.n_cells = n_cells_1d ** 3

        # ---------- Taichi Fields ----------
        # 流体粒子
        self.pos_f = ti.Vector.field(3, dtype=ti.f64, shape=max_particles)
        # 边界粒子
        self.pos_b = ti.Vector.field(3, dtype=ti.f64, shape=max_boundary)

        # 网格计数 & 粒子列表（流体）
        self.cell_count_f = ti.field(dtype=ti.i32, shape=self.n_cells)
        self.cell_particles_f = ti.field(dtype=ti.i32,
                                         shape=(self.n_cells, max_neighbors))
        # 网格计数 & 粒子列表（边界）
        self.cell_count_b = ti.field(dtype=ti.i32, shape=self.n_cells)
        self.cell_particles_b = ti.field(dtype=ti.i32,
                                         shape=(self.n_cells, max_neighbors))

        # 每个粒子的邻居列表（流体→流体）
        self.neighbors_ff = ti.field(dtype=ti.i32,
                                     shape=(max_particles, max_neighbors))
        self.neighbor_count_ff = ti.field(dtype=ti.i32, shape=max_particles)
        # 每个粒子的邻居列表（流体→边界）
        self.neighbors_fb = ti.field(dtype=ti.i32,
                                     shape=(max_particles, max_neighbors))
        self.neighbor_count_fb = ti.field(dtype=ti.i32, shape=max_particles)

        # 域偏移（将负坐标映射到正网格）
        self._offset = ti.field(dtype=ti.f64, shape=())
        self._offset[None] = domain_size / 2.0 + self.cell_size * 2

    # ---- 工具函数 ----

    @ti.func
    def _pos_to_cell(self, pos: ti.math.vec3) -> int:
        offset = self._offset[None]
        xi = int((pos[0] + offset) / self.cell_size)
        yi = int((pos[1] + offset) / self.cell_size)
        zi = int((pos[2] + offset) / self.cell_size)
        xi = ti.math.clamp(xi, 0, self.n_cells_1d - 1)
        yi = ti.math.clamp(yi, 0, self.n_cells_1d - 1)
        zi = ti.math.clamp(zi, 0, self.n_cells_1d - 1)
        return xi * self.n_cells_1d * self.n_cells_1d + yi * self.n_cells_1d + zi

    @ti.func
    def _cell_xyz(self, pos: ti.math.vec3):
        offset = self._offset[None]
        xi = int((pos[0] + offset) / self.cell_size)
        yi = int((pos[1] + offset) / self.cell_size)
        zi = int((pos[2] + offset) / self.cell_size)
        return (ti.math.clamp(xi, 0, self.n_cells_1d - 1),
                ti.math.clamp(yi, 0, self.n_cells_1d - 1),
                ti.math.clamp(zi, 0, self.n_cells_1d - 1))

    # ---- 建网格 ----

    @ti.kernel
    def _clear_grid(self):
        for i in range(self.n_cells):
            self.cell_count_f[i] = 0
            self.cell_count_b[i] = 0

    @ti.kernel
    def _build_grid_fluid(self, num_p: int):
        for i in range(num_p):
            cell = self._pos_to_cell(self.pos_f[i])
            old = ti.atomic_add(self.cell_count_f[cell], 1)
            if old < self.max_neighbors:
                self.cell_particles_f[cell, old] = i

    @ti.kernel
    def _build_grid_boundary(self, num_b: int):
        for i in range(num_b):
            cell = self._pos_to_cell(self.pos_b[i])
            old = ti.atomic_add(self.cell_count_b[cell], 1)
            if old < self.max_neighbors:
                self.cell_particles_b[cell, old] = i

    # ---- 查询邻居 ----

    @ti.kernel
    def _query_ff(self, num_p: int, radius: ti.f64):
        for i in range(num_p):
            cnt = 0
            cx, cy, cz = self._cell_xyz(self.pos_f[i])
            for dx in ti.static(range(-1, 2)):
                for dy in ti.static(range(-1, 2)):
                    for dz in ti.static(range(-1, 2)):
                        nx = ti.math.clamp(cx + dx, 0, self.n_cells_1d - 1)
                        ny = ti.math.clamp(cy + dy, 0, self.n_cells_1d - 1)
                        nz = ti.math.clamp(cz + dz, 0, self.n_cells_1d - 1)
                        ncell = (nx * self.n_cells_1d * self.n_cells_1d +
                                 ny * self.n_cells_1d + nz)
                        for k in range(self.cell_count_f[ncell]):
                            j = self.cell_particles_f[ncell, k]
                            r = (self.pos_f[i] - self.pos_f[j]).norm()
                            if r <= radius and cnt < self.max_neighbors:
                                self.neighbors_ff[i, cnt] = j
                                cnt += 1
            self.neighbor_count_ff[i] = cnt

    @ti.kernel
    def _query_fb(self, num_p: int, radius: ti.f64):
        for i in range(num_p):
            cnt = 0
            cx, cy, cz = self._cell_xyz(self.pos_f[i])
            for dx in ti.static(range(-1, 2)):
                for dy in ti.static(range(-1, 2)):
                    for dz in ti.static(range(-1, 2)):
                        nx = ti.math.clamp(cx + dx, 0, self.n_cells_1d - 1)
                        ny = ti.math.clamp(cy + dy, 0, self.n_cells_1d - 1)
                        nz = ti.math.clamp(cz + dz, 0, self.n_cells_1d - 1)
                        ncell = (nx * self.n_cells_1d * self.n_cells_1d +
                                 ny * self.n_cells_1d + nz)
                        for k in range(self.cell_count_b[ncell]):
                            j = self.cell_particles_b[ncell, k]
                            r = (self.pos_f[i] - self.pos_b[j]).norm()
                            if r <= radius and cnt < self.max_neighbors:
                                self.neighbors_fb[i, cnt] = j
                                cnt += 1
            self.neighbor_count_fb[i] = cnt

    # ---- 公开接口 ----

    def build_and_query(self, pos_fluid_np: np.ndarray,
                        pos_boundary_np: np.ndarray,
                        radius: float):
        """
        上传位置 → 建网格 → 查询邻居
        结果存储在 neighbors_ff / neighbors_fb 字段中
        """
        num_p = len(pos_fluid_np)
        num_b = len(pos_boundary_np)
        self.pos_f.from_numpy(pos_fluid_np.astype(np.float64))
        self.pos_b.from_numpy(pos_boundary_np.astype(np.float64))
        self._clear_grid()
        self._build_grid_fluid(num_p)
        self._build_grid_boundary(num_b)
        self._query_ff(num_p, radius)
        self._query_fb(num_p, radius)


# ==============================================================
# 原始接口兼容层（用于初始化阶段，保持原有 API）
# ==============================================================

class NeighborSearch:
    """邻域查询工具类 - 兼容层（初始化阶段使用 cKDTree）"""

    @staticmethod
    def query_fluid_neighbors(pos, query_pos, search_radius):
        tree = cKDTree(pos)
        if query_pos.ndim == 1:
            return tree.query_ball_point(query_pos, search_radius)
        else:
            return [tree.query_ball_point(qp, search_radius) for qp in query_pos]

    @staticmethod
    def query_boundary_neighbors(boundary_pos, query_pos, search_radius):
        tree = cKDTree(boundary_pos)
        return tree.query_ball_point(query_pos, search_radius)

    @staticmethod
    def build_fluid_tree(pos):
        return cKDTree(pos)

    @staticmethod
    def build_boundary_tree(boundary_pos):
        return cKDTree(boundary_pos)