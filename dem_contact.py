"""
DEM 接触力模块 - Taichi GPU 版本
基于 Bell et al. 论文的线性弹簧-阻尼模型
所有热点计算通过 @ti.kernel 在 GPU 上并行执行
保持与原始计算逻辑完全一致
"""
import taichi as ti
import numpy as np
from scipy.spatial import cKDTree


@ti.data_oriented
class DEMContact:
    """DEM 接触力计算类 - Taichi GPU 版本"""

    def __init__(self, m_p: float, restitution: float = 0.3,
                 friction: float = 0.5, fixed_kr: float = 2500.0):
        self.m_p = m_p
        self.friction_coef = friction
        self._compute_coefficients(m_p, restitution, fixed_kr)

        # ---------- Taichi 标量参数 ----------
        self._k_r = ti.field(dtype=ti.f64, shape=())
        self._k_d = ti.field(dtype=ti.f64, shape=())
        self._k_t = ti.field(dtype=ti.f64, shape=())
        self._friction = ti.field(dtype=ti.f64, shape=())
        self._m_p_f = ti.field(dtype=ti.f64, shape=())

        self._k_r[None] = self.k_r
        self._k_d[None] = self.k_d
        self._k_t[None] = self.k_t
        self._friction[None] = self.friction_coef
        self._m_p_f[None] = m_p

        # ---------- 运行时字段（延迟初始化） ----------
        self._fields_initialized = False
        self._max_p = 0
        self._max_nb = 0

    def _compute_coefficients(self, m_p: float, e_n: float, k_r: float):
        """计算刚度和阻尼系数（与原版完全一致）"""
        self.k_r = k_r
        m_eff = m_p / 2.0
        
        # 依据碰撞恢复系数 e_n 反推临界阻尼，这段数学推导与原论文逻辑完全等价
        if e_n > 0.01:
            ln_e = np.log(e_n)
            self.k_d = 2.0 * np.sqrt(m_eff * self.k_r) * (-ln_e) / np.sqrt(np.pi**2 + ln_e**2)
        else:
            # 恢复系数过小，做近似临界阻尼处理（完全非弹性）
            self.k_d = 2.0 * np.sqrt(m_eff * self.k_r) * 1.0  

        # 切向刚度依然保持为法向的 0.4 倍
        self.k_t = self.k_r * 0.4
        print(f"  k_r = {self.k_r:.2e} N/m")
        print(f"  k_d = {self.k_d:.2e} N·s/m")
        print(f"  k_t = {self.k_t:.2e} N/m")

    def _ensure_fields(self, max_p: int, max_nb: int):
        """延迟初始化 Taichi 字段"""
        if not self._fields_initialized or max_p > self._max_p:
            self._max_p = max(max_p, 64)
            self._max_nb = max(max_nb, 128)
            self.forces_dem = ti.Vector.field(3, dtype=ti.f64,
                                              shape=self._max_p)
            self.pos_all = ti.Vector.field(3, dtype=ti.f64,
                                           shape=self._max_p)
            self.vel_all = ti.Vector.field(3, dtype=ti.f64,
                                           shape=self._max_p)
            self.particle_mode = ti.field(dtype=ti.i32, shape=self._max_p)
            self._fields_initialized = True

    # ------------------------------------------------------------------
    # Taichi 内核：单粒子对接触力（在 kernel 内调用）
    # ------------------------------------------------------------------

    @ti.func
    def _pair_contact_force(self,
                            pos_i: ti.math.vec3, pos_j: ti.math.vec3,
                            vel_i: ti.math.vec3, vel_j: ti.math.vec3,
                            contact_distance: ti.f64):
        """
        计算粒子对 (i, j) 的接触力
        返回 (F_i, F_j)，与原版 _compute_pair_contact_force 逻辑完全一致
        """
        F_i = ti.math.vec3(0.0, 0.0, 0.0)
        F_j = ti.math.vec3(0.0, 0.0, 0.0)

        r_ij = pos_i - pos_j
        dist = r_ij.norm()

        if dist > 1e-12:
            delta = contact_distance - dist
            if delta > 0.0:
                n_ij = r_ij / dist
                v_rel = vel_i - vel_j
                v_rel_normal = v_rel.dot(n_ij)

                # 法向力（弹簧 + 阻尼）
                f_n_total = self._k_r[None] * delta + self._k_d[None] * v_rel_normal
                if f_n_total < 0.0:
                    f_n_total = 0.0
                F_n = f_n_total * n_ij

                # 切向摩擦力（库仑约束）
                v_rel_tangent = v_rel - v_rel_normal * n_ij
                v_rel_tangent_norm = v_rel_tangent.norm()
                F_t = ti.math.vec3(0.0, 0.0, 0.0)
                if v_rel_tangent_norm > 1e-12:
                    t_ij = -v_rel_tangent / v_rel_tangent_norm
                    f_fric = self._friction[None] * f_n_total
                    f_kt = self._k_t[None] * v_rel_tangent_norm
                    f_friction = f_fric if f_fric < f_kt else f_kt
                    F_t = f_friction * t_ij

                F_i = F_n + F_t
                F_j = -F_i

        return F_i, F_j

    # ------------------------------------------------------------------
    # Taichi Kernel：批量计算 DEM 接触力（GPU 并行）
    # ------------------------------------------------------------------

    @ti.kernel
    def _compute_dem_batch_kernel(self,
                                  num_p: int,
                                  particle_radius: ti.f64,
                                  neighbors_ff: ti.template(),
                                  neighbor_count_ff: ti.template()):
        """
        GPU 并行 DEM 接触力计算
        逻辑与原版 compute_dem_forces_batch 完全一致：
        - 任一粒子为 DEM 模式（mode==0），触发接触力
        - 两者均为 SPH 但距离 < safety_threshold，触发紧急排斥
        """
        contact_distance = 2.0 * particle_radius
        safety_threshold = particle_radius * 1.0

        for i in range(num_p):
            fi = ti.math.vec3(0.0, 0.0, 0.0)
            for k in range(neighbor_count_ff[i]):
                j = neighbors_ff[i, k]
                if j <= i:
                    continue
                dist = (self.pos_all[i] - self.pos_all[j]).norm()
                if dist < 1e-12:
                    continue

                should_trigger = (self.particle_mode[i] == 0 or
                                  self.particle_mode[j] == 0 or
                                  dist < safety_threshold)

                if should_trigger:
                    F_i, F_j = self._pair_contact_force(
                        self.pos_all[i], self.pos_all[j],
                        self.vel_all[i], self.vel_all[j],
                        contact_distance
                    )
                    fi += F_i
                    # 对称累积（原子加）
                    self.forces_dem[j] += F_j

            self.forces_dem[i] += fi

    @ti.kernel
    def _zero_forces(self, num_p: int):
        for i in range(num_p):
            self.forces_dem[i] = ti.math.vec3(0.0, 0.0, 0.0)

    def compute_dem_forces_batch(self,
                                 pos_all: np.ndarray,
                                 vel_all: np.ndarray,
                                 particle_radius: float,
                                 particle_mode: np.ndarray,
                                 ns: "TaichiNeighborSearch") -> np.ndarray:
        """
        批量计算所有粒子的 DEM 接触力（GPU 版）
        接口与原版一致，额外接收 TaichiNeighborSearch 以获取邻居列表
        """
        num_p = len(pos_all)
        self._ensure_fields(num_p, ns.max_neighbors)

        self.pos_all.from_numpy(pos_all.astype(np.float64))
        self.vel_all.from_numpy(vel_all.astype(np.float64))
        self.particle_mode.from_numpy(particle_mode.astype(np.int32))
        self._zero_forces(num_p)
        self._compute_dem_batch_kernel(num_p, particle_radius,
                                       ns.neighbors_ff, ns.neighbor_count_ff)
        return self.forces_dem.to_numpy()[:num_p]

    # ------------------------------------------------------------------
    # 原始单粒子对接口（兼容层，非热点路径）
    # ------------------------------------------------------------------

    def compute_contact_force(self, pos_i, pos_j, vel_i, vel_j,
                              radius_i, radius_j):
        r_ij = pos_i - pos_j
        dist = np.linalg.norm(r_ij)
        if dist < 1e-10:
            return np.zeros(3)
        xi = radius_i + radius_j - dist
        if xi <= 0:
            return np.zeros(3)
        N = r_ij / dist
        V_rel = vel_i - vel_j
        v_n = np.dot(V_rel, N)
        V_t = V_rel - v_n * N
        V_t_norm = np.linalg.norm(V_t)
        f_n = max(self.k_r * xi + self.k_d * v_n, 0)
        F_n = f_n * N
        if V_t_norm > 1e-10:
            F_t_mag = min(self.friction_coef * f_n, self.k_t * V_t_norm)
            F_t = -F_t_mag * (V_t / V_t_norm)
        else:
            F_t = np.zeros(3)
        return F_n + F_t

    def compute_boundary_force(self, pos_i, vel_i, vel_boundary,
                               radius_i, boundary_pos, radius_b):
        r_ib = pos_i - boundary_pos
        dist = np.linalg.norm(r_ib)
        if dist < 1e-10:
            return np.zeros(3)
        xi = radius_i + radius_b - dist
        if xi <= 0:
            return np.zeros(3)
        N = r_ib / dist
        V_rel = vel_i - vel_boundary
        v_n = np.dot(V_rel, N)
        V_t = V_rel - v_n * N
        V_t_norm = np.linalg.norm(V_t)
        f_n = max(2.0 * self.k_r * xi + 2.0 * self.k_d * v_n, 0)
        F_n = f_n * N
        if V_t_norm > 1e-10:
            F_t_mag = min(self.friction_coef * f_n, self.k_t * V_t_norm)
            F_t = -F_t_mag * (V_t / V_t_norm)
        else:
            F_t = np.zeros(3)
        return F_n + F_t