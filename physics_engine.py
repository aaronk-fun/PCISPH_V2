"""
物理引擎主模块 - Taichi GPU 版本
混合 PCISPH-DEM 颗粒阻尼器仿真
"""
import numpy as np
import taichi as ti

from kernels import SPHKernels
from dem_contact import DEMContact
from initialization import (init_granular_particles, init_boundary_particles,
                             calibrate_initial_density)
from density_utils import DensityCalculator, TaichiDensityCalculator
from neighbor_search import TaichiNeighborSearch
from physics_kernels import PhysicsKernels
from debug_logger import DebugLogger


# ================================================================
# 第一步：初始化 Taichi（必须在任何 ti.field / @ti.kernel 之前）
# ================================================================
def _init_taichi():
    for arch, name, kwargs in [
        (ti.cuda, "CUDA GPU",    {}),
        (ti.cpu,  "CPU 多线程", {"cpu_max_num_threads": 8}),
    ]:
        try:
            ti.init(arch=arch, default_fp=ti.f64, default_ip=ti.i32, **kwargs)
            print(f"[Taichi] 使用 {name} 后端")
            return
        except Exception as e:
            print(f"[Taichi] {name} 不可用: {e}")
    raise RuntimeError("[Taichi] 没有找到可用后端")


_init_taichi()


# ================================================================
# 第二步：定义模块级 Kernel（必须在 ti.init 之后、class 之前）
# 注意：@staticmethod + @ti.kernel 在 Taichi 1.7.x 中不支持，
#       因此所有 kernel 必须定义在 class 外部
# ================================================================
@ti.kernel
def _zero_vec3_field(field: ti.template(), num: int):
    """将 Vector3 field 的前 num 个元素清零"""
    for i in range(num):
        field[i] = ti.math.vec3(0.0, 0.0, 0.0)

# 在文件顶部的模块级 kernel 区域（_zero_vec3_field 下方）添加：

@ti.kernel
def _apply_boundary_constraints_kernel(
        pos: ti.template(),
        vel: ti.template(),
        num_p: int,
        R: ti.f64,
        H: ti.f64,
        wall_y: ti.f64,
        restitution: ti.f64):
    """
    硬边界约束：将越界粒子推回容器内，并反弹速度
    圆柱容器：XZ 方向半径约束，Y 方向底部/顶部约束
    """
    for i in range(num_p):
        p = pos[i]
        v = vel[i]

        # ---- 底部约束（Y 方向，随墙运动）----
        floor_y = wall_y
        if p[1] < floor_y:
            p[1] = floor_y
            if v[1] < 0.0:
                v[1] = -v[1] * restitution

        # ---- 顶部约束 ----
        ceil_y = wall_y + H
        if p[1] > ceil_y:
            p[1] = ceil_y
            if v[1] > 0.0:
                v[1] = -v[1] * restitution

        # ---- 圆柱侧壁约束（XZ 平面）----
        xz_dist = ti.sqrt(p[0] * p[0] + p[2] * p[2])
        if xz_dist > R:
            # 将粒子推回圆柱内
            scale = R / xz_dist
            p[0] = p[0] * scale
            p[2] = p[2] * scale
            # 消除法向（径向）速度分量
            if xz_dist > 1e-9:
                nx = p[0] / R
                nz = p[2] / R
                v_normal = v[0] * nx + v[2] * nz
                if v_normal > 0.0:
                    v[0] -= v_normal * nx * (1.0 + restitution)
                    v[2] -= v_normal * nz * (1.0 + restitution)

        pos[i] = p
        vel[i] = v

# ================================================================
# 第三步：定义引擎类
# ================================================================
class GranularDamperEngine:
    """颗粒阻尼器物理引擎 - Taichi GPU 版本"""

    def __init__(self, params):
        # 基础参数
        self.dt    = params['dt']
        
        self.rho0  = params.get('w', 0.6) * params['rho0']
        self.theta = np.radians(params['theta'])
        self.cs    = 15.0
        self.eps   = 0.01

        # 容器参数
        self.R, self.H       = params['R'], params['H']
        self.A, self.freq    = params['A'], params['freq']
        self.time            = 0.0
        self.current_wall_y  = 0.0
        #self.particle_radius = params['dx'] * 0.5

        # 核函数
       
        self.enable_dem = params.get('enable_dem', True)

        # 粒子初始化（NumPy，一次性）
        self._init_particles(params)

        # 时间步控制
        self.min_dt      = params.get('min_dt', 1e-7)
        self.max_dt      = params.get('max_dt', 1e-5)
        self.lambda_cfl  = params.get('lambda_cfl', 0.4)

        # DEM 模块
        self.dem = DEMContact(
            self.m_p,
            restitution=params.get('dem_restitution', 0.3),
            friction=params.get('dem_friction', 0.5),
            fixed_kr=params.get('fixed_kr', 2500.0),
        )
        self.dem_restitution = params.get('dem_restitution', 0.3)
        # PCISPH 因子
        self.k_pcisph   = self._compute_pcisph_factor(params)
        self.k_friction = self._compute_friction_factor()
        self.c_x        = params.get('c_x', 0.5)

        # ---- Taichi GPU 组件 ----
        MAX_NB      = 128
        domain_size = max(self.R * 3, self.H * 2) + 0.05

        self.ns = TaichiNeighborSearch(
            max_particles=self.num_p,
            max_boundary=len(self.b_pos),
            search_radius=2 * self.h,
            domain_size=domain_size,
            max_neighbors=MAX_NB
        )

        self.density_calc = TaichiDensityCalculator(
            max_particles=self.num_p,
            max_boundary=len(self.b_pos),
            max_neighbors=MAX_NB,
            kernels=self.kernels
        )
        self.density_calc.set_params(self.m_p)

        self.pk = PhysicsKernels(
            max_p=self.num_p,
            max_b=len(self.b_pos),
            max_nb=MAX_NB,
            kernels=self.kernels
        )
        self.pk.set_params(self.m_p, self.rho0, self.h,
                           self.theta, self.c_x, self.eps)

        # 边界粒子上传（静态，只传一次）
        self.pk.psi_b.from_numpy(self.psi_b.astype(np.float64))
        self._psi_b_field = ti.field(dtype=ti.f64, shape=len(self.b_pos))
        self._psi_b_field.from_numpy(self.psi_b.astype(np.float64))

        # GPU 持���字段
        self._pos_n      = ti.Vector.field(3, dtype=ti.f64, shape=self.num_p)
        self._vel_n      = ti.Vector.field(3, dtype=ti.f64, shape=self.num_p)
        self._F_ext      = ti.Vector.field(3, dtype=ti.f64, shape=self.num_p)
        self._forces_dem = ti.Vector.field(3, dtype=ti.f64, shape=self.num_p)
        self._vel_pred   = ti.Vector.field(3, dtype=ti.f64, shape=self.num_p)
        self._pos_pred   = ti.Vector.field(3, dtype=ti.f64, shape=self.num_p)
        self._vel_final  = ti.Vector.field(3, dtype=ti.f64, shape=self.num_p)
        self._pos_final  = ti.Vector.field(3, dtype=ti.f64, shape=self.num_p)
        self._rho_field  = ti.field(dtype=ti.f64, shape=self.num_p)

        # CPU 侧状态
        self.vel           = np.zeros((self.num_p, 3), dtype=np.float64)
        self.pressure      = np.zeros(self.num_p,      dtype=np.float64)
        self.rho           = np.zeros(self.num_p,      dtype=np.float64)
        self.s_tensor      = np.zeros((self.num_p, 3, 3), dtype=np.float64)
        self.strain_rate   = np.zeros((self.num_p, 3, 3), dtype=np.float64)
        self.dissipation_p = np.zeros(self.num_p,      dtype=np.float64)

        self.logger             = DebugLogger()
        self.max_velocity_limit = 15.0
        self.max_pressure_limit = 1e7

        # 校准初始密度
        self.rho = calibrate_initial_density(
            self.pos, self.b_pos, self.m_p, self.psi_b,
            self.rho0, self.h, self.kernels.cubic_spline
        )
        self._upload_state_to_gpu()

    # ----------------------------------------------------------
    # 初始化辅助（与原版完全一致）
    # ----------------------------------------------------------

    def _init_particles(self, params):
        """
        初始化粒子
        dx 和 h 由 ρ₀ 和 kappa 联立反推
        """
        from initialization import compute_dx_and_h_from_rho0

        kappa = params.get('kappa', 1.2)
        fill_rate = params.get('fill', 0.47)
        dx_eq, h_eq, N_eq, m_p_eq= compute_dx_and_h_from_rho0(
            rho0            = self.rho0,
            m_total         = params['m_total'],
            R               = self.R,
            H               = self.H,
            fill            = fill_rate,
            kappa           = kappa,
            dx_search_range = (0.0005, 0.005)
        )

        # 用反推结果更新 h，重新实例化核函数
        self.h       = h_eq
        self.dx      = dx_eq
        self.particle_radius = dx_eq * 0.5
        self.kernels = SPHKernels(self.h)

        pos, sum_W = init_granular_particles(
            self.R, self.H, self.h,
            dx_eq, fill_rate,
            self.kernels.cubic_spline
        )

        self.pos             = pos
        self.num_p           = len(pos)
        self.m_p             = params['m_total'] / self.num_p
       

        self.b_pos, self.psi_b = init_boundary_particles(
            self.R, self.H, dx_eq, self.h,
            self.rho0, self.kernels.cubic_spline
        )

        print(f"\n粒子初始化（ρ₀ 反推模式）:")
        print(f"  流体粒子数:       {self.num_p}")
        print(f"  单粒子质量 (m_p): {self.m_p * 1e6:.4f} mg")
        print(f"  理论初始密度:     {self.m_p * sum_W:.2f} kg/m³")
        print(f"  粒子半径:         {self.particle_radius * 1000:.3f} mm")
        print(f"  h/dx:             {self.h / self.dx:.3f}")

    def _compute_pcisph_factor(self, params):
        target_rho = self.rho0
        dx_prime   = (self.m_p / target_rho) ** (1.0 / 3.0)

        r = np.arange(-self.h * 2 + 1e-9, self.h * 2 + 1e-9, dx_prime)
        xv, yv, zv   = np.meshgrid(r, r, r)
        pts           = np.vstack([xv.ravel(), yv.ravel(), zv.ravel()]).T
        dists         = np.linalg.norm(pts, axis=1)
        neighbors     = pts[dists <= self.h * 2]

        sum_grad    = np.zeros(3)
        sum_grad_sq = 0.0
        for nj in neighbors:
            r_n = np.linalg.norm(nj)
            if r_n > 1e-9:
                g = self.kernels.cubic_spline_gradient(
                    nj[None, :], np.array([r_n]))[0]
                sum_grad    += g
                sum_grad_sq += np.dot(g, g)

        denom = -(np.dot(sum_grad, sum_grad) + sum_grad_sq)
        beta  = (self.m_p / self.rho0) ** 2*2.0

        if abs(denom) > 1e-12:
            delta = -1.0 / (beta * denom)
        else:
            print("  [Warning] PCISPH Factor 分母过小，使用默认值")
            delta = 0.1 * self.rho0
        print(f"  k_pcisph (no dt) = {delta:.2e}")
        return delta

    def _compute_friction_factor(self):
        dx_sample = self.h * 0.45
        r = np.arange(-self.h * 2, self.h * 2 + 1e-9, dx_sample)
        xv, yv, zv = np.meshgrid(r, r, r)
        pts        = np.vstack([xv.ravel(), yv.ravel(), zv.ravel()]).T
        dists      = np.linalg.norm(pts, axis=1)
        neighbors  = pts[dists <= self.h * 2]

        sum_grad_sq = 0.0
        for nj in neighbors:
            r_n = np.linalg.norm(nj)
            if r_n > 1e-9:
                g = self.kernels.cubic_spline_gradient(
                    nj[None, :], np.array([r_n]))[0]
                sum_grad_sq += np.dot(g, g)

        denom = -(self.m_p / self.rho0) ** 2 * 2.0 * sum_grad_sq
        k_friction = (-0.5 / denom if abs(denom) > 1e-12
                      else 0.1 * self.rho0 / self.dt)
        print(f"  k_friction (no dt) = {k_friction:.2e}")
        return k_friction

    # ----------------------------------------------------------
    # GPU 状态同步
    # ----------------------------------------------------------

    def _upload_state_to_gpu(self):
        self.pk.pos.from_numpy(self.pos.astype(np.float64))
        self.pk.vel.from_numpy(self.vel.astype(np.float64))
        self.pk.rho.from_numpy(self.rho.astype(np.float64))
        self.pk.pressure.from_numpy(self.pressure.astype(np.float64))

    def _download_state_from_gpu(self):
        self.pos      = self.pk.pos.to_numpy()[:self.num_p]
        self.vel      = self.pk.vel.to_numpy()[:self.num_p]
        self.rho      = self.pk.rho.to_numpy()[:self.num_p]
        self.pressure = self.pk.pressure.to_numpy()[:self.num_p]

    # ----------------------------------------------------------
    # CFL 时间步（与原版完全一致）
    # ----------------------------------------------------------

    def _update_time_step(self):
        v_mag   = np.linalg.norm(self.vel, axis=1)
        max_vel = max(float(np.max(v_mag)) if len(v_mag) > 0 else 0.0, 1e-6)
        dt_cfl  = self.lambda_cfl * (self.h / max_vel)
        dt_next = max(self.min_dt, min(dt_cfl, self.max_dt))
        if dt_next > self.dt:
            dt_next = min(dt_next, self.dt * 1.2)
        self.dt     = dt_next
        self.dem.dt = self.dt

    # ----------------------------------------------------------
    # 主时间步（与原版逻辑完全一致）
    # ----------------------------------------------------------

    def step(self):
        self._update_time_step()
        self.time += self.dt

        inv_dt2            = 1.0 / (self.dt ** 2)
        inv_dt             = 1.0 / self.dt
        frame              = int(self.time / 0.01)
        current_k_pcisph   = self.k_pcisph * inv_dt2
        current_k_friction = self.k_friction * inv_dt

        # ---- 阶段 0 ----
        boundary_data = self._update_boundary_motion()

        self._pos_n.from_numpy(self.pos.astype(np.float64))
        self._vel_n.from_numpy(self.vel.astype(np.float64))

        F_ext_np    = self._compute_external_forces(self.vel, self.pos)
        F_ext_tiled = np.tile(F_ext_np, (self.num_p, 1)).astype(np.float64)
        self._F_ext.from_numpy(F_ext_tiled)

        self.pk.reset_iteration_state(self.num_p)
        _zero_vec3_field(self._forces_dem, self.num_p)  # 模块级 kernel

        # ---- 阶段 1：迭代 ----
        max_iterations    = 8
        actual_iterations = 0
        rho_np  = np.zeros(self.num_p, dtype=np.float64)
        mode_np = np.zeros(self.num_p, dtype=np.int32)

        for k in range(max_iterations):
            actual_iterations = k + 1

            # Step 1: 预测
            self.pk.predict_vel_pos(
                self.num_p,
                self._pos_n, self._vel_n,
                self._F_ext, self._forces_dem,
                k, self.dt,
                self._vel_pred, self._pos_pred
            )

            pos_pred_np = self._pos_pred.to_numpy()[:self.num_p]
            vel_pred_np = self._vel_pred.to_numpy()[:self.num_p]
            curr_b_pos  = boundary_data['pos']

            # Step 2: 邻域搜索
            self.ns.build_and_query(pos_pred_np, curr_b_pos, 2 * self.h)

            self.pk.pos.from_numpy(pos_pred_np)
            self.pk.vel.from_numpy(vel_pred_np)
            self.pk.b_pos.from_numpy(curr_b_pos.astype(np.float64))

            # Step 2: 密度
            rho_np = self.density_calc.compute(
                self.num_p, self.ns,
                self.pk.b_pos, self._psi_b_field
            )
            self._rho_field.from_numpy(rho_np)
            self.pk.sync_rho_and_mode(self.num_p, self._rho_field)
            mode_np = self.pk.particle_mode.to_numpy()[:self.num_p]

            # Step 3: 应变率 & 应力
            self.pk.compute_strain_rate_and_stress(
                self.num_p, current_k_friction,
                self.ns.neighbors_ff, self.ns.neighbor_count_ff
            )

            # Step 4: 压力
            self.pk.update_pressure(self.num_p, current_k_pcisph)

            # Step 5: SPH 力
            self.pk.set_boundary_velocity(boundary_data['velocity'])
            self.pk.compute_sph_forces(self.num_p, self.ns)

            # Step 6: DEM 力
            if self.enable_dem:
                forces_dem_np = self.dem.compute_dem_forces_batch(
                    pos_pred_np, vel_pred_np,
                    self.particle_radius, mode_np, self.ns
                )
                self._forces_dem.from_numpy(forces_dem_np.astype(np.float64))
            else:
                _zero_vec3_field(self._forces_dem, self.num_p)  # 模块级 kernel

            # Step 7: 收敛
            if self.pk.check_convergence(self.num_p, rho_np, mode_np, k):
                break

        # ---- 阶段 2：最终状态 ----
        self.pk.finalize_vel_pos(
            self.num_p,
            self._pos_n, self._vel_n,
            self._F_ext, self._forces_dem,
            self.dt, self.max_velocity_limit,
            self._vel_final, self._pos_final
        )

        self.pk.pos.from_numpy(self._pos_final.to_numpy()[:self.num_p])
        self.pk.vel.from_numpy(self._vel_final.to_numpy()[:self.num_p])
        _apply_boundary_constraints_kernel(
                    self.pk.pos,
                    self.pk.vel,
                    self.num_p,
                    self.R,
                    self.H,
                    self.current_wall_y,
                    self.dem_restitution
                )

        self._download_state_from_gpu()
        self.rho = rho_np

        # 统计 & 日志
        forces_sph    = self.pk.get_forces_numpy(self.num_p)
        forces_dem_np = self._forces_dem.to_numpy()[:self.num_p]
        total_wall_f  = self._compute_wall_force(forces_sph, mode_np)
        num_sph = int(np.sum(mode_np == 1))
        num_dem = int(np.sum(mode_np == 0))

        self._log_step_info(frame, actual_iterations, total_wall_f,
                            num_sph, num_dem, forces_sph, forces_dem_np)
        return total_wall_f

    # ----------------------------------------------------------
    # 阶段 0 辅助（与原版完全一致）
    # ----------------------------------------------------------

    def _update_boundary_motion(self):
        omega = 2 * np.pi * self.freq
        y_w   = self.A * np.sin(omega * self.time)
        v_w   = self.A * omega * np.cos(omega * self.time)
        curr_b_pos = self.b_pos.copy()
        curr_b_pos[:, 1] += y_w
        self.current_wall_y = y_w
        return {
            'pos':          curr_b_pos,
            'velocity':     np.array([0.0, v_w, 0.0]),
            'displacement': y_w
        }

    def _compute_external_forces(self, vel_n, pos_n):
        F_gravity   = self.m_p * np.array([0.0, -9.81, 0.0])
        F_viscosity = self._compute_external_viscosity_forces(vel_n, pos_n)
        return F_gravity + F_viscosity

    def _compute_external_viscosity_forces(self, vel, pos):
        return np.zeros(3, dtype=np.float64)

    # ----------------------------------------------------------
    # 工具函数
    # ----------------------------------------------------------

    def _zero_field(self, field, num: int):
        """调用模块级 kernel 清零 Vector3 字段"""
        _zero_vec3_field(field, num)

    def _compute_wall_force(self, forces_sph, mode_np):
        sph_mask = np.where(mode_np == 1)[0]
        if len(sph_mask) > 0:
            return float(np.sum(-forces_sph['boundary'][sph_mask, 1]))
        return 0.0

    def _log_step_info(self, frame, actual_iterations, total_wall_f,
                       num_sph, num_dem, forces_sph, forces_dem):
        all_forces = forces_sph.copy()
        all_forces['dem'] = forces_dem
        self.logger.log(
            frame, self.time, actual_iterations, all_forces,
            {'rho': self.rho, 'pressure': self.pressure,
             'vel': self.vel, 'rho0': self.rho0},
            {'dem': num_dem, 'sph': num_sph}
        )
        max_vel   = float(np.max(np.linalg.norm(self.vel, axis=1)))
        max_dem_f = (float(np.max(np.linalg.norm(forces_dem, axis=1)))
                     if np.any(forces_dem) else 0.0)
       # print(f"Frame {frame:4d} | SPH:{num_sph:3d} DEM:{num_dem:3d} | "
              #f"Iter:{actual_iterations} | max|v|={max_vel:.2e} | "
              #f"Wall_F={total_wall_f:.2e} | max_DEM_F={max_dem_f:.2e}")