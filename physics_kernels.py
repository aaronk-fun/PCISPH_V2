"""
物理计算 Taichi Kernel 模块
所有热点循环的 GPU Kernel 实现
与原版计算逻辑完全一致
"""
import taichi as ti
import numpy as np


@ti.data_oriented
class PhysicsKernels:

    def __init__(self, max_p: int, max_b: int, max_nb: int, kernels):
        self.max_p       = max_p
        self.max_b       = max_b
        self.max_nb      = max_nb
        self.sph_kernels = kernels

        # 粒子状态
        self.pos           = ti.Vector.field(3, dtype=ti.f64, shape=max_p)
        self.vel           = ti.Vector.field(3, dtype=ti.f64, shape=max_p)
        self.rho           = ti.field(dtype=ti.f64, shape=max_p)
        self.pressure      = ti.field(dtype=ti.f64, shape=max_p)
        self.particle_mode = ti.field(dtype=ti.i32,  shape=max_p)
        self.s_tensor      = ti.Matrix.field(3, 3, dtype=ti.f64, shape=max_p)
        self.strain_rate   = ti.Matrix.field(3, 3, dtype=ti.f64, shape=max_p)

        # 边界
        self.b_pos = ti.Vector.field(3, dtype=ti.f64, shape=max_b)
        self.psi_b = ti.field(dtype=ti.f64, shape=max_b)

        # 力
        self.f_pressure = ti.Vector.field(3, dtype=ti.f64, shape=max_p)
        self.f_boundary = ti.Vector.field(3, dtype=ti.f64, shape=max_p)
        self.f_friction = ti.Vector.field(3, dtype=ti.f64, shape=max_p)

        # 标量参数
        self._m_p   = ti.field(dtype=ti.f64, shape=())
        self._rho0  = ti.field(dtype=ti.f64, shape=())
        self._h     = ti.field(dtype=ti.f64, shape=())
        self._theta = ti.field(dtype=ti.f64, shape=())
        self._c_x   = ti.field(dtype=ti.f64, shape=())
        self._eps   = ti.field(dtype=ti.f64, shape=())
        self._b_vel = ti.Vector.field(3, dtype=ti.f64, shape=())

    def set_params(self, m_p, rho0, h, theta, c_x, eps):
        self._m_p[None]   = m_p
        self._rho0[None]  = rho0
        self._h[None]     = h
        self._theta[None] = theta
        self._c_x[None]   = c_x
        self._eps[None]   = eps

    def set_boundary_velocity(self, v_w_vec: np.ndarray):
        self._b_vel[None] = ti.math.vec3(
            float(v_w_vec[0]), float(v_w_vec[1]), float(v_w_vec[2]))

    # ==============================================================
    # 工具函数
    # ==============================================================

    @ti.func
    def _artificial_viscosity_coef(self,
                                    pos_i: ti.math.vec3,
                                    vel_i: ti.math.vec3,
                                    pos_b: ti.math.vec3) -> ti.f64:
        x_ib      = pos_i - pos_b
        v_ib      = vel_i - self._b_vel[None]
        x_norm_sq = x_ib.dot(x_ib)
        v_dot_x   = v_ib.dot(x_ib)
        Pi_ib = 0.0
        if x_norm_sq > 1e-12 and v_dot_x < 0.0:
            Pi_ib = (-self._c_x[None] / (2.0 * self._rho0[None])
                     * v_dot_x / (x_norm_sq + self._eps[None]))
        return Pi_ib

    # ==============================================================
    # Step 2: 密度同步 & 粒子模态
    # ==============================================================

    @ti.kernel
    def sync_rho_and_mode(self, num_p: int, rho_in: ti.template()):
        for i in range(num_p):
            self.rho[i] = rho_in[i]
            if rho_in[i] > self._rho0[None]:
                self.particle_mode[i] = 1
            else:
                self.particle_mode[i] = 0

    # ==============================================================
    # Step 3: 应变率 & 应力张量
    # ==============================================================

    @ti.kernel
    def compute_strain_rate_and_stress(self,
                                        num_p: int,
                                        current_k_friction: ti.f64,
                                        neighbors_ff: ti.template(),
                                        neighbor_count_ff: ti.template()):
        for i in range(num_p):
            if self.particle_mode[i] != 1:
                continue
            if neighbor_count_ff[i] <= 1:
                continue

            grad_u = ti.Matrix([[0.0, 0.0, 0.0],
                                 [0.0, 0.0, 0.0],
                                 [0.0, 0.0, 0.0]])

            for k in range(neighbor_count_ff[i]):
                j = neighbors_ff[i, k]
                if j == i:
                    continue
                if self.particle_mode[j] != 1:
                    continue
                r_vec = self.pos[i] - self.pos[j]
                r     = r_vec.norm()
                g     = self.sph_kernels.cubic_spline_gradient_ti(r_vec, r)
                dv    = self.vel[j] - self.vel[i]
                rho_j = self.rho[j]
                for a in ti.static(range(3)):
                    for b in ti.static(range(3)):
                        grad_u[a, b] += (self._m_p[None] / rho_j) * dv[a] * g[b]

            sr = 0.5 * (grad_u + grad_u.transpose())
            self.strain_rate[i] = sr
            self.s_tensor[i]   += current_k_friction * sr

            # Drucker-Prager 屈服
            trace_s = (self.s_tensor[i][0, 0] +
                       self.s_tensor[i][1, 1] +
                       self.s_tensor[i][2, 2])
            dev_s = self.s_tensor[i] - (trace_s / 3.0) * ti.Matrix.identity(ti.f64, 3)
            s_norm_sq = 0.0
            for a in ti.static(range(3)):
                for b in ti.static(range(3)):
                    s_norm_sq += dev_s[a, b] * dev_s[a, b]
            s_norm = ti.sqrt(s_norm_sq)

            p_i = self.pressure[i]
            if p_i < 0.0:
                p_i = 0.0
            yield_limit = p_i * ti.sqrt(2.0) * ti.sin(self._theta[None])
            if s_norm > yield_limit and s_norm > 1e-9:
                self.s_tensor[i] = dev_s * (yield_limit / s_norm)

    # ==============================================================
    # Step 4: 压力更新
    # ==============================================================

    @ti.kernel
    def update_pressure(self, num_p: int, current_k_pcisph: ti.f64):
        for i in range(num_p):
            if self.particle_mode[i] != 1:
                self.pressure[i] = 0.0
            else:
                density_error = self.rho[i] - self._rho0[None]
                if density_error < 0.0:
                    density_error = 0.0
                new_p = self.pressure[i] + current_k_pcisph * density_error
                if new_p > 0.0:
                    self.pressure[i] = new_p
                else:
                    self.pressure[i] = 0.0

    # ==============================================================
    # Step 5: SPH 力计算
    # ==============================================================

    @ti.kernel
    def _zero_forces(self, num_p: int):
        for i in range(num_p):
            self.f_pressure[i] = ti.math.vec3(0.0, 0.0, 0.0)
            self.f_boundary[i] = ti.math.vec3(0.0, 0.0, 0.0)
            self.f_friction[i] = ti.math.vec3(0.0, 0.0, 0.0)

    @ti.kernel
    def compute_pressure_forces(self,
                                  num_p: int,
                                  neighbors_ff: ti.template(),
                                  neighbor_count_ff: ti.template(),
                                  neighbors_fb: ti.template(),
                                  neighbor_count_fb: ti.template()):
        for i in range(num_p):
            if self.particle_mode[i] != 1:
                continue
            rho_i = self.rho[i]
            p_i   = self.pressure[i]

            fp = ti.math.vec3(0.0, 0.0, 0.0)
            for k in range(neighbor_count_ff[i]):
                j = neighbors_ff[i, k]
                if j == i:
                    continue
                if self.particle_mode[j] != 1:
                    continue
                rho_j = self.rho[j]
                r_vec = self.pos[i] - self.pos[j]
                r     = r_vec.norm()
                g     = self.sph_kernels.cubic_spline_gradient_ti(r_vec, r)
                coeff = -(self._m_p[None] ** 2) * (
                    p_i / (rho_i ** 2) + self.pressure[j] / (rho_j ** 2))
                fp += coeff * g
            self.f_pressure[i] = fp

            fb = ti.math.vec3(0.0, 0.0, 0.0)
            for k in range(neighbor_count_fb[i]):
                b     = neighbors_fb[i, k]
                r_vec = self.pos[i] - self.b_pos[b]
                r     = r_vec.norm()
                g     = self.sph_kernels.cubic_spline_gradient_ti(r_vec, r)
                coeff = -(self._m_p[None] * self.psi_b[b] * p_i / (rho_i ** 2))
                fb += coeff * g
            self.f_boundary[i] = fb

    @ti.kernel
    def compute_friction_forces(self,
                                  num_p: int,
                                  neighbors_ff: ti.template(),
                                  neighbor_count_ff: ti.template(),
                                  neighbors_fb: ti.template(),
                                  neighbor_count_fb: ti.template()):
        for i in range(num_p):
            if self.particle_mode[i] != 1:
                continue
            rho_i = self.rho[i]

            # ---- 流体-流体摩擦力 ----
            ff = ti.math.vec3(0.0, 0.0, 0.0)
            for k in range(neighbor_count_ff[i]):
                j = neighbors_ff[i, k]
                if j == i:
                    continue
                r_vec = self.pos[i] - self.pos[j]
                r     = r_vec.norm()
                g     = self.sph_kernels.cubic_spline_gradient_ti(r_vec, r)
                rho_j = self.rho[j]

                # 关键修复：用 sph_scale 乘法代替 if/else 条件赋值
                # mode[j]==1(SPH) → sph_scale=1.0，双边应力
                # mode[j]==0(DEM) → sph_scale=0.0，仅 i 的应力（s_j=0）
                sph_scale = ti.cast(self.particle_mode[j] == 1, ti.f64)
                contrib = (self.s_tensor[i] / (rho_i ** 2)
                           + sph_scale * self.s_tensor[j] / (rho_j ** 2))

                ff += -(self._m_p[None] ** 2) * contrib @ g
            self.f_friction[i] = ff

            # ---- 流体-边界摩擦力（公式 10：取范数较大者）----
            F_rigid = ti.math.vec3(0.0, 0.0, 0.0)
            F_visc  = ti.math.vec3(0.0, 0.0, 0.0)
            for k in range(neighbor_count_fb[i]):
                b     = neighbors_fb[i, k]
                r_vec = self.pos[i] - self.b_pos[b]
                r     = r_vec.norm()
                g     = self.sph_kernels.cubic_spline_gradient_ti(r_vec, r)
                coeff = -(self._m_p[None] * self.psi_b[b])
                F_rigid += coeff * (self.s_tensor[i] / (rho_i ** 2)) @ g
                Pi_ib = self._artificial_viscosity_coef(
                    self.pos[i], self.vel[i], self.b_pos[b])
                F_visc += coeff * Pi_ib * g

            norm_r = F_rigid.norm()
            norm_v = F_visc.norm()
            if norm_r >= norm_v:
                self.f_friction[i] += F_rigid
            else:
                self.f_friction[i] += F_visc

    def compute_sph_forces(self, num_p: int, ns):
        self._zero_forces(num_p)
        self.compute_pressure_forces(
            num_p,
            ns.neighbors_ff, ns.neighbor_count_ff,
            ns.neighbors_fb, ns.neighbor_count_fb)
        self.compute_friction_forces(
            num_p,
            ns.neighbors_ff, ns.neighbor_count_ff,
            ns.neighbors_fb, ns.neighbor_count_fb)

    def get_forces_numpy(self, num_p: int):
        return {
            'pressure': self.f_pressure.to_numpy()[:num_p],
            'boundary': self.f_boundary.to_numpy()[:num_p],
            'friction': self.f_friction.to_numpy()[:num_p],
        }

    # ==============================================================
    # 阶段 1 预测步
    # ==============================================================

    @ti.kernel
    def predict_vel_pos(self,
                         num_p: int,
                         pos_n: ti.template(),
                         vel_n: ti.template(),
                         F_ext: ti.template(),
                         forces_dem: ti.template(),
                         iteration: int,
                         dt: ti.f64,
                         vel_out: ti.template(),
                         pos_out: ti.template()):
        """
        修复：用 sph_scale 系数代替 if/else 对 F_total 的条件赋值
        """
        for i in range(num_p):
            sph_scale = ti.cast(iteration > 0, ti.f64)
            F_total   = (F_ext[i]
                         + sph_scale * self.f_pressure[i]
                         + sph_scale * self.f_boundary[i]
                         + sph_scale * self.f_friction[i]
                         + sph_scale * forces_dem[i])
            vel_out[i] = vel_n[i] + (F_total / self._m_p[None]) * dt
            pos_out[i] = pos_n[i] + vel_out[i] * dt

    # ==============================================================
    # 阶段 2 最终状态
    # ==============================================================

    @ti.kernel
    def finalize_vel_pos(self,
                          num_p: int,
                          pos_n: ti.template(),
                          vel_n: ti.template(),
                          F_ext: ti.template(),
                          forces_dem: ti.template(),
                          dt: ti.f64,
                          max_vel_limit: ti.f64,
                          vel_out: ti.template(),
                          pos_out: ti.template()):
        for i in range(num_p):
            F_total = (F_ext[i]
                       + self.f_pressure[i]
                       + self.f_boundary[i]
                       + self.f_friction[i]
                       + forces_dem[i])
            v_new  = vel_n[i] + (F_total / self._m_p[None]) * dt
            v_norm = v_new.norm()
            if v_norm > max_vel_limit:
                v_new = v_new * (max_vel_limit / v_norm)
            vel_out[i] = v_new
            pos_out[i] = pos_n[i] + v_new * dt

    # ==============================================================
    # 辅助
    # ==============================================================

    @ti.kernel
    def reset_iteration_state(self, num_p: int):
        for i in range(num_p):
            self.pressure[i]    = 0.0
            self.s_tensor[i]    = ti.Matrix.zero(ti.f64, 3, 3)
            self.strain_rate[i] = ti.Matrix.zero(ti.f64, 3, 3)

    def check_convergence(self, num_p: int, rho_np: np.ndarray,
                           mode_np: np.ndarray, iteration: int) -> bool:
        if iteration < 2:
            return False
        sph_mask = mode_np == 1
        num_sph  = int(np.sum(sph_mask))
        if num_sph > 0:
            max_err = float(np.max(
                np.abs(rho_np[sph_mask] - self._rho0[None]) / self._rho0[None]
            ))
            return max_err < 0.01
        return True