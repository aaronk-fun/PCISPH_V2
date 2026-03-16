"""
粒子初始化模块
dx 和 h 由 ρ₀ 和 kappa 联立反推，保证参数体系自洽
"""
import numpy as np
import math
from scipy.spatial import cKDTree
from scipy.optimize import brentq

def _generate_hcp_positions(R, H, h, dx, fill):
    """
    生成严格数学精确的 3D HCP (六方最密堆积) 粒子坐标
    保证空间中任意相邻粒子的中心距离绝对 >= dx，彻底消除初始穿透。
    """
    import math
    r_inner = R - h
    if r_inner <= 0:
        return []
        
    y_start = h * 2.0
    target_y = H * fill
    
    # HCP 晶格的精确数学间距
    dy = dx * math.sqrt(2.0 / 3.0)           # 层与层之间的高度差
    dz_base = dx * math.sqrt(3.0) / 2.0      # 同一层内，行与行之间的深度差
    shift_z_layer = dx * math.sqrt(3.0) / 6.0 # 奇数层整体在 Z 方向的偏移量
    
    positions = []
    j = 0  # 层级索引 (Y方向)
    y = y_start
    
    # 确定逻辑网格搜索范围 (略大于容器半径，防止漏掉边界)
    max_k = int(R / dz_base) + 2
    max_i = int(R / dx) + 2
    
    while y <= target_y + 1e-9:
        # 奇数层的 Z 方向凹坑偏移
        layer_z_offset = (j % 2) * shift_z_layer
        
        for k in range(-max_k, max_k + 1):
            z = k * dz_base + layer_z_offset
            
            # 严格剔除圆柱体边界外的行
            if z * z > r_inner * r_inner:
                continue
                
            # 计算当前行的 X 方向交错偏移
            # 依赖于当前层 (j) 和当前行 (k) 的奇偶性，以完美卡入凹坑
            shift_x = (abs(k) % 2) * (dx / 2.0) + (j % 2) * (dx / 2.0)
            
            for i in range(-max_i, max_i + 1):
                x = i * dx + shift_x
                
                # 严格的圆柱体内部几何检查
                if x * x + z * z <= r_inner * r_inner:
                    positions.append([x, y, z])
                    
        y += dy
        j += 1
        
    return positions

# ==============================================================
# 核心：联立求解 dx 和 h
# ==============================================================

def compute_dx_and_h_from_rho0(rho0, m_total, R, H, fill, kappa,
                                dx_search_range=(0.0005, 0.020)):
    """
    联立求解 dx 和 h，使得：
      1. 理论密度 ρ_theoretical(dx, h) = ρ₀
      2. h = kappa × dx

    参数：
      rho0:             参考密度 (kg/m³)
      m_total:          总质量 (kg)
      R, H, fill:       容器参数
      kappa:            h/dx 比值（推荐 1.2~1.5）
      dx_search_range:  dx 搜索范围 (m)
    """
    from kernels import SPHKernels

    def density_residual(dx):
        h = kappa * dx
        kern = SPHKernels(h)
        N = _count_particles_hcp(R, H, h, dx, fill)
        if N == 0:
            return -rho0
        m_p   = m_total / N
        sum_W = _compute_hcp_sum_W(dx, h, kern.cubic_spline)
        return m_p * sum_W - rho0

    dx_lo, dx_hi = dx_search_range
    res_lo = density_residual(dx_lo)
    res_hi = density_residual(dx_hi)

    print(f"\n{'='*52}")
    print(f"  联立求解 dx 和 h（h = {kappa} × dx）")
    print(f"  目标 ρ₀ = {rho0:.1f} kg/m³")
    print(f"  dx={dx_lo*1000:.2f}mm → ρ = {rho0 + res_lo:.1f} kg/m³")
    print(f"  dx={dx_hi*1000:.2f}mm → ρ = {rho0 + res_hi:.1f} kg/m³")

    if res_lo * res_hi > 0:
        raise ValueError(
            f"搜索范围 [{dx_lo*1000:.2f}, {dx_hi*1000:.2f}] mm 内无解。\n"
            f"  res_lo={res_lo:.1f}, res_hi={res_hi:.1f}\n"
            f"请扩大 dx_search_range 或调整 kappa。"
        )

    dx_eq = brentq(density_residual, dx_lo, dx_hi, xtol=1e-8)
    h_eq  = kappa * dx_eq

    from kernels import SPHKernels
    kern_eq  = SPHKernels(h_eq)
    N_eq     = _count_particles_hcp(R, H, h_eq, dx_eq, fill)
    m_p_eq   = m_total / N_eq
    sum_W_eq = _compute_hcp_sum_W(dx_eq, h_eq, kern_eq.cubic_spline)
    rho_check = m_p_eq * sum_W_eq
    nb_count  = _estimate_neighbor_count(dx_eq, h_eq)

    print(f"\n  求解结果：")
    print(f"    dx  = {dx_eq*1000:.4f} mm")
    print(f"    h   = {h_eq*1000:.4f} mm  (= {kappa:.1f} × dx)")
    print(f"    N   = {N_eq} 粒子")
    print(f"    m_p = {m_p_eq*1e6:.4f} mg")
    print(f"    ρ_theoretical = {rho_check:.3f} kg/m³  "
          f"(目标 {rho0:.1f}, 误差 {abs(rho_check-rho0)/rho0*100:.4f}%)")
    print(f"    预估邻居数 ≈ {nb_count}  "
          f"({'✓ 合理' if 20 <= nb_count <= 80 else '⚠ 建议调整 kappa'})")
    print(f"{'='*52}")

    return dx_eq, h_eq, N_eq, m_p_eq


# ==============================================================
# 内部工具函数
# ==============================================================

def _count_particles_hcp(R, H, h, dx, fill):
    """统计在给定 dx 下 HCP 排列能生成的粒子数"""
    pts = _generate_hcp_positions(R, H, h, dx, fill)
    return len(pts)

def _compute_hcp_sum_W(dx, h, kernel_func):
    """计算 HCP 排列下中心粒子的核函数求和 Σ W(r_ij, h)"""
    dy = dx * np.sqrt(2.0 / 3.0)
    dz = dx * np.sqrt(3.0) / 2.0
    max_layers = int(np.ceil(2.0 * h / min(dy, dz, dx))) + 2
    sum_W = 0.0
    for j_s in range(-max_layers, max_layers + 1):
        y_s = j_s * dy
        for k_s in range(-max_layers, max_layers + 1):
            z_s = k_s * dz
            shift_x = (dx / 2.0) if ((j_s + k_s) % 2 == 1) else 0.0
            for i_s in range(-max_layers, max_layers + 1):
                curr_x = i_s * dx + shift_x
                dist = np.sqrt(curr_x ** 2 + y_s ** 2 + z_s ** 2)
                if dist < 2.0 * h:
                    sum_W += kernel_func(np.array([dist]))[0]
    return sum_W


def _estimate_neighbor_count(dx, h):
    """估算 HCP 排列下 2h 范围内的邻居数（不含自身）"""
    dy = dx * np.sqrt(2.0 / 3.0)
    dz = dx * np.sqrt(3.0) / 2.0
    max_layers = int(np.ceil(2.0 * h / min(dy, dz, dx))) + 2
    count = 0
    for j_s in range(-max_layers, max_layers + 1):
        for k_s in range(-max_layers, max_layers + 1):
            shift_x = (dx / 2.0) if ((j_s + k_s) % 2 == 1) else 0.0
            for i_s in range(-max_layers, max_layers + 1):
                curr_x = i_s * dx + shift_x
                dist = np.sqrt(curr_x ** 2 +
                               (j_s * dy) ** 2 +
                               (k_s * dz) ** 2)
                if 1e-9 < dist < 2.0 * h:
                    count += 1
    return count


# ==============================================================
# 粒子生成函数
# ==============================================================

def init_granular_particles(R, H, h, dx, fill, kernel_func):

    """
    初始化流体/颗粒粒子 (精确 HCP 排布)
    """
    import numpy as np
    
    # 1. 直接获取无穿透的精确坐标
    positions = _generate_hcp_positions(R, H, h, dx, fill)
    pos_np = np.array(positions, dtype=np.float64)
    
    if len(pos_np) == 0:
        return pos_np, 0.0
        
    # 2. 预计算 HCP 内部粒子的核函数权重和 (用于反推单粒子质量)
    sum_W = _compute_hcp_sum_W(dx, h, kernel_func)
    
    return pos_np, sum_W


def init_boundary_particles(R, H, dx, h, rho0, kernel_func):
    """
    初始化边界粒子并计算 Psi_b 权重
    与原版完全一致
    """
    b_pts = []

    for l in range(3):
        curr_R          = R + l * dx
        vertical_offset = l * dx
        n_theta = max(int(2 * np.pi * curr_R / (dx * 0.8)), 12)
        theta   = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)

        # 侧壁
        for y in np.arange(0, H + dx, dx * 0.8):
            for t in theta:
                b_pts.append([curr_R * np.cos(t), y,
                               curr_R * np.sin(t)])

        # 顶盖 & 底盖
        r_range = np.arange(0, curr_R + dx, dx * 0.8)
        for r in r_range:
            if r < 1e-9:
                b_pts.append([0.0, -l * dx * 0.5,          0.0])
                b_pts.append([0.0,  H + vertical_offset,    0.0])
            else:
                n_t = max(1, int(2 * np.pi * r / (dx * 0.8)))
                for t in np.linspace(0, 2 * np.pi, n_t, endpoint=False):
                    b_pts.append([r * np.cos(t), -l * dx * 0.5,
                                  r * np.sin(t)])
                    b_pts.append([r * np.cos(t),  H + vertical_offset,
                                  r * np.sin(t)])

    b_pos = np.array(b_pts)

    # 计算边界粒子体积权重 ψ_b
    psi_b  = np.zeros(len(b_pos))
    b_tree = cKDTree(b_pos)

    for i in range(len(b_pos)):
        idx_neighbors = b_tree.query_ball_point(b_pos[i], h * 2)
        delta_b = 0.0
        for j in idx_neighbors:
            dist    = np.linalg.norm(b_pos[i] - b_pos[j])
            delta_b += kernel_func(np.array([dist]))[0]
        psi_b[i] = rho0 / delta_b if delta_b > 1e-9 else rho0

    return b_pos, psi_b


def calibrate_initial_density(pos, boundary_pos, m_p, psi_b,
                               rho0, h, kernel_func):
    """
    校准初始密度并生成诊断信息
    与原版完全一致，新增 SPH 模式粒子统计
    """
    from density_utils import DensityCalculator

    rho = DensityCalculator.compute_density_batch(
        pos, boundary_pos, m_p, psi_b, kernel_func, 2 * h
    )

    p_tree = cKDTree(pos)

    print(f"\n=== 初始密度诊断 ===")
    print(f"  目标密度 ρ₀:  {rho0:.1f} kg/m³")
    print(f"  实际密度:     {rho.mean():.1f} ± {rho.std():.1f} kg/m³")
    print(f"  密度范围:     [{rho.min():.1f}, {rho.max():.1f}]")
    print(f"  误差:         {(rho.mean() / rho0 - 1) * 100:.1f}%")

    neighbor_counts = [
        len(p_tree.query_ball_point(pos[i], 2 * h))
        for i in range(len(pos))
    ]
    print(f"\n  流体邻居数:   平均={np.mean(neighbor_counts):.1f}, "
          f"范围=[{np.min(neighbor_counts)}, {np.max(neighbor_counts)}]")

    low_mask  = rho < 0.8 * rho0
    high_mask = rho > rho0
    print(f"\n  低密度粒子 (<80% ρ₀): {low_mask.sum()}/{len(pos)} "
          f"({low_mask.sum() / len(pos) * 100:.1f}%)")
    print(f"  SPH模式粒子  (>ρ₀):   {high_mask.sum()}/{len(pos)} "
          f"({high_mask.sum() / len(pos) * 100:.1f}%)")

    return rho