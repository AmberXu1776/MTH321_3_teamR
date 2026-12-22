# -*- coding: utf-8 -*-
"""solvers.py — MTH321 Project 3 (Direction 1) Wave 1: 一维热传导 IBVP 统一求解器框架.

问题类
------
    u_t = d/dx( a(x) u_x ) + s(x, t),   x ∈ (0, 1), t ∈ (0, T]
    u(0, t) = gL(t),   u(1, t) = gR(t)      (允许非零时变 Dirichlet 边界)
    u(x, 0) = u0(x)

网格约定
--------
    N 个内部未知量 u_1..u_N;  h = 1/(N+1);  x_i = i*h (i = 1..N);
    边界节点 x_0 = 0 与 x_{N+1} = 1 的值由 gL/gR 给出.
    常系数 a ≡ κ 时, 离散算子 L = κ·tridiag(1,-2,1)/h² 的特征系统为
        v_j(i) = sin(i j π/(N+1)),   λ_j = -4κ sin²(θ_j/2)/h²,
        θ_j = j π/(N+1),  j = 1..N,   θ_max = N π/(N+1).
    (E2 的精确谱稳定界 r* = 1/(2 sin²(θ_max/2)) 即基于此.)

统一 θ 格式 (θ-method)
----------------------
    (I - θΔt L) u^{n+1} = (I + (1-θ)Δt L) u^n + Δt·[ θ·F(t^{n+1}) + (1-θ)·F(t^n) ]
    其中 L 为面平均(face-average)离散算子, 荷载 F(t) = b(t) + s(t)
    (b: Dirichlet 边界贡献; s: 源项). 荷载与算子同步按 θ 加权 ——
    对 θ = 1/2 即把边界/源数据线性插值到时间中点 (梯形), 与 CN 的二阶
    时间精度一致; θ = 1 时全部取 t^{n+1} (backward Euler); θ = 0 取 t^n (FTCS).

    θ = 0    → FTCS 显式步进 (无需求解线性方程组)
    θ = 1/2  → Crank–Nicolson (scipy.linalg.solve_banded 三对角直接解)
    θ = 1    → backward Euler  (同上)

截断误差与稳定条件 (总览)
------------------------
    * FTCS (θ=0): 局部截断 O(Δt) + O(h²), 光滑解全局 O(Δt)+O(h²).
      常系数谱稳定条件 (Dirichlet):  r = κΔt/h² ≤ 1/(2 sin²(θ_max/2)),
      N→∞ 时趋于 1/2 (有限 N 时略高于 1/2, 见 E2).
      变系数充分条件: Δt·(â_{i+1/2}+â_{i-1/2})/h² ≤ 1 对所有 i
      (对角占优 ⇒ 离散极值原理 ⇒ max-范数稳定).
    * backward Euler (θ=1): O(Δt) + O(h²); 无条件稳定 (A-稳定且 L-稳定,
      刚性高模态被强阻尼).
    * Crank–Nicolson (θ=1/2): O(Δt²) + O(h²); 对对称负半定 L
      (Dirichlet, a>0) 无条件 ℓ₂ 稳定, 但大 r 时无单调性
      (最高模态 |G|→1, 非光滑数据出现有界伪振荡 —— "稳定 ≠ 准确",
      Wave 2 应力测试对象).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

__all__ = [
    "make_grid", "face_coefficients", "assemble_banded", "apply_L_interior",
    "boundary_load", "solve_ibvp", "ftcs", "backward_euler",
    "crank_nicolson", "selftest",
]

_VALID_FACE = ("harmonic", "arithmetic")
_VALID_POLICY = ("theta", "lagged")


def _as_time_func(f):
    """把标量或可调用对象统一成 t 的函数."""
    if callable(f):
        return f
    v = float(f)
    return lambda t: v


def make_grid(N):
    """返回 (h, x): h = 1/(N+1), x = 内部节点坐标 i*h (i=1..N)."""
    h = 1.0 / (N + 1)
    return h, h * np.arange(1, N + 1)


def face_coefficients(a_func, N, kind="harmonic"):
    """面系数 af[k] (k = 0..N), 即面 x_{k+1/2} (节点 k 与 k+1 之间) 上的 a 值近似.

    kind = 'harmonic'   : af = 2·a_k·a_{k+1} / (a_k + a_{k+1})
    kind = 'arithmetic' : af = (a_k + a_{k+1}) / 2

    一致性与精度: 对光滑 a(x), 两种平均都是面值的 O(h²) 近似, 且误差是
    面位置的平滑函数, 代入通量差分后整体空间精度保持二阶 —— E0 将对
    两种平均分别验证二阶收敛. 差异在系数间断/大梯度时显现: 调和平均
    保证穿过间断的离散通量连续 (串联扩散的精确稳态), 是 Wave 2 变系数
    实验 (含间断情形) 的伏笔. 常数 a 时两者恒等于 a. 要求 a(x) > 0.
    """
    h = 1.0 / (N + 1)
    xn = h * np.arange(0, N + 2)
    av = np.asarray(a_func(xn), dtype=float)
    lo, hi = av[:-1], av[1:]
    if kind == "harmonic":
        s = lo + hi
        safe = np.where(s > 0.0, s, 1.0)
        af = np.where(s > 0.0, 2.0 * lo * hi / safe, 0.0)
    elif kind == "arithmetic":
        af = 0.5 * (lo + hi)
    else:
        raise ValueError("face must be one of %r" % (_VALID_FACE,))
    return af


def apply_L_interior(af, h, U):
    """内部矩阵-向量积 L·U (边界节点取 0, 边界值由 boundary_load 单独承载).

    (L u)_i = [af_i·u_{i+1} - (af_i + af_{i-1})·u_i + af_{i-1}·u_{i-1}] / h²,
    i = 1..N; af_i 记 x_{i+1/2} 面系数. L 对称负半定 (Dirichlet, a>0).
    """
    N = U.shape[0]
    up = af[1:N + 1]
    dn = af[0:N]
    V = np.zeros(N + 2)
    V[1:N + 1] = U
    return (up * V[2:] - (up + dn) * V[1:N + 1] + dn * V[:-2]) / (h * h)


def assemble_banded(af, h, N, theta, dt):
    """隐式矩阵 (I - θΔt·L) 的 solve_banded 存储格式 (l = u = 1).

    ab[0, j] = -θΔt·af[j]/h²   (超对角, j = 1..N-1, 连接节点 j 与 j+1)
    ab[1, j] = 1 + θΔt·(af[j+1]+af[j])/h²   (主对角)
    ab[2, j] = -θΔt·af[j+1]/h² (次对角, j = 0..N-2)
    矩阵对称正定 (θ>0, a>0, Dirichlet), 三对角直接解 O(N).
    """
    ab = np.zeros((3, N))
    c = theta * dt / (h * h)
    ab[0, 1:] = -c * af[1:N]
    ab[1, :] = 1.0 + c * (af[1:N + 1] + af[0:N])
    ab[2, :N - 1] = -c * af[1:N]
    return ab


def boundary_load(af, h, N, t, gLf, gRf):
    """Dirichlet 边界荷载向量 b(t): b[0] = af[0]·gL(t)/h², b[-1] = af[N]·gR(t)/h².

    非零时变边界的装配方式: 边界值不出现在未知量里, 而是经 θ 加权
    (θ=1/2 即线性插值到时间中点) 进入右端 —— 这是隐式格式保持时间
    二阶的关键装配点, E0 的 wrong-load 对照专门检验它.
    """
    b = np.zeros(N)
    b[0] = af[0] * gLf(t) / (h * h)
    b[-1] = af[N] * gRf(t) / (h * h)
    return b


def solve_ibvp(N, dt, u0, t_final=None, n_steps=None,
               gL=0.0, gR=0.0, a_func=None, source=None,
               theta=0.5, face="harmonic", load_time_policy="theta",
               callback=None, callback_every=1):
    """统一 θ 格式求解一维热传导 IBVP.

    参数
    ----
    N       : 内部未知量个数 (网格 h = 1/(N+1))
    dt      : 时间步长 (若给 t_final, 实际步长会被微调为 t_final/n)
    u0      : 初值, 可调用 u0(x) 或长度 N 的数组
    t_final / n_steps : 二选一. 给 t_final 时 n = round(t_final/dt) 并令
              dt := t_final/n (终点精确命中); 给 n_steps 时严格按给定
              dt 走 n 步 (E2 需要 Δt 精确等于 r·h² 时用这个).
    gL, gR  : Dirichlet 边界值, 标量或 t 的可调用 (非零时变允许)
    a_func  : 变系数句柄 a(x) (数组进数组出); None 表示 a ≡ 1
    source  : 源项 s(x, t) 可调用 (数组 x, 标量 t → 数组); None 表示无源
    theta   : 0 = FTCS, 0.5 = Crank–Nicolson, 1 = backward Euler
    face    : 'harmonic' | 'arithmetic' (面平均方式, 见 face_coefficients)
    load_time_policy : 'theta' (正确装配, 荷载按 θ 加权) | 'lagged'
              (TEST-ONLY 故障注入: 全部荷载取 t^n, 用于 E0 负对照;
               生产计算禁止使用)
    callback: callback(n, t, u) 每步(或每 callback_every 步)回调,
              n=0 为初值; E2 用它记录逐步能量

    返回 dict: u(终值), t, n_steps, dt, h, x, N, a_face, theta, face.

    截断误差 / 稳定性
    ----------------
    θ = 0   (FTCS): 全局 O(Δt) + O(h²); 常系数稳定条件
             r = κΔt/h² ≤ 1/(2 sin²(θ_max/2)), θ_max = Nπ/(N+1);
             变系数充分条件 Δt·(â_{i+1/2}+â_{i-1/2})/h² ≤ 1.
    θ = 1   (BE):  全局 O(Δt) + O(h²); 无条件稳定.
    θ = 0.5 (CN):  全局 O(Δt²) + O(h²); 无条件 ℓ₂ 稳定 (对称负半定 L),
             但大 r 无单调性 (最高模态 |G|→1).
    荷载 (边界+源) 与算子同步 θ 加权保证上述时间阶对非零时变边界成立.
    """
    if (t_final is None) == (n_steps is None):
        raise ValueError("t_final 与 n_steps 必须恰好给出一个")
    if face not in _VALID_FACE:
        raise ValueError("face must be one of %r" % (_VALID_FACE,))
    if load_time_policy not in _VALID_POLICY:
        raise ValueError("load_time_policy must be one of %r" % (_VALID_POLICY,))

    if n_steps is None:
        n_steps = max(1, int(round(t_final / dt)))
        dt = t_final / n_steps
    else:
        n_steps = int(n_steps)

    h, x = make_grid(N)
    gLf, gRf = _as_time_func(gL), _as_time_func(gR)
    if a_func is None:
        def a_func(xx):
            return np.ones_like(np.asarray(xx, dtype=float)) * 1.0
    af = face_coefficients(a_func, N, kind=face)
    if callable(u0):
        U = np.array(u0(x), dtype=float)
    else:
        U = np.array(u0, dtype=float, copy=True)
    if U.shape != (N,):
        raise ValueError("u0 长度必须等于 N (= %d)" % N)

    h2 = h * h
    up = af[1:N + 1]
    dn = af[0:N]
    V = np.zeros(N + 2)
    srcf = source

    def _matvec(U_):
        V[1:N + 1] = U_
        return (up * V[2:] - (up + dn) * V[1:N + 1] + dn * V[:-2]) / h2

    def _load(t):
        F = np.zeros(N)
        F[0] = af[0] * gLf(t) / h2
        F[-1] = af[N] * gRf(t) / h2
        if srcf is not None:
            F = F + np.asarray(srcf(x, t), dtype=float)
        return F

    if callback is not None:
        callback(0, 0.0, U)

    if theta == 0.0:
        # ---- FTCS 显式步进: u^{n+1} = u^n + Δt(L u^n + F(t^n)) ----
        const_load = (not callable(gL)) and (not callable(gR)) and (srcf is None)
        if const_load:
            Fc = np.zeros(N)
            Fc[0] = af[0] * float(gL) / h2
            Fc[-1] = af[N] * float(gR) / h2
            dtF = dt * Fc
            for n in range(n_steps):
                U = U + dt * _matvec(U) + dtF
                if callback is not None and (n + 1) % callback_every == 0:
                    callback(n + 1, (n + 1) * dt, U)
        else:
            for n in range(n_steps):
                t = n * dt
                U = U + dt * (_matvec(U) + _load(t))
                if callback is not None and (n + 1) % callback_every == 0:
                    callback(n + 1, (n + 1) * dt, U)
    else:
        # ---- θ 隐式族: (I - θΔtL) u^{n+1} = rhs, solve_banded 三对角 ----
        ab = assemble_banded(af, h, N, theta, dt)
        th_dt = theta * dt
        rest = (1.0 - theta) * dt
        for n in range(n_steps):
            t = n * dt
            tn1 = (n + 1) * dt
            LU = _matvec(U)
            F_n = _load(t)
            if load_time_policy == "theta":
                F_np1 = _load(tn1)
                rhs = U + rest * (LU + F_n) + th_dt * F_np1
            else:  # 'lagged': 故障注入 —— 全部荷载取 t^n
                rhs = U + rest * (LU + F_n) + th_dt * F_n
            U = solve_banded((1, 1), ab, rhs)
            if callback is not None and (n + 1) % callback_every == 0:
                callback(n + 1, tn1, U)

    return dict(u=U, t=n_steps * dt, n_steps=n_steps, dt=dt, h=h, x=x,
                N=N, a_face=af, theta=theta, face=face)


def ftcs(N, dt, u0, **kw):
    """FTCS 显式格式 (θ=0). 截断 O(Δt)+O(h²); 常系数稳定 r=κΔt/h²≤1/(2sin²(θ_max/2))."""
    kw["theta"] = 0.0
    return solve_ibvp(N, dt, u0, **kw)


def backward_euler(N, dt, u0, **kw):
    """backward Euler (θ=1). 截断 O(Δt)+O(h²); 无条件稳定, L-稳定 (强阻尼高模态)."""
    kw["theta"] = 1.0
    return solve_ibvp(N, dt, u0, **kw)


def crank_nicolson(N, dt, u0, **kw):
    """Crank–Nicolson (θ=1/2). 截断 O(Δt²)+O(h²); 无条件 ℓ₂ 稳定, 大 r 无单调性."""
    kw["theta"] = 0.5
    return solve_ibvp(N, dt, u0, **kw)


# ---------------------------------------------------------------------------
# 自检 (selftest): 被 e0_validation.py 调用并归档进 console; 也可直接运行.
# ---------------------------------------------------------------------------
def selftest():
    """框架自检: FTCS 手算对照 / θ 隐式族稠密矩阵对照 / 常系数谱恒等式 / 面平均退化."""
    ok = True

    # T1: FTCS 单步 vs 手写模板 (非零时变边界, 常系数)
    N, h = 8, 1.0 / 9
    x = h * np.arange(1, N + 1)
    gLf = lambda t: 0.3 + 0.7 * t
    gRf = lambda t: -0.2 + 0.5 * t
    u0f = lambda xx: np.sin(np.pi * xx) + 0.2 * xx
    dt = 0.01
    res = solve_ibvp(N, dt, u0f, n_steps=1, gL=gLf, gR=gRf, theta=0.0)
    V = np.zeros(N + 2)
    V[0], V[N + 1] = gLf(0.0), gRf(0.0)
    V[1:N + 1] = u0f(x)
    hand = V[1:N + 1] + dt * (V[2:] - 2.0 * V[1:N + 1] + V[:-2]) / (h * h)
    good = np.allclose(res["u"], hand, rtol=0, atol=1e-13)
    print("  T1 FTCS single step vs hand stencil .............. %s" % ("PASS" if good else "FAIL"))
    ok = ok and good

    # T2: θ 隐式族单步 vs 稠密线性解 (变系数 + 源 + 时变边界)
    avar = lambda xx: 1.0 + 0.5 * np.cos(2 * np.pi * xx)
    srcf = lambda xx, t: np.sin(3 * np.pi * xx) * (1.0 + t)
    for theta in (0.5, 1.0):
        res = solve_ibvp(N, dt, u0f, n_steps=1, gL=gLf, gR=gRf, theta=theta,
                         a_func=avar, source=srcf)
        af = res["a_face"]
        Ld = np.zeros((N, N))
        for r in range(N):
            Ld[r, r] = -(af[r + 1] + af[r]) / (h * h)
            if r + 1 < N:
                Ld[r, r + 1] = af[r + 1] / (h * h)
                Ld[r + 1, r] = af[r + 1] / (h * h)
        A = np.eye(N) - theta * dt * Ld
        U0 = u0f(x)
        b0 = np.zeros(N)
        b0[0] = af[0] * gLf(0.0) / (h * h)
        b0[-1] = af[N] * gRf(0.0) / (h * h)
        b1 = np.zeros(N)
        b1[0] = af[0] * gLf(dt) / (h * h)
        b1[-1] = af[N] * gRf(dt) / (h * h)
        Fn = b0 + srcf(x, 0.0)
        Fnp1 = b1 + srcf(x, dt)
        rhs = U0 + (1 - theta) * dt * (Ld @ U0 + Fn) + theta * dt * Fnp1
        dense = np.linalg.solve(A, rhs)
        good = np.allclose(res["u"], dense, rtol=0, atol=1e-13)
        print("  T2 theta=%.1f single step vs dense solve ........ %s" % (theta, "PASS" if good else "FAIL"))
        ok = ok and good

    # T3: 常系数谱恒等式: eig(L) 与 -4 sin^2(theta_j/2)/h^2 一致 (E2 的理论根基)
    N3, h3 = 12, 1.0 / 13
    af3 = np.ones(N3 + 1)
    Ld = np.zeros((N3, N3))
    for r in range(N3):
        Ld[r, r] = -(af3[r + 1] + af3[r]) / (h3 * h3)
        if r + 1 < N3:
            Ld[r, r + 1] = af3[r + 1] / (h3 * h3)
            Ld[r + 1, r] = af3[r + 1] / (h3 * h3)
    ev = np.sort(np.linalg.eigvalsh(Ld))
    j = np.arange(1, N3 + 1)
    lam_theory = -4.0 / (h3 * h3) * np.sin(j * np.pi / (2 * (N3 + 1))) ** 2
    good = np.allclose(ev, np.sort(lam_theory), rtol=0, atol=1e-9)
    print("  T3 eigen(L) == -4 sin^2(theta/2)/h^2 ............. %s" % ("PASS" if good else "FAIL"))
    ok = ok and good

    # T4: 面平均在常数系数下退化 (harmonic == arithmetic == a)
    afh = face_coefficients(lambda xx: np.full_like(xx, 2.5), 10, kind="harmonic")
    afa = face_coefficients(lambda xx: np.full_like(xx, 2.5), 10, kind="arithmetic")
    good = np.allclose(afh, 2.5) and np.allclose(afa, 2.5)
    print("  T4 face means reduce to constant a ............... %s" % ("PASS" if good else "FAIL"))
    ok = ok and good

    # T5: lagged 荷载确实改变 CN 结果 (故障注入生效)
    r1 = solve_ibvp(N, dt, u0f, n_steps=3, gL=gLf, gR=gRf, theta=0.5,
                    a_func=avar, source=srcf)
    r2 = solve_ibvp(N, dt, u0f, n_steps=3, gL=gLf, gR=gRf, theta=0.5,
                    a_func=avar, source=srcf, load_time_policy="lagged")
    good = not np.allclose(r1["u"], r2["u"], atol=1e-12)
    print("  T5 lagged-load injection changes solution ........ %s" % ("PASS" if good else "FAIL"))
    ok = ok and good

    return ok


if __name__ == "__main__":
    print("solvers.py selftest")
    print("PASS" if selftest() else "FAIL")
