"""
TinySim — Step 01: SymPy Automatic Derivation Companion Script

Demonstrates the Agent-era division of labor:
  - Human writes ONLY the encoding q (with local SO(3) retraction) and forward map x(q; X).
  - SymPy automatically derives J, J_dot * q_dot, M(q), omega x (I_w * omega),
    discrete optimization gradient, and exact Projected Newton geometric Hessian H_geo.

Run locally:
    python scripts/derive_with_sympy.py
"""

import sympy as sp


def skew(v: sp.Matrix) -> sp.Matrix:
    """3x3 skew-symmetric matrix [v]_x such that [v]_x r = v x r."""
    return sp.Matrix([
        [0, -v[2], v[1]],
        [v[2], 0, -v[0]],
        [-v[1], v[0], 0],
    ])


def derive_single_rigid_body_continuous():
    print("=" * 72)
    print("1. Single Rigid Body (Continuous-Time): x(dq; X) -> J, Jdot*qdot, M, omega x (I_w omega)")
    print("=" * 72)

    m = sp.symbols("m", positive=True)
    r = sp.Matrix(sp.symbols("r_x r_y r_z", real=True))
    dp = sp.Matrix(sp.symbols("dp_x dp_y dp_z", real=True))
    dth = sp.Matrix(sp.symbols("dth_x dth_y dth_z", real=True))
    w = sp.Matrix(sp.symbols("w_x w_y w_z", real=True))
    dq = sp.Matrix.vstack(dp, dth)
    zero = {s: 0 for s in dq}

    # Human input: rigid-body forward map under local SO(3) update R(dth) = exp([dth]_x) R
    # (expanded to 2nd order in dth, which is exact for 1st and 2nd derivatives at dth = 0)
    S = skew(dth)
    x_pert = dp + (sp.eye(3) + S + sp.Rational(1, 2) * S * S) * r

    # 1) 1st-order Jacobian J = dx / dq at dq = 0
    J = sp.simplify(x_pert.jacobian(dq).subs(zero))

    # 2) 2nd-order curvature term Jdot * qdot via time derivative along r_dot = w x r
    #    Equivalently: directional derivative of J * qdot with respect to r along r_dot = w x r
    r_dot = w.cross(r)
    qdot = sp.Matrix.vstack(sp.Matrix(sp.symbols("v_x v_y v_z", real=True)), w)
    x_dot = J * qdot
    Jdot_qdot = sp.simplify(x_dot.jacobian(r) * r_dot)

    # 3) Mass matrix block J^T (m I_3) J for a single particle at r
    M_particle = sp.simplify(m * J.T * J)
    I_w = sp.simplify(M_particle[3:, 3:])

    # 4) Nonlinear term J^T (m Jdot*qdot) vs [0; w x (I_w w)]
    rhs_rot = sp.simplify(m * J[:, 3:].T * Jdot_qdot)
    gyro = sp.simplify(w.cross(I_w * w))
    diff_gyro = sp.simplify(rhs_rot - gyro)
    assert diff_gyro == sp.zeros(3, 1), f"Mismatch: {diff_gyro}"

    # Verify Jdot_qdot == w x (w x r)
    assert sp.simplify(Jdot_qdot - w.cross(w.cross(r))) == sp.zeros(3, 1)

    outputs = [
        ("J(q; X)", J),
        ("Jdot * qdot", Jdot_qdot),
        ("I_w (single particle)", I_w),
        ("J_rot^T (m Jdot*qdot) - w x (I_w w)", diff_gyro),
    ]
    for name, expr in outputs:
        print(f"\n[{name}]")
        sp.pprint(expr)
    return outputs


def derive_single_rigid_body_hessian():
    print("\n" + "=" * 72)
    print("2. Single Rigid Body (Discrete Optimization): E(dq) -> grad, H_GN, exact H_geo")
    print("=" * 72)

    r = sp.Matrix(sp.symbols("r_x r_y r_z", real=True))
    g = sp.Matrix(sp.symbols("g_x g_y g_z", real=True))
    dth = sp.Matrix(sp.symbols("dth_x dth_y dth_z", real=True))
    zero = {s: 0 for s in dth}

    # Local 2nd-order SO(3) retraction r(dth) = exp([dth]_x) r
    S = skew(dth)
    r_pert = (sp.eye(3) + S + sp.Rational(1, 2) * S * S) * r

    # Any objective E(x) has local Taylor expansion E(x0 + dx) = const + g^T dx + 1/2 dx^T K_x dx.
    # The geometric stiffness H_geo comes purely from the 2nd derivative of g^T r(dth) at dth = 0!
    linear_part = (g.T * r_pert)[0]
    grad_rot = sp.simplify(sp.Matrix([linear_part]).jacobian(dth).T.subs(zero))
    H_geo_rot = sp.simplify(sp.hessian(linear_part, dth).subs(zero))

    # Compare against the closed-form formula: (g r^T + r g^T)/2 - (g . r) I_3
    H_geo_formula = sp.simplify(
        sp.Rational(1, 2) * (g * r.T + r * g.T) - (g.dot(r)) * sp.eye(3)
    )
    assert sp.simplify(H_geo_rot - H_geo_formula) == sp.zeros(3, 3)

    # Also verify exact equality with full BDF2 quadratic energy E = (k/2) ||r(dth) - r_tilde||^2
    k = sp.symbols("k", positive=True)
    r_tilde = sp.Matrix(sp.symbols("rt_x rt_y rt_z", real=True))
    E = sp.Rational(1, 2) * k * (r_pert - r_tilde).dot(r_pert - r_tilde)
    H_total = sp.simplify(sp.hessian(E, dth).subs(zero))
    J_rot = sp.simplify(r_pert.jacobian(dth).subs(zero))
    H_gn = sp.simplify(k * J_rot.T * J_rot)
    g_bdf = k * (r - r_tilde)
    H_geo_check = H_geo_formula.subs({g[i]: g_bdf[i] for i in range(3)})
    assert sp.simplify(H_total - (H_gn + H_geo_check)) == sp.zeros(3, 3)

    outputs = [
        ("grad_rot (r x g)", grad_rot),
        ("H_geo^rot (from sp.hessian)", H_geo_rot),
        ("H_total - (H_GN + H_geo)", sp.simplify(H_total - (H_gn + H_geo_check))),
    ]
    for name, expr in outputs:
        print(f"\n[{name}]")
        sp.pprint(expr)
    return outputs


def derive_prismatic_revolute():
    print("\n" + "=" * 72)
    print("3. Articulated Body (Prismatic + Revolute): 2-line x(q) -> J, tau, M(s, theta), Jdot*qdot")
    print("=" * 72)

    t = sp.symbols("t", real=True)
    s, theta = sp.symbols("s theta", real=True)
    sd, thd = sp.symbols("sd thd", real=True)
    m1, m2, L = sp.symbols("m_1 m_2 L", positive=True)
    fx1, fy1, fx2, fy2 = sp.symbols("f_1x f_1y f_2x f_2y", real=True)

    q = sp.Matrix([s, theta])
    qdot = sp.Matrix([sd, thd])

    # Human input: ONLY the 2-line forward map (slider along X + pendulum rotating around Z)
    x1 = sp.Matrix([s, 0, 0])
    x2 = sp.Matrix([s + L * sp.sin(theta), -L * sp.cos(theta), 0])

    # Everything below is 100% automatic differentiation:
    J1 = x1.jacobian(q)
    J2 = x2.jacobian(q)

    # Pullback of Euclidean forces
    f1 = sp.Matrix([fx1, fy1, 0])
    f2 = sp.Matrix([fx2, fy2, 0])
    tau = sp.simplify(J1.T * f1 + J2.T * f2)

    # Coupled mass matrix M(q) = J1^T (m1 I) J1 + J2^T (m2 I) J2
    M = sp.simplify(m1 * J1.T * J1 + m2 * J2.T * J2)

    # 2nd-order curvature term Jdot * qdot for link 2
    J2_dot_qdot = sp.simplify((J2 * qdot).jacobian(q) * qdot)

    # Projection of curvature term onto parameter space: J2^T (m2 J2dot*qdot)
    c_proj = sp.simplify(m2 * J2.T * J2_dot_qdot)

    outputs = [
        ("J^(1)", J1),
        ("J^(2)", J2),
        ("tau = J^T f", tau),
        ("M(s, theta)", M),
        ("Jdot^(2) * qdot", J2_dot_qdot),
        ("J^T W (Jdot * qdot)", c_proj),
    ]
    for name, expr in outputs:
        print(f"\n[{name}]")
        sp.pprint(expr)
    return outputs


if __name__ == "__main__":
    derive_single_rigid_body_continuous()
    derive_single_rigid_body_hessian()
    derive_prismatic_revolute()
    print("\nAll SymPy symbolic assertions passed!")
