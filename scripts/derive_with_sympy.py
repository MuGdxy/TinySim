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


def rot(u: sp.Matrix, th) -> sp.Matrix:
    """Rodrigues rotation matrix around unit axis u by angle th."""
    K = skew(u)
    return sp.eye(3) + sp.sin(th) * K + (1 - sp.cos(th)) * K * K


def derive_prismatic_revolute():
    print("\n" + "=" * 72)
    print("3. Articulated Body (MuJoCo Style): SymPy per single joint + programmatic composition")
    print("=" * 72)

    # 1) SymPy verifies single-joint derivatives for ARBITRARY 3D unit axes u1, u2
    s, theta = sp.symbols("s theta", real=True)
    X = sp.Matrix(sp.symbols("X_x X_y X_z", real=True))
    u1 = sp.Matrix(sp.symbols("u_{1x} u_{1y} u_{1z}", real=True))
    u2 = sp.Matrix(sp.symbols("u_{2x} u_{2y} u_{2z}", real=True))

    J_pris_1 = (s * u1 + X).diff(s)
    assert J_pris_1 == u1

    x_rev_1 = rot(u2, theta) * X
    rev_err = sp.simplify((x_rev_1.diff(theta) - u2.cross(x_rev_1)).applyfunc(
        lambda e: sp.rem(sp.expand(e), u2.dot(u2) - 1, u2[0])
    ))
    assert rev_err == sp.zeros(3, 1), f"Arbitrary-axis rev mismatch: {rev_err}"

    # 2) Multi-joint composition is pure program logic (no whole-body symbolic diff!)
    m1, m2, L = sp.symbols("m_1 m_2 L", positive=True)
    ex, ez = sp.Matrix([1, 0, 0]), sp.Matrix([0, 0, 1])
    chain = [
        {"type": "pris", "q": s,     "u": ex, "m": m1, "X": sp.Matrix([0, 0, 0])},
        {"type": "rev",  "q": theta, "u": ez, "m": m2, "X": sp.Matrix([0, -L, 0])},
    ]

    R, p = sp.eye(3), sp.zeros(3, 1)
    joints, x_w = [], []
    for j in chain:
        o_w, u_w = p, R * j["u"]
        if j["type"] == "pris":
            p = p + j["q"] * u_w
        elif j["type"] == "rev":
            R = R * rot(j["u"], j["q"])
        joints.append((j["type"], o_w, u_w))
        x_w.append(sp.simplify(p + R * j["X"]))

    n = len(chain)
    M = sp.zeros(n, n)
    J_all = []
    for k, j in enumerate(chain):
        Jk = sp.zeros(3, n)
        for a in range(k + 1):
            jtype, o_w, u_w = joints[a]
            Jk[:, a] = u_w if jtype == "pris" else u_w.cross(x_w[k] - o_w)
        Jk = sp.simplify(Jk)
        J_all.append(Jk)
        M += sp.simplify(j["m"] * Jk.T * Jk)
    M = sp.simplify(M)

    # Cross-check programmatic J^(2) against direct differentiation just to assert exact equivalence
    assert sp.simplify(J_all[1] - x_w[1].jacobian(sp.Matrix([s, theta]))) == sp.zeros(3, 2)

    outputs = [
        ("J_pris (single joint)", J_pris_1),
        ("d(R_z X)/dtheta - e_z x (R_z X)", rev_err),
        ("J^(2) (programmatic)", J_all[1]),
        ("M(s, theta) (programmatic)", M),
    ]
    for name, expr in outputs:
        print(f"\n[{name}]")
        sp.pprint(expr)
    return outputs


def derive_tree_hessian_rules():
    print("\n" + "=" * 72)
    print("4. Articulated Body (Discrete Optimization): Tree H_geo rules (Rev-Rev & Rev-Pris)")
    print("=" * 72)

    qa, qb = sp.symbols("q_a q_b", real=True)
    t = sp.Matrix(sp.symbols("t_x t_y t_z", real=True))
    X = sp.Matrix(sp.symbols("X_x X_y X_z", real=True))
    g = sp.Matrix(sp.symbols("g_x g_y g_z", real=True))
    ey, ez = sp.Matrix([0, 1, 0]), sp.Matrix([0, 0, 1])

    Ra, Rb = rot(ey, qa), rot(ez, qb)
    ob, ua, ub = Ra * t, ey, Ra * ez

    # Rev-Rev
    x_rr = ob + Ra * Rb * X
    rb = x_rr - ob
    H_rr_exact = sp.hessian((g.T * x_rr)[0], [qa, qb])
    G = lambda r: r * g.T - (g.dot(r)) * sp.eye(3)
    H_rr_rule = sp.Matrix([
        [(ua.T * G(x_rr) * ua)[0], (ua.T * G(rb) * ub)[0]],
        [(ua.T * G(rb) * ub)[0],   (ub.T * G(rb) * ub)[0]],
    ])
    diff_rr = sp.simplify(H_rr_exact - H_rr_rule)
    assert diff_rr == sp.zeros(2, 2), f"Rev-Rev mismatch: {diff_rr}"

    # Rev-Pris
    x_rp = ob + qb * ub + Ra * X
    H_rp_exact = sp.diff((g.T * x_rp)[0], qa, qb)
    H_rp_rule = ua.cross(ub).dot(g)
    diff_rp = sp.simplify(H_rp_exact - H_rp_rule)
    assert diff_rp == 0, f"Rev-Pris mismatch: {diff_rp}"

    for name, expr in [("H_geo(rev-rev) - rule", diff_rr), ("H_geo(rev-pris)_ab - rule", diff_rp)]:
        print(f"\n[{name}]")
        sp.pprint(expr)


if __name__ == "__main__":
    derive_single_rigid_body_continuous()
    derive_single_rigid_body_hessian()
    derive_prismatic_revolute()
    derive_tree_hessian_rules()
    print("\nAll SymPy symbolic assertions passed!")
