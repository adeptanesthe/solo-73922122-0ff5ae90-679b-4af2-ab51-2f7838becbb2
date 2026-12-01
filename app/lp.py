"""可行贴现曲线上的精确线性规划（顶点枚举法）。

模型：贴现因子 d = (d1, d2, d3, d4)，满足
  * 0 <= d4 <= d3 <= d2 <= d1 <= 1   （0~1 之间、随期限不增）
  * 对每只债券 b： bid_b <= C_b · d <= ask_b   （金额单位：整数分）

组合现值 = p · d（p 为逐年净现金流，整数分，可正可负）。
由于可行域是 [0,1]^4 内的有界多面体，非空时必有顶点；
枚举全部顶点取目标最小/最大即得精确上下界。

所有金额都是整数分，贴现因子为有理数，全程用 fractions.Fraction
精确运算，不存在浮点误差。
"""

from fractions import Fraction
from itertools import combinations

N_YEARS = 4


def _solve_square(A, b):
    """解 n×n 线性方程组 A x = b（Fraction 精确高斯消元）。

    返回解的列表；系数矩阵奇异时返回 None。
    """
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if M[r][col] != 0), None)
        if piv is None:
            return None
        M[col], M[piv] = M[piv], M[col]
        inv = 1 / M[col][col]
        M[col] = [v * inv for v in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [a - f * c for a, c in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]


def build_constraints(bonds):
    """把债券报价转成不等式组。

    bonds: 可迭代的 (cfs, bid, ask)，cfs 为 4 个整数分现金流。
    返回 [(coeffs, rhs), ...]，含义为 coeffs · d <= rhs。
    """
    F = Fraction
    cons = [
        ((F(1), F(0), F(0), F(0)), F(1)),    # d1 <= 1
        ((F(-1), F(1), F(0), F(0)), F(0)),   # d2 <= d1
        ((F(0), F(-1), F(1), F(0)), F(0)),   # d3 <= d2
        ((F(0), F(0), F(-1), F(1)), F(0)),   # d4 <= d3
        ((F(0), F(0), F(0), F(-1)), F(0)),   # d4 >= 0
    ]
    for cfs, bid, ask in bonds:
        a = tuple(F(c) for c in cfs)
        cons.append((a, F(ask)))                       #  C·d <= ask
        cons.append((tuple(-x for x in a), F(-bid)))   # -C·d <= -bid
    return cons


def vertices(cons, n=N_YEARS):
    """枚举多面体 {x : a·x <= b} 的全部可行顶点。"""
    found = {}
    for combo in combinations(cons, n):
        A = [c[0] for c in combo]
        b = [c[1] for c in combo]
        x = _solve_square(A, b)
        if x is None:
            continue
        if all(sum(ai * xi for ai, xi in zip(a, x)) <= bb for a, bb in cons):
            found.setdefault(tuple(x), x)
    return list(found.values())


def feasible(bonds):
    """是否存在满足全部报价区间的可行贴现曲线。"""
    return bool(vertices(build_constraints(bonds)))


def _certificate(cons, target, d_star, n=N_YEARS):
    """最优顶点处的非负对偶权重（Farkas 证书）。

    在 d_star 处取等的约束中找 w_i >= 0 使 sum w_i a_i = target；
    于是对任意可行 d 有 target·d = sum w_i (a_i·d) <= sum w_i b_i，
    即把原有报价与贴现约束合成为目标方向的界值不等式。

    返回 {约束下标: Fraction 权重}（只保留正权重，至多 n 个）；
    target 为零向量时返回空 dict（零组合任何可行曲线都最优）。
    由 LP 最优性的 KKT 条件这样的权重必然存在（Carathéodory：
    n 维空间里至多 n 个取等约束即可表出 target，其余补零），
    找不到只能说明内部错误。
    """
    if all(t == 0 for t in target):
        return {}
    tight = [
        i for i, (a, b) in enumerate(cons)
        if sum(ai * di for ai, di in zip(a, d_star)) == b
    ]
    # 多条约束同时取等（退化顶点）时 tight 多于 n 条，逐组试探即可。
    for combo in combinations(tight, n):
        A_T = [list(col) for col in zip(*(cons[i][0] for i in combo))]
        w = _solve_square(A_T, list(target))
        if w is not None and all(x >= 0 for x in w):
            return {i: x for i, x in zip(combo, w) if x > 0}
    raise AssertionError("最优顶点处未找到非负权重组合（内部错误）")


def pv_bounds_certified(bonds, portfolio):
    """精确上下界 + 达到曲线 + 非负对偶权重，一次顶点枚举全部算好。

    返回 ((lo_v, lo_c, lo_w), (hi_v, hi_c, hi_w))；无可行曲线时返回 None。
      lo_w: 非负权重，把约束合成为 -p·d <= -lo_v（即 p·d >= lo_v）
      hi_w: 非负权重，把约束合成为  p·d <=  hi_v
    权重下标对应 build_constraints(bonds) 的约束顺序。
    """
    cons = build_constraints(bonds)
    verts = vertices(cons)
    if not verts:
        return None
    p = [Fraction(v) for v in portfolio]
    scored = [(sum(pi * di for pi, di in zip(p, v)), v) for v in verts]
    lo_v, lo_c = min(scored, key=lambda t: t[0])
    hi_v, hi_c = max(scored, key=lambda t: t[0])
    lo_w = _certificate(cons, [-pi for pi in p], lo_c)
    hi_w = _certificate(cons, p, hi_c)
    return (lo_v, lo_c, lo_w), (hi_v, hi_c, hi_w)


def pv_bounds(bonds, portfolio):
    """组合现值的精确上下界。

    返回 ((下界值, 达到下界的曲线), (上界值, 达到上界的曲线))；
    无可行曲线时返回 None。值与曲线分量均为 Fraction（单位：分）。
    """
    res = pv_bounds_certified(bonds, portfolio)
    if res is None:
        return None
    (lo_v, lo_c, _), (hi_v, hi_c, _) = res
    return (lo_v, lo_c), (hi_v, hi_c)
