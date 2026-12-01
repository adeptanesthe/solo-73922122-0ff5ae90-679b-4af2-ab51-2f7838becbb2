"""估值证明的生成与独立验算（纯函数模块，不依赖 Flask / SQLite）。

证明思想（LP 对偶 / Farkas 引理）：可行贴现曲线满足约束 a_i·d <= b_i。
以上界 U 为例，若能给出非负有理数权重 w_i 使

    sum_i w_i·a_i = p（组合现金流向量）  且  sum_i w_i·b_i = U，

则对任意可行曲线 d 都有 p·d = sum_i w_i·(a_i·d) <= sum_i w_i·b_i = U，
即 U 是组合现值的上界；再附一条达到 U 的可行曲线，上下界即被完整证明，
复核方只需做精确有理数算术，无需重新求极值。下界同理（合成 -p·d <= -L）。

证明 JSON 结构（build_proof 生成）：
    kind / version      证明格式标识
    batch_id            实际估值所用的报价批号
    batch_created_at    批次生效时间（仅供展示）
    bonds               估值所用的债券明细（name/cfs/bid/ask）
    flows               组合逐年净现金流（整数分）
    lower / upper       每端含：
        value_exact     界值精确分数 "分子/分母"（单位：分）
        curve_exact     达到该值的贴现曲线（4 个精确分数）
        weights         非负权重列表 [{constraint, label, weight}]，
                        constraint 为约束下标（顺序见 constraint_labels），
                        label 仅供阅读，验算时以库中重建的约束为准。
"""

from fractions import Fraction

from lp import N_YEARS, build_constraints, pv_bounds_certified

KIND = "bond-pv-proof"
VERSION = 1

MAX_WEIGHTS = 64      # 权重条数健全性上限（数学上至多 4 个正权重）
MAX_FR_STR = 500      # 分数字符串长度上限，防止畸形输入拖慢解析

SHAPE_LABELS = (
    "曲线形状 d1<=1",
    "曲线形状 d2<=d1",
    "曲线形状 d3<=d2",
    "曲线形状 d4<=d3",
    "曲线形状 d4>=0",
)


def constraint_labels(bonds):
    """与 lp.build_constraints 完全同序的约束标签（仅供人阅读）。"""
    labels = list(SHAPE_LABELS)
    for i, b in enumerate(bonds, 1):
        labels.append(f"债券{i}「{b['name']}」卖价 C·d<=ask={b['ask']}")
        labels.append(f"债券{i}「{b['name']}」买价 C·d>=bid={b['bid']}")
    return labels


def same_bonds(x, y):
    """两份债券明细是否完全一致（名称、现金流、买卖价逐项相等）。"""
    def key(bonds):
        return [(b["name"], list(b["cfs"]), b["bid"], b["ask"]) for b in bonds]
    return key(x) == key(y)


def _fr_str(fr):
    return f"{fr.numerator}/{fr.denominator}"


def _parse_fr(x, what):
    """把 "分子/分母"（或整数字符串/整数）解析为 Fraction；非法抛 ValueError。"""
    if isinstance(x, int) and not isinstance(x, bool):
        return Fraction(x)
    if isinstance(x, str) and 0 < len(x) <= MAX_FR_STR:
        try:
            return Fraction(x.strip())
        except (ValueError, ZeroDivisionError):
            pass
    raise ValueError(f"{what} 须为分数字符串（如 \"3/2\"）")


def _end_json(value, curve, weights, labels):
    return {
        "value_exact": _fr_str(value),
        "curve_exact": [_fr_str(d) for d in curve],
        "weights": [
            {"constraint": i, "label": labels[i], "weight": _fr_str(w)}
            for i, w in sorted(weights.items())
        ],
    }


def build_proof(batch_id, created_at, bonds, flows):
    """对一批报价和组合现金流生成估值证明。

    bonds: [{"name","cfs","bid","ask"}]；flows: 4 个整数分。
    返回 (proof, (lo_v, lo_c), (hi_v, hi_c))；无可行曲线时返回 None。
    proof 只含 JSON 可序列化类型，可直接发给复核员。
    """
    res = pv_bounds_certified([(b["cfs"], b["bid"], b["ask"]) for b in bonds], flows)
    if res is None:
        return None
    (lo_v, lo_c, lo_w), (hi_v, hi_c, hi_w) = res
    labels = constraint_labels(bonds)
    proof = {
        "kind": KIND,
        "version": VERSION,
        "batch_id": batch_id,
        "batch_created_at": created_at,
        "bonds": [
            {"name": b["name"], "cfs": list(b["cfs"]), "bid": b["bid"], "ask": b["ask"]}
            for b in bonds
        ],
        "flows": [int(f) for f in flows],
        "lower": _end_json(lo_v, lo_c, lo_w, labels),
        "upper": _end_json(hi_v, hi_c, hi_w, labels),
    }
    return proof, (lo_v, lo_c), (hi_v, hi_c)


def _verify_end(cons, flows, end, sign, tag):
    """验算一端。通过返回 None；结构非法抛 ValueError；算术不符返回错误串。

    sign=+1（上界）：权重须合成 sum w_i·a_i = p、sum w_i·b_i = V；
    sign=-1（下界）：权重须合成 sum w_i·a_i = -p、sum w_i·b_i = -V。
    """
    if not isinstance(end, dict):
        raise ValueError(f"{tag}端须为对象")
    value = _parse_fr(end.get("value_exact"), f"{tag} value_exact")
    raw_curve = end.get("curve_exact")
    if not isinstance(raw_curve, list) or len(raw_curve) != N_YEARS:
        raise ValueError(f"{tag} curve_exact 须为 {N_YEARS} 个分数")
    curve = [_parse_fr(x, f"{tag}曲线第{k+1}个分量") for k, x in enumerate(raw_curve)]
    raw_weights = end.get("weights")
    if not isinstance(raw_weights, list) or len(raw_weights) > MAX_WEIGHTS:
        raise ValueError(f"{tag} weights 须为不超过 {MAX_WEIGHTS} 条的数组")

    p = [Fraction(f) for f in flows]

    # 1) 曲线逐条满足全部报价与贴现约束（精确算术）
    for j, (a, b) in enumerate(cons):
        if sum(ai * di for ai, di in zip(a, curve)) > b:
            return f"{tag}曲线违反约束 #{j}，不是可行贴现曲线"
    # 2) 曲线现值恰为声明界值（界值可达到）
    if sum(pi * di for pi, di in zip(p, curve)) != value:
        return f"{tag}曲线现值不等于声明界值"
    # 3) 非负权重把约束合成为界值不等式（界值不可逾越）
    acc_a = [Fraction(0)] * N_YEARS
    acc_b = Fraction(0)
    for k, w in enumerate(raw_weights, 1):
        if not isinstance(w, dict):
            raise ValueError(f"{tag}第 {k} 个权重须为对象")
        idx = w.get("constraint")
        if not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx < len(cons):
            raise ValueError(f"{tag}第 {k} 个权重的约束下标越界")
        wv = _parse_fr(w.get("weight"), f"{tag}第 {k} 个权重")
        if wv < 0:
            return f"{tag}第 {k} 个权重为负，不满足非负要求"
        a, b = cons[idx]
        acc_a = [x + wv * ai for x, ai in zip(acc_a, a)]
        acc_b += wv * b
    if acc_a != [sign * pi for pi in p]:
        return f"{tag}权重加总不等于目标现金流向量，无法合成界值不等式"
    if acc_b != sign * value:
        return f"{tag}权重加总的右端不等于界值，无法合成界值不等式"
    return None


def verify_bounds(bonds, flows, lower, upper):
    """用库中原批债券明细独立验算证明的两端（纯精确算术，不求极值）。

    bonds: [(cfs, bid, ask), ...]（以 SQLite 原批为准）；flows: 4 个整数分。
    全部通过返回 None；结构非法抛 ValueError；算术不符返回中文错误串。
    """
    cons = build_constraints(bonds)
    for tag, end, sign in (("下界", lower, -1), ("上界", upper, +1)):
        err = _verify_end(cons, flows, end, sign, tag)
        if err is not None:
            return err
    return None
