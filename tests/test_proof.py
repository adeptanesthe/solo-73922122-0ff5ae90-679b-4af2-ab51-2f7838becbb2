"""估值证明（对偶权重证书）的单元测试。

覆盖：样例出单并验算、多条约束同时取等（退化顶点）、上下界重合、
零组合空证书、随机组合、以及篡改值/曲线/权重后的拒绝。
"""

import copy
import random
from fractions import Fraction

from lp import build_constraints
from proof import (
    KIND,
    VERSION,
    build_proof,
    constraint_labels,
    same_bonds,
    verify_bounds,
)


def make_bonds(specs):
    return [
        {"name": f"b{i}", "cfs": list(cfs), "bid": bid, "ask": ask}
        for i, (cfs, bid, ask) in enumerate(specs, 1)
    ]


SAMPLE = make_bonds([
    ([10000, 0, 0, 0], 9720, 9880),
    ([200, 10200, 0, 0], 9800, 9980),
    ([300, 300, 10300, 0], 9850, 10050),
    ([500, 500, 10500, 0], 10400, 10650),
    ([400, 400, 400, 10400], 9980, 10180),
    ([0, 0, 0, 10000], 8450, 8750),
])

FLOWS = [10000, -5000, 2000, 8000]


def triples(bonds):
    return [(b["cfs"], b["bid"], b["ask"]) for b in bonds]


def tight_count(curve, bonds):
    """曲线处取等的约束条数（>4 即多条约束同时取等的退化顶点）。"""
    cons = build_constraints(triples(bonds))
    return sum(
        1 for a, b in cons
        if sum(ai * di for ai, di in zip(a, curve)) == b
    )


def check_weights_combine(bonds, flows, end, sign):
    """独立复核：非负权重精确合成 ±现金流 与 ±界值。"""
    cons = build_constraints(triples(bonds))
    acc_a = [Fraction(0)] * 4
    acc_b = Fraction(0)
    for w in end["weights"]:
        wv = Fraction(w["weight"])
        assert wv > 0
        a, b = cons[w["constraint"]]
        acc_a = [x + wv * ai for x, ai in zip(acc_a, a)]
        acc_b += wv * b
    assert acc_a == [sign * Fraction(f) for f in flows]
    assert acc_b == sign * Fraction(end["value_exact"])


def test_proof_structure_and_verify_sample():
    proof, (lo_v, lo_c), (hi_v, hi_c) = build_proof(1, "2026-12-01T00:00:00+00:00", SAMPLE, FLOWS)
    assert proof["kind"] == KIND and proof["version"] == VERSION
    assert proof["batch_id"] == 1 and proof["flows"] == FLOWS
    assert proof["bonds"] == SAMPLE
    n_cons = len(build_constraints(triples(SAMPLE)))
    assert len(constraint_labels(SAMPLE)) == n_cons
    for end in (proof["lower"], proof["upper"]):
        assert 1 <= len(end["weights"]) <= 4  # 对偶基：至多 4 个正权重
        for w in end["weights"]:
            assert 0 <= w["constraint"] < n_cons
            assert w["label"]
    assert verify_bounds(triples(SAMPLE), FLOWS, proof["lower"], proof["upper"]) is None
    check_weights_combine(SAMPLE, FLOWS, proof["lower"], -1)
    check_weights_combine(SAMPLE, FLOWS, proof["upper"], +1)


def test_degenerate_vertex_many_tight_constraints():
    # d1+d2 与 d3+d4 被等式报价钉死：最优顶点处同时取等的约束多于 4 条
    bonds = make_bonds([
        ([10000, 10000, 0, 0], 17000, 17000),
        ([0, 0, 10000, 10000], 13000, 13000),
        ([0, 0, 0, 10000], 5000, 7000),
    ])
    flows = [10000, 0, 0, 0]
    proof, (lo_v, lo_c), (hi_v, hi_c) = build_proof(1, "t", bonds, flows)
    assert tight_count(lo_c, bonds) > 4
    assert tight_count(hi_c, bonds) > 4
    assert lo_v == Fraction(8500) and hi_v == Fraction(10000)
    assert verify_bounds(triples(bonds), flows, proof["lower"], proof["upper"]) is None
    check_weights_combine(bonds, flows, proof["lower"], -1)
    check_weights_combine(bonds, flows, proof["upper"], +1)


def test_coincident_bounds_single_feasible_curve():
    # 四只等式零息债把曲线钉成唯一点：任意组合的上下界重合也能出单
    bonds = make_bonds([
        ([10000, 0, 0, 0], 9000, 9000),
        ([0, 10000, 0, 0], 8000, 8000),
        ([0, 0, 10000, 0], 7000, 7000),
        ([0, 0, 0, 10000], 6000, 6000),
    ])
    proof, (lo_v, _), (hi_v, _) = build_proof(3, "t", bonds, FLOWS)
    expect = (
        10000 * Fraction(9, 10) - 5000 * Fraction(8, 10)
        + 2000 * Fraction(7, 10) + 8000 * Fraction(6, 10)
    )
    assert lo_v == hi_v == expect == 11200
    assert verify_bounds(triples(bonds), FLOWS, proof["lower"], proof["upper"]) is None
    check_weights_combine(bonds, FLOWS, proof["lower"], -1)
    check_weights_combine(bonds, FLOWS, proof["upper"], +1)


def test_zero_portfolio_empty_weights():
    proof, (lo_v, _), (hi_v, _) = build_proof(1, "t", SAMPLE, [0, 0, 0, 0])
    assert lo_v == hi_v == 0
    assert proof["lower"]["weights"] == [] and proof["upper"]["weights"] == []
    assert verify_bounds(triples(SAMPLE), [0, 0, 0, 0],
                         proof["lower"], proof["upper"]) is None


def test_random_portfolios_verify():
    rng = random.Random(42)
    for _ in range(10):
        flows = [rng.randint(-20000, 20000) for _ in range(4)]
        proof, _, _ = build_proof(1, "t", SAMPLE, flows)
        assert verify_bounds(triples(SAMPLE), flows,
                             proof["lower"], proof["upper"]) is None


def tampered(proof, fn):
    p = copy.deepcopy(proof)
    fn(p)
    return p


def test_tampered_value_rejected():
    proof, _, _ = build_proof(1, "t", SAMPLE, FLOWS)
    bad = tampered(proof, lambda p: p["upper"].__setitem__(
        "value_exact", str(Fraction(p["upper"]["value_exact"]) + 1)))
    err = verify_bounds(triples(SAMPLE), FLOWS, bad["lower"], bad["upper"])
    assert err is not None and "上界" in err


def test_tampered_curve_rejected():
    proof, _, _ = build_proof(1, "t", SAMPLE, FLOWS)
    bad = tampered(proof, lambda p: p["upper"].__setitem__(
        "curve_exact", ["1/1", "1/1", "1/1", "1/1"]))
    err = verify_bounds(triples(SAMPLE), FLOWS, bad["lower"], bad["upper"])
    assert err is not None and "上界" in err


def test_tampered_weight_rejected():
    proof, _, _ = build_proof(1, "t", SAMPLE, FLOWS)
    def double_first(p):
        w = p["lower"]["weights"][0]
        w["weight"] = str(Fraction(w["weight"]) * 2)
    bad = tampered(proof, double_first)
    err = verify_bounds(triples(SAMPLE), FLOWS, bad["lower"], bad["upper"])
    assert err is not None and "下界" in err


def test_negative_weight_rejected():
    proof, _, _ = build_proof(1, "t", SAMPLE, FLOWS)
    bad = tampered(proof, lambda p: p["upper"]["weights"].append(
        {"constraint": 0, "label": "伪造", "weight": "-1/2"}))
    err = verify_bounds(triples(SAMPLE), FLOWS, bad["lower"], bad["upper"])
    assert err is not None and "非负" in err


def test_wrong_flows_rejected():
    # 证明里的组合现金流被改动后，曲线现值与权重合成都对不上
    proof, _, _ = build_proof(1, "t", SAMPLE, FLOWS)
    other = [f + 1 for f in FLOWS]
    err = verify_bounds(triples(SAMPLE), other, proof["lower"], proof["upper"])
    assert err is not None


def test_same_bonds_comparison():
    assert same_bonds(SAMPLE, [dict(b) for b in SAMPLE])
    assert not same_bonds(SAMPLE, SAMPLE[:-1])
    changed = [dict(b) for b in SAMPLE]
    changed[0] = dict(changed[0], bid=changed[0]["bid"] + 1)
    assert not same_bonds(SAMPLE, changed)
    renamed = [dict(b) for b in SAMPLE]
    renamed[1] = dict(renamed[1], name="别的名字")
    assert not same_bonds(SAMPLE, renamed)
