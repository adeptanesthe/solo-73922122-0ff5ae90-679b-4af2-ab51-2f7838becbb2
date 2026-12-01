"""债券组合估值离线网页：可行贴现曲线上的组合现值上下界。

运行：python server.py  （默认监听 0.0.0.0:8000）
"""

import json
import os
from decimal import Decimal, localcontext
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from db import Store
from lp import N_YEARS, feasible
from proof import (
    KIND as PROOF_KIND,
    VERSION as PROOF_VERSION,
    build_proof,
    same_bonds,
    verify_bounds,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = Path(os.environ.get("SAMPLES_DIR", BASE_DIR.parent / "samples"))
MAX_BONDS = 8
MAX_AMOUNT = 10**15  # 分，输入健全性上限


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def parse_bonds(payload):
    """校验并规范化一批报价；不合法时抛 ValueError(中文说明)。"""
    if not isinstance(payload, dict):
        raise ValueError("请求体须为 JSON 对象")
    raw = payload.get("bonds")
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_BONDS:
        raise ValueError(f"bonds 须为 1~{MAX_BONDS} 只债券的数组")
    bonds = []
    for i, b in enumerate(raw, 1):
        if not isinstance(b, dict):
            raise ValueError(f"第 {i} 只债券须为对象")
        name = str(b.get("name") or f"bond-{i}")[:40]
        cfs = b.get("cfs")
        if (
            not isinstance(cfs, list)
            or len(cfs) != N_YEARS
            or not all(_is_int(c) for c in cfs)
        ):
            raise ValueError(f"第 {i} 只债券 cfs 须为 {N_YEARS} 个整数（分）")
        bid, ask = b.get("bid"), b.get("ask")
        if not _is_int(bid) or not _is_int(ask):
            raise ValueError(f"第 {i} 只债券 bid/ask 须为整数（分）")
        if not 0 <= bid <= ask:
            raise ValueError(f"第 {i} 只债券须满足 0 <= bid <= ask")
        if any(abs(c) > MAX_AMOUNT for c in cfs) or ask > MAX_AMOUNT:
            raise ValueError(f"第 {i} 只债券金额超出范围")
        bonds.append({"name": name, "cfs": cfs, "bid": bid, "ask": ask})
    return bonds


def parse_portfolio(payload):
    """校验组合逐年净现金流（4 个整数分，可正可负）。"""
    if not isinstance(payload, dict):
        raise ValueError("请求体须为 JSON 对象")
    flows = payload.get("flows")
    if (
        not isinstance(flows, list)
        or len(flows) != N_YEARS
        or not all(_is_int(f) for f in flows)
    ):
        raise ValueError(f"flows 须为 {N_YEARS} 个整数（分，可正可负）")
    if any(abs(f) > MAX_AMOUNT for f in flows):
        raise ValueError("组合现金流金额超出范围")
    return flows


def _dec(fr, places):
    """Fraction -> 定点小数字符串（仅用于展示；精确值另附分数）。"""
    with localcontext() as ctx:
        ctx.prec = 60
        d = Decimal(fr.numerator) / Decimal(fr.denominator)
        return format(d.quantize(Decimal(1).scaleb(-places)), "f")


def _bound_json(value, curve):
    return {
        "value_cents": _dec(value, 4),
        "value_exact": f"{value.numerator}/{value.denominator}",
        "factors": [_dec(d, 6) for d in curve],
        "factors_exact": [f"{d.numerator}/{d.denominator}" for d in curve],
    }


def _parse_proof_envelope(payload):
    """校验估值证明的外壳结构；不合法时抛 ValueError(中文说明)。

    证明里的 bonds/flows 复用报价与组合的既有校验（键名恰好一致）。
    """
    if not isinstance(payload, dict):
        raise ValueError("请求体须为 JSON 对象（估值证明）")
    if payload.get("kind") != PROOF_KIND or payload.get("version") != PROOF_VERSION:
        raise ValueError("不是本系统出具的估值证明（kind/version 不符）")
    batch_id = payload.get("batch_id")
    if not _is_int(batch_id) or batch_id < 1:
        raise ValueError("证明的 batch_id 须为正整数")
    bonds = parse_bonds(payload)      # 证明所附债券明细
    flows = parse_portfolio(payload)  # 证明所附组合现金流
    if not isinstance(payload.get("lower"), dict) or not isinstance(payload.get("upper"), dict):
        raise ValueError("证明须含 lower/upper 两端对象")
    return batch_id, bonds, flows, payload["lower"], payload["upper"]


def create_app(db_path=None, samples_dir=None, seed=True):
    app = Flask(__name__)
    db_path = db_path or os.environ.get(
        "DB_PATH", str(BASE_DIR.parent / "data" / "quotes.db")
    )
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    store = Store(db_path)
    samples_dir = Path(samples_dir) if samples_dir else SAMPLES_DIR

    def load_sample(fname):
        p = samples_dir / fname
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    # 首次启动（库中无生效批）时载入合成样例，便于直接体验。
    if seed and store.active_batch() is None:
        sample = load_sample("quotes_sample.json")
        if sample:
            bonds = parse_bonds(sample)
            if feasible([(b["cfs"], b["bid"], b["ask"]) for b in bonds]):
                store.activate(bonds)

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            sample_json=json.dumps(
                load_sample("quotes_sample.json"), ensure_ascii=False, indent=2
            ),
            sample_v2_json=json.dumps(
                load_sample("quotes_sample_v2.json"), ensure_ascii=False, indent=2
            ),
            conflict_json=json.dumps(
                load_sample("quotes_conflict.json"), ensure_ascii=False, indent=2
            ),
        )

    @app.get("/api/batch")
    def api_batch():
        return jsonify({"batch": store.active_batch()})

    @app.post("/api/batches")
    def api_post_batch():
        try:
            bonds = parse_bonds(request.get_json(force=True, silent=True))
        except ValueError as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        # 校验期间不动数据库，上批报价照常可用于估值；
        # 只有存在可行曲线才原子换批，否则提示冲突并保留上批。
        if not feasible([(b["cfs"], b["bid"], b["ask"]) for b in bonds]):
            return jsonify({
                "ok": False,
                "error": "报价冲突：不存在同时满足全部买卖价区间的可行贴现曲线，"
                         "新批未启用，仍保留上一批报价。",
            }), 409
        batch_id = store.activate(bonds)
        return jsonify({"ok": True, "batch_id": batch_id})

    @app.post("/api/valuation")
    def api_valuation():
        try:
            flows = parse_portfolio(request.get_json(force=True, silent=True))
        except ValueError as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        snap = store.active_batch()  # 同一读事务快照：上下界必属同一批
        if snap is None:
            return jsonify({"ok": False, "error": "当前无生效报价，请先载入一批报价。"}), 409
        built = build_proof(snap["id"], snap["created_at"], snap["bonds"], flows)
        if built is None:  # 启用前已校验可行性，正常不会走到这里
            return jsonify({"ok": False, "error": "生效报价无可行曲线"}), 500
        proof, (lo_v, lo_c), (hi_v, hi_c) = built
        return jsonify({
            "ok": True,
            "batch_id": snap["id"],
            "lower": _bound_json(lo_v, lo_c),
            "upper": _bound_json(hi_v, hi_c),
            "proof": proof,  # 可独立验算的 JSON 证明，随估值单一并发给复核员
        })

    @app.post("/api/verify")
    def api_verify():
        """验单：用 SQLite 中的原批报价独立验算估值证明（不重新求极值）。"""
        try:
            batch_id, bonds, flows, lower, upper = _parse_proof_envelope(
                request.get_json(force=True, silent=True)
            )
        except ValueError as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        snap = store.get_batch(batch_id)  # superseded 旧批也在库中，换批后仍可验旧单
        if snap is None:
            return jsonify({
                "ok": False,
                "error": f"原批找不到：SQLite 中不存在批号 #{batch_id}，拒绝验单。",
            }), 404
        if not same_bonds(snap["bonds"], bonds):
            return jsonify({
                "ok": False,
                "error": f"批号 #{batch_id} 的债券明细与证明所附不符（同号异价），拒绝验单。",
            }), 409
        try:
            err = verify_bounds(
                [(b["cfs"], b["bid"], b["ask"]) for b in snap["bonds"]],
                flows, lower, upper,
            )
        except ValueError as e:
            return jsonify({"ok": False, "error": str(e)}), 400
        if err is not None:
            return jsonify({"ok": False, "error": "验算未通过：" + err}), 422
        status_cn = "当前生效" if snap["status"] == "active" else "已换批的旧批"
        return jsonify({
            "ok": True,
            "batch_id": batch_id,
            "batch_status": snap["status"],
            "message": (
                f"验单通过：批号 #{batch_id}（{status_cn}，{len(snap['bonds'])} 只债券"
                f"与证明一致）；下界 {lower['value_exact']} 分、上界 {upper['value_exact']} 分，"
                "两端曲线可行性与非负权重合成均已用原批报价精确验算，未重新求极值。"
            ),
        })

    return app


if __name__ == "__main__":
    create_app().run(
        host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), threaded=True
    )
