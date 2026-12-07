"""Write ai_intents.json for real_plans.py: every executed AI crypto intent with its first ledger fill.

Run on the machine that holds the live state (PROD):
    python offline/research/stop_confirm/extract_ai_intents.py [repo_root]
Reads statedb/orders/auto_order_intents_state.json and statedb/orders/order_events_*.jsonl under the repository
root (default: the tree this file is in); writes ai_intents.json next to this file. Read-only on the live state.
"""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", ".."))

fills = {}
for path in sorted(glob.glob(os.path.join(ROOT, "statedb", "orders", "order_events_*.jsonl"))):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            cid = str(ev.get("cid") or "")
            if not cid.startswith("AI_intent_") or not (ev.get("fq") and ev.get("avg_px")):
                continue
            iid = cid[3:]
            cur = fills.get(iid)
            if cur is None or ev["ts"] < cur["ts"]:
                fills[iid] = {"ts": ev["ts"], "px": ev["avg_px"], "fq_max": max(ev["fq"], (cur or {}).get("fq_max", 0.0))}
            else:
                cur["fq_max"] = max(cur["fq_max"], ev["fq"])

with open(os.path.join(ROOT, "statedb", "orders", "auto_order_intents_state.json"), encoding="utf-8") as fh:
    intents = json.load(fh)
out = []
for it in intents:
    if it.get("venue") not in ("binance", "hyperliquid") or it.get("status") != "EXECUTED":
        continue
    fill = fills.get(it["intent_id"])
    out.append({
        "id": it["intent_id"], "ts": it["timestamp"], "sym": it["symbol"], "venue": it["venue"], "side": it["decision"],
        "type": it.get("order_type"), "limit": it.get("limit_price"), "ref": it.get("reference_price"),
        "conf": it.get("confidence"), "inv": it.get("invalidation_px"), "tgt": it.get("target_px"),
        "hor": it.get("horizon_h"), "lane": it.get("guard_lane"), "gate": it.get("guard_gate_reason"),
        "usd": it.get("clamped_notional_usd") or it.get("suggested_notional_usd"), "urg": it.get("urgency"),
        "plan_st": it.get("resolved_plan_status"), "plan_ts": it.get("resolved_plan_ts"),
        "fill_ts": fill["ts"] if fill else None, "fill_px": fill["px"] if fill else None,
        "fill_qty": fill["fq_max"] if fill else None,
    })
with open(os.path.join(HERE, "ai_intents.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh)
print("saved", len(out), "intents,", sum(1 for x in out if x["fill_ts"]), "with a ledger fill")
