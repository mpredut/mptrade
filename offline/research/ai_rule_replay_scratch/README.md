# One-off replay scripts from the 2-5 Dec 2026 AI audits (research only)

Unpolished scratch scripts, kept as starting material for a proper replay tool in `verify_tools/`. They are read-only
over the PROD workspace and public klines, place no orders, and are not imported by the fleet. Paths are hardcoded to
the session scratch directory that held the downloaded klines and snapshots, so most will not run as they are.

The ones worth reading first:

- `verify_plan.py` - the agreed lane plan replayed on the AI's real Binance orders (1 Nov - 4 Dec): actual result
  against each candidate policy.
- `gprof_replay.py` - the real profit guard from `order_guard.py` replayed against the account's fills for every AI
  intent of 3-4 Dec.
- `lanes_sim.py`, `principle_eval.py` - guarded lane versus override lane, with a worst case where the AI always
  declares the override confidence.
- `gates_eval.py` - what the price did after each deterministic gate refusal on bot orders (about 33 days).
- `calib.py`, `conf_hist.py` - declared confidence against realised outcome.
- `replay_gate.py`, `replay_v2.py` - AI BUY intents replayed through the (since removed) acceleration gate.
- `dryrun_lanes.py` - read-only dry run of the gateway's lane inputs against live caches.

Method lessons are in `offline/research/v_patterns/README.md` (method notes) and apply here too.
