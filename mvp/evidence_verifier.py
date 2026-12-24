#!/usr/bin/env python3
"""
evidence_verifier.py:
  1. Machine verifier for InfiniEvo v6.0 diagnosis reports:
     Checks every evidence citation (evidence_id, field, value, unit, workload)
     against immutable raw evidence JSON files; rejects any mismatch or hallucinated ID.
  2. Real fail-closed ModalSpendGuard:
     Queries live `modal billing summary`, reserves estimated cost BEFORE remote calls,
     settles actual cost AFTER remote calls (including failures and retries), and hard-stops
     remote execution if budget would be exceeded or billing balance cannot be verified.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from probe_registry import resolve_dot_field


def _values_match(cited: Any, actual: Any, rel_tol: float = 1e-3, abs_tol: float = 1e-3) -> bool:
    if isinstance(cited, bool) or isinstance(actual, bool):
        return bool(cited) == bool(actual)
    if isinstance(cited, (int, float)) and isinstance(actual, (int, float)):
        return abs(float(cited) - float(actual)) <= max(abs_tol, rel_tol * max(abs(float(cited)), abs(float(actual))))
    return str(cited).strip() == str(actual).strip()


def verify_diagnosis_report(
    report: dict,
    evidence_store: dict[str, dict],
    fresh_ids: set[str],
    cached_ids: set[str],
) -> tuple[bool, list[str]]:
    """Strict machine verification of v6.0 diagnosis JSON report against raw evidence records."""
    errors: list[str] = []
    if not isinstance(report, dict):
        return False, ["Diagnosis report must be a JSON object"]

    decision = report.get("decision")
    if decision not in ("PURSUE", "NO_GO", "TOOL_GAP"):
        errors.append(f"Invalid final decision '{decision}'; must be PURSUE, NO_GO, or TOOL_GAP")

    # 1. Check required metrics_summary for all 3 classes
    ms = report.get("metrics_summary")
    if not isinstance(ms, dict):
        errors.append("Missing metrics_summary object")
    else:
        for cls in ("latency", "throughput", "memory"):
            sec = ms.get(cls)
            if not isinstance(sec, dict):
                errors.append(f"metrics_summary missing section '{cls}'")
                continue
            if "current_values" not in sec or not isinstance(sec["current_values"], list):
                errors.append(f"metrics_summary.{cls}.current_values must be a list")
            if "upper_bound_estimates" not in sec or not isinstance(sec["upper_bound_estimates"], list):
                errors.append(f"metrics_summary.{cls}.upper_bound_estimates must be a list")
            else:
                for u_i, ub in enumerate(sec["upper_bound_estimates"]):
                    if not isinstance(ub, dict):
                        errors.append(f"metrics_summary.{cls}.upper_bound_estimates[{u_i}] must be an object")
                        continue
                    if not str(ub.get("formula", "")).strip():
                        errors.append(f"metrics_summary.{cls}.upper_bound_estimates[{u_i}] missing formula")
                    eids = ub.get("evidence_ids")
                    if not isinstance(eids, list) or not eids:
                        errors.append(f"metrics_summary.{cls}.upper_bound_estimates[{u_i}] missing evidence_ids")
                    else:
                        for eid in eids:
                            if eid not in evidence_store:
                                errors.append(f"metrics_summary.{cls}.upper_bound_estimates[{u_i}] references unknown evidence_id '{eid}'")

    # 2. Check opportunities list (allowed directions: compute_kernel, memory_cache, execution_schedule, other + detail)
    allowed_dirs = {"compute_kernel", "memory_cache", "execution_schedule", "other"}
    opps = report.get("opportunities")
    if not isinstance(opps, list):
        errors.append("Missing opportunities list")
    else:
        for oi, op in enumerate(opps):
            if not isinstance(op, dict):
                errors.append(f"opportunities[{oi}] must be an object")
                continue
            for req_k in ("title", "direction", "expected_gain", "hypothesis", "falsification_condition", "evidence_ids"):
                if not op.get(req_k):
                    errors.append(f"opportunities[{oi}] missing required field '{req_k}'")
            dval = str(op.get("direction", "")).strip()
            if dval and dval not in allowed_dirs:
                errors.append(f"opportunities[{oi}] invalid direction '{dval}'; allowed: {sorted(allowed_dirs)}")
            if dval == "other" and not str(op.get("other_direction_detail", "")).strip():
                errors.append(f"opportunities[{oi}] selected direction='other' without non-empty 'other_direction_detail'")
            for eid in (op.get("evidence_ids") or []):
                if eid not in evidence_store:
                    errors.append(f"opportunities[{oi}] references unknown evidence_id '{eid}'")

    # 3. Verify EVERY structured citation against raw immutable evidence records!
    cites = report.get("evidence_citations")
    if not isinstance(cites, list) or len(cites) == 0:
        errors.append("evidence_citations must be a non-empty list")
    else:
        for ci, c in enumerate(cites):
            if not isinstance(c, dict):
                errors.append(f"evidence_citations[{ci}] must be an object")
                continue
            for req_k in ("evidence_id", "field", "value", "unit", "workload"):
                if req_k not in c or c[req_k] is None or (isinstance(c[req_k], str) and not c[req_k].strip()):
                    errors.append(f"evidence_citations[{ci}] missing required key '{req_k}'")
            eid = str(c.get("evidence_id", ""))
            fld = str(c.get("field", ""))
            if eid not in evidence_store:
                errors.append(f"evidence_citations[{ci}]: unknown evidence_id '{eid}'")
                continue
            raw_ev = evidence_store[eid]
            # Check dot-path inside raw_ev["raw_result"] first, then top-level raw_ev
            raw_payload = raw_ev.get("raw_result", raw_ev)
            ok_f, actual_val = resolve_dot_field(raw_payload, fld)
            if not ok_f:
                ok_f, actual_val = resolve_dot_field(raw_ev, fld)
            if not ok_f:
                errors.append(f"evidence_citations[{ci}]: field '{fld}' not found in raw evidence '{eid}'")
                continue
            if not _values_match(c.get("value"), actual_val):
                errors.append(
                    f"evidence_citations[{ci}]: value mismatch on {eid}.{fld} (cited={c.get('value')!r} vs raw={actual_val!r})"
                )
            # Verify workload consistency when raw evidence has an explicit workload field
            raw_wl = raw_payload.get("workload") if isinstance(raw_payload, dict) else None
            cited_wl = str(c.get("workload", "")).strip()
            if raw_wl and cited_wl not in (str(raw_wl), "all", "n/a"):
                errors.append(
                    f"evidence_citations[{ci}]: workload mismatch on {eid} (cited='{cited_wl}' vs raw='{raw_wl}')"
                )

    # 4. Verify cache provenance distinguishes fresh vs cached measurements
    prov = report.get("cache_provenance")
    if not isinstance(prov, dict):
        errors.append("Missing cache_provenance object separating fresh_evidence_ids and cached_evidence_ids")
    else:
        r_fresh = set(prov.get("fresh_evidence_ids") or [])
        r_cached = set(prov.get("cached_evidence_ids") or [])
        if r_fresh & r_cached:
            errors.append(f"cache_provenance overlap between fresh and cached: {sorted(r_fresh & r_cached)}")
        for eid in r_fresh:
            if eid not in fresh_ids:
                errors.append(f"cache_provenance falsely lists '{eid}' as fresh (actual fresh={sorted(fresh_ids)})")
        for eid in r_cached:
            if eid not in cached_ids:
                errors.append(f"cache_provenance falsely lists '{eid}' as cached (actual cached={sorted(cached_ids)})")

    return len(errors) == 0, errors


def query_modal_metered_cost_usd(modal_profile: str = "modal2") -> tuple[bool, float | None, str]:
    """Query live Modal billing summary and parse exact Metered Cost in USD."""
    env = os.environ.copy()
    env["MODAL_PROFILE"] = modal_profile
    try:
        p = subprocess.run(
            ["modal", "billing", "summary"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=25,
        )
        out = p.stdout or ""
        if p.returncode != 0:
            return False, None, f"modal billing summary rc={p.returncode}: {out[-400:]}"
        m = re.search(r"Metered\s+Cost:\s*\$?([0-9]+(?:\.[0-9]+)?)", out)
        if not m:
            return False, None, f"Could not parse Metered Cost from billing summary: {out[-400:]}"
        return True, float(m.group(1)), "ok"
    except Exception as exc:
        return False, None, f"modal billing query exception: {type(exc).__name__}: {exc}"


class ModalSpendGuard:
    """
    Fail-closed Modal spend controller:
      - Queries live billing before starting and before each remote call.
      - Reserves estimated cost before launch; settles actual cost after launch (incl. failures/retries).
      - Hard-stops remote probes if projected spend exceeds `max_spend_usd` OR if balance cannot be verified.
    """

    def __init__(self, ledger_path: Path, max_spend_usd: float, modal_profile: str = "modal2"):
        self.ledger_path = Path(ledger_path)
        self.max_spend_usd = float(max_spend_usd)
        self.modal_profile = modal_profile
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        if self.ledger_path.exists():
            self.state = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        else:
            self.state = {
                "modal_profile": modal_profile,
                "max_spend_usd": self.max_spend_usd,
                "baseline_metered_usd": None,
                "settled_spend_usd": 0.0,
                "reserved_usd": 0.0,
                "last_verified_metered_usd": None,
                "events": [],
            }
            self._save()

    def _save(self):
        self.ledger_path.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")

    def reserve(self, op_name: str, est_cost_usd: float) -> tuple[bool, str, dict]:
        ok_b, live_usd, msg = query_modal_metered_cost_usd(self.modal_profile)
        if not ok_b or live_usd is None:
            ev = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "type": "BLOCKED_UNVERIFIABLE_BALANCE",
                "op": op_name,
                "est_cost_usd": round(est_cost_usd, 4),
                "reason": msg,
            }
            self.state["events"].append(ev)
            self._save()
            return False, f"Modal spend guard blocked '{op_name}': cannot verify live billing balance ({msg})", ev

        if self.state["baseline_metered_usd"] is None:
            self.state["baseline_metered_usd"] = live_usd
        self.state["last_verified_metered_usd"] = live_usd
        live_delta = max(0.0, round(live_usd - float(self.state["baseline_metered_usd"]), 4))
        effective_spent = max(float(self.state["settled_spend_usd"]), live_delta)
        projected = round(effective_spent + float(self.state["reserved_usd"]) + float(est_cost_usd), 4)

        if projected > self.max_spend_usd:
            ev = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "type": "BLOCKED_BUDGET_CAP",
                "op": op_name,
                "effective_spent_usd": effective_spent,
                "est_cost_usd": round(est_cost_usd, 4),
                "projected_usd": projected,
                "max_spend_usd": self.max_spend_usd,
            }
            self.state["events"].append(ev)
            self._save()
            return (
                False,
                f"Modal spend guard blocked '{op_name}': projected ${projected:.4f} > cap ${self.max_spend_usd:.2f}",
                ev,
            )

        self.state["reserved_usd"] = round(float(self.state["reserved_usd"]) + float(est_cost_usd), 4)
        ev = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "type": "RESERVE",
            "op": op_name,
            "est_cost_usd": round(est_cost_usd, 4),
            "live_before_usd": live_usd,
            "effective_spent_usd": effective_spent,
        }
        self.state["events"].append(ev)
        self._save()
        return True, "reserved", ev

    def settle(self, op_name: str, est_cost_usd: float, elapsed_s: float, succeeded: bool, is_retry: bool = False) -> dict:
        ok_b, live_after, _msg = query_modal_metered_cost_usd(self.modal_profile)
        self.state["reserved_usd"] = max(0.0, round(float(self.state["reserved_usd"]) - float(est_cost_usd), 4))
        # Conservative L4 fallback rate (~$0.00025/s GPU + overhead) if billing API lags; always bill failures & retries too!
        conservative_cost = round(max(float(est_cost_usd) * 0.5, float(elapsed_s) * 0.00025), 4)
        live_delta = None
        if ok_b and live_after is not None and self.state["baseline_metered_usd"] is not None:
            self.state["last_verified_metered_usd"] = live_after
            total_live_delta = max(0.0, round(live_after - float(self.state["baseline_metered_usd"]), 4))
            live_delta = max(0.0, round(total_live_delta - float(self.state["settled_spend_usd"]), 4))
            charge = max(live_delta, conservative_cost)
        else:
            charge = conservative_cost

        self.state["settled_spend_usd"] = round(float(self.state["settled_spend_usd"]) + charge, 4)
        ev = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "type": "SETTLE",
            "op": op_name,
            "succeeded": bool(succeeded),
            "is_retry": bool(is_retry),
            "elapsed_s": round(float(elapsed_s), 2),
            "charged_usd": charge,
            "live_after_usd": live_after,
            "settled_total_usd": self.state["settled_spend_usd"],
        }
        self.state["events"].append(ev)
        self._save()
        return ev

    def summary(self) -> dict:
        live_delta = None
        if self.state["baseline_metered_usd"] is not None and self.state["last_verified_metered_usd"] is not None:
            live_delta = round(max(0.0, float(self.state["last_verified_metered_usd"]) - float(self.state["baseline_metered_usd"])), 4)
        return {
            "max_spend_usd": self.max_spend_usd,
            "settled_spend_usd": self.state["settled_spend_usd"],
            "reserved_usd": self.state["reserved_usd"],
            "live_billing_delta_usd": live_delta,
            "remaining_usd": round(max(0.0, self.max_spend_usd - max(self.state["settled_spend_usd"], live_delta or 0.0)), 4),
        }
