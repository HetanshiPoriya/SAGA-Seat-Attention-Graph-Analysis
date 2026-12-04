"""Feedback-driven recalibration (spec §19 P9, §12.2 "dismiss one alert → show the rule weight
adjusting").

The dashboard asks the invigilator to confirm or dismiss every alert. Until now that verdict was
only stored — the UI claimed it recalibrated the rules and nothing did. This closes that loop: a
rule that keeps being dismissed loses weight, a rule that keeps being confirmed keeps its own.

Four constraints, because "the humans teach it" is also how a monitoring system gets quietly
switched off:

* **Bounded.** The multiplier is clamped to [0.4, 1.3]. Feedback tunes a rule; it can never silence
  one. An invigilator who dismisses everything (tired, annoyed, or covering for someone) degrades
  sensitivity a little, not the system.
* **Evidence first.** Nothing moves until a rule has `min_feedback` verdicts. One dismissal is an
  opinion, not a pattern.
* **Smoothed.** A Beta-style prior means early verdicts move the weight gently.
* **Auditable.** Every verdict and every resulting multiplier is written to disk with a timestamp,
  so an adjustment can always be explained — and reset.

`unsure` is recorded but counts toward neither side: it is a signal about the *evidence*, not the
rule.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULTS = {
    "enabled": True,
    "min_feedback": 3,      # verdicts for one rule before its weight moves at all
    "low": 0.4,             # floor: a rule can never be silenced by feedback
    "high": 1.3,            # ceiling: confirmations cannot inflate a rule without limit
    "prior": 4.0,           # smoothing: how much "neutral" evidence to assume at the start
}


@dataclass
class RuleStat:
    confirmed: int = 0
    dismissed: int = 0
    unsure: int = 0
    multiplier: float = 1.0
    updated_at: float = 0.0

    @property
    def decisive(self) -> int:
        return self.confirmed + self.dismissed


class FeedbackTuner:
    def __init__(self, path: str | Path | None = None, cfg: dict | None = None):
        self.c = {**DEFAULTS, **(cfg or {})}
        self.path = Path(path) if path else None
        self.stats: dict[str, RuleStat] = {}
        self.history: list[dict] = []
        if self.path and self.path.exists():
            self.load()

    # ------------------------------------------------------------------ core
    def record(self, rule_ids: list[str], verdict: str, alert_id: str = "") -> dict[str, float]:
        """Apply one invigilator verdict to the rules that caused the alert.
        Returns {rule_id: new multiplier} for the rules that actually moved."""
        if not self.c["enabled"] or verdict not in ("confirm", "dismiss", "unsure"):
            return {}
        changed = {}
        for rule_id in dict.fromkeys(rule_ids):          # an alert can cite a rule twice
            st = self.stats.setdefault(rule_id, RuleStat())
            if verdict == "confirm":
                st.confirmed += 1
            elif verdict == "dismiss":
                st.dismissed += 1
            else:
                st.unsure += 1
            before = st.multiplier
            st.multiplier = self._multiplier(st)
            st.updated_at = time.time()
            if abs(st.multiplier - before) > 1e-6:
                changed[rule_id] = st.multiplier
            self.history.append({"t": time.time(), "rule": rule_id, "verdict": verdict,
                                 "alert": alert_id, "multiplier": st.multiplier})
        if changed:
            self.save()
        return changed

    def _multiplier(self, st: RuleStat) -> float:
        if st.decisive < self.c["min_feedback"]:
            return 1.0
        prior = self.c["prior"]
        # confirm rate with a neutral prior: 0.5 -> 1.0x, all dismissed -> floor, all confirmed -> ceiling
        rate = (st.confirmed + prior / 2) / (st.decisive + prior)
        return round(min(max(2.0 * rate, self.c["low"]), self.c["high"]), 3)

    def multiplier(self, rule_id: str) -> float:
        st = self.stats.get(rule_id)
        return st.multiplier if st and self.c["enabled"] else 1.0

    def apply(self, events: list) -> list:
        """Scale rule-event weights by what the invigilator has taught us so far."""
        if not self.c["enabled"]:
            return events
        for e in events:
            m = self.multiplier(e.rule_id)
            if m != 1.0 and e.weight > 0:
                e.weight = round(e.weight * m, 4)
        return events

    # ------------------------------------------------------------- reporting
    def table(self) -> list[dict]:
        """What the dashboard and the post-exam report show."""
        return [{"rule": r, "confirmed": s.confirmed, "dismissed": s.dismissed, "unsure": s.unsure,
                 "multiplier": s.multiplier,
                 "pending": max(0, self.c["min_feedback"] - s.decisive)}
                for r, s in sorted(self.stats.items(), key=lambda kv: kv[1].multiplier)]

    def reset(self, rule_id: str | None = None) -> None:
        """Undo recalibration — for one rule or all of it. An adjustment nobody can undo is a bug."""
        if rule_id:
            self.stats.pop(rule_id, None)
        else:
            self.stats.clear()
        self.save()

    # ------------------------------------------------------------ persistence
    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(
            {"config": self.c, "stats": {r: asdict(s) for r, s in self.stats.items()},
             "history": self.history[-500:], "saved_at": time.time()}, indent=2), encoding="utf-8")

    def load(self) -> None:
        blob = json.loads(self.path.read_text(encoding="utf-8"))
        self.stats = {r: RuleStat(**s) for r, s in blob.get("stats", {}).items()}
        self.history = blob.get("history", [])
