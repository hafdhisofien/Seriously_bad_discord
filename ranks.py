"""Promotion rules and per-member clocks. No Discord calls, so this can be unit tested."""
import json
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

ROLE_THRESHOLDS = [
    (0,    1382042066468737164),  # Recruit - immediately for Raiders, after TRIAL_HOLD_DAYS for Trials
    (90,   1382044635681259640),  # Squire - 3 Months
    (180,  1382047496343388240),  # Knight - 6 Months
    (365,  1382047626417143898),  # Champion - 1 Year
    (730,  1382061051142602822),  # Veteran - 2 Years
    (1095, 1382058816878678116),  # Warlord - 3 Years
    (1460, 1382066528421281802),  # Elder - 4 Years
    (1825, 1382071830797615114),  # Legend - 5 Years
]

TRIAL_HOLD_DAYS = 30  # A Trial has no rank at all before this
LOST_ROLE_GRACE = timedelta(days=7)  # A longer break is not counted, and restarts a returning Trial's clock
BREAK_NOTE = ", breaks not counted"
AUDIT_WINDOW = timedelta(days=45)  # How far back Discord keeps audit log entries
TIMEZONE = ZoneInfo("Europe/Berlin")  # Central European time, summer time included
PROMOTION_HOUR = 20  # Everyone due on a date is promoted together at this hour


def local_date(when: datetime) -> date:
    return when.astimezone(TIMEZONE).date()


def is_promotion_time(now: datetime) -> bool:
    """From the promotion hour until midnight."""
    return now.astimezone(TIMEZONE).hour >= PROMOTION_HOUR


def days_served(start: datetime, now: datetime) -> int:
    """
    Days counted by date, not by the minute: each new day counts from the promotion hour.
    So everyone due on a date is due at the same moment, even if they started late in the evening.
    """
    if now < start:
        return -1
    days = (local_date(now) - local_date(start)).days
    return max(days if is_promotion_time(now) else days - 1, 0)


def parse_served(text: str) -> int | None:
    """Days in a length of time such as 14m, 1y6m or 200d, or None if it isn't one."""
    match = re.fullmatch(r"(?:(\d{1,4})y)?(?:(\d{1,4})m)?(?:(\d{1,5})d)?", re.sub(r"\s", "", text).lower())
    if not match or not any(match.groups()):
        return None
    years, months, days = (int(part or 0) for part in match.groups())
    years, months = years + months // 12, months % 12
    return years * 365 + months * 30 + days  # Same lengths as ROLE_THRESHOLDS


def start_for(days: int, now: datetime) -> datetime:
    """The start date with which exactly this many days are counted now."""
    day = local_date(now) - timedelta(days=days if is_promotion_time(now) else days + 1)
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc)


def _threshold(days: int, is_trial: bool) -> int:
    return max(days, TRIAL_HOLD_DAYS) if is_trial else days


def rank_for(days: int, is_trial: bool) -> int | None:
    """Role ID earned after this many days, or None if the member should have no rank."""
    earned = None
    for threshold, role_id in ROLE_THRESHOLDS:
        if days >= _threshold(threshold, is_trial):
            earned = role_id
    return earned


def next_rank(days: int, is_trial: bool) -> tuple[int, int] | None:
    """(days needed, role ID) of the next rank, or None at the top."""
    for threshold, role_id in ROLE_THRESHOLDS:
        needed = _threshold(threshold, is_trial)
        if days < needed:
            return needed, role_id
    return None


def rank_index(role_id: int | None) -> int:
    """Position in the ladder; -1 for no rank."""
    return next((i for i, (_, rid) in enumerate(ROLE_THRESHOLDS) if rid == role_id), -1)


@dataclass
class Clock:
    start: datetime
    source: str
    lost_at: datetime | None = None
    had_rank: int | None = None  # rank_index before their last break: getting it back is no news


def after_break(start: datetime, lost_at: datetime | None, when: datetime) -> datetime:
    """The start date moved forward by the time without a role, so that time is not counted."""
    if lost_at is None or when - lost_at <= LOST_ROLE_GRACE:
        return start
    return start + (when - lost_at)


def on_gain(clock: Clock | None, when: datetime, is_trial: bool, source: str,
            joined_at: datetime | None = None) -> Clock:
    """The member went from no Trial/Raider role to having one."""
    if clock is None:
        return Clock(when, source)
    if is_trial:
        if clock.lost_at is not None:
            restart = when - clock.lost_at > LOST_ROLE_GRACE
        else:
            # We never saw the role being lost. A later join date means they left and came back.
            restart = joined_at is not None and joined_at > clock.start
        if restart:
            return Clock(when, source)
    start = after_break(clock.start, clock.lost_at, when)
    moved = start != clock.start and not clock.source.endswith(BREAK_NOTE)
    had_rank = clock.had_rank
    if had_rank is None and clock.lost_at is not None:  # Not noted at the time: what a Raider had earned
        had_rank = rank_index(rank_for(days_served(clock.start, clock.lost_at), False))
    return Clock(start, clock.source + BREAK_NOTE if moved else clock.source, had_rank=had_rank)


def on_loss(clock: Clock | None, when: datetime, had_rank: int | None = None) -> Clock | None:
    """The member lost their last Trial/Raider role."""
    if clock is None or clock.lost_at is not None:
        return clock
    return Clock(clock.start, clock.source, when, had_rank)


@dataclass
class RoleEvent:
    """One audit log entry, reduced to the Trial/Raider and rank role IDs it touched."""
    when: datetime
    added: set[int]
    removed: set[int]
    ranks_added: set[int] = field(default_factory=set)
    ranks_removed: set[int] = field(default_factory=set)
    manual: bool = False  # Made by anyone other than this bot


def replay(events: list[RoleEvent], held_now: set[int], trial_id_set: set[int],
           clock: Clock | None = None) -> Clock | None:
    """
    Rebuild a clock from audit log events. Returns None when the member already held
    a role before the first event, so the real start is unknown.
    """
    events = sorted(events, key=lambda e: e.when)
    held = set(held_now)
    for event in reversed(events):
        held = (held - event.added) | event.removed

    for event in events:
        before = held
        held = (held | event.added) - event.removed
        if held and not before:
            clock = on_gain(clock, event.when, bool(held & trial_id_set), "audit log")
        elif before and not held:
            clock = on_loss(clock, event.when)
    return clock


@dataclass
class ManualRank:
    """A rank set by hand. It stays until the member earns something higher."""
    rank: int  # rank_index of what was set, -1 for "no rank"
    when: datetime

    def beaten_by(self, earned: int, earned_then: int) -> bool:
        """earned_then is what they had already earned when it was set, so a manual demotion sticks too."""
        return earned > max(self.rank, earned_then)


def manual_rank(events: list[RoleEvent], held_now: set[int], ranks_now: set[int],
                known: ManualRank | None, since: datetime | None) -> ManualRank | None:
    """
    The manual rank still in force after these events. Events up to `since` were already
    handled and only serve to work out what the member held at the time.
    """
    events = sorted(events, key=lambda e: e.when)
    held, rank_ids = set(held_now), set(ranks_now)
    for event in reversed(events):
        held = (held - event.added) | event.removed
        rank_ids = (rank_ids - event.ranks_added) | event.ranks_removed

    for event in events:
        before = held
        held = (held | event.added) - event.removed
        rank_ids = (rank_ids | event.ranks_added) - event.ranks_removed
        if since is not None and event.when <= since:
            continue
        if before and not held:
            known = None  # Lost Trial/Raider: normal clean-up applies again
        if event.ranks_added or event.ranks_removed:
            known = ManualRank(max(map(rank_index, rank_ids), default=-1), event.when) if event.manual else None
    return known


class ClockStore:
    """Clocks and manual ranks persisted to JSON. `migrated` is False until the first full rank check."""

    def __init__(self, path: str):
        self.path = path
        self.migrated = False
        self.clocks: dict[int, Clock] = {}
        self.manual: dict[int, ManualRank] = {}
        self.audit_seen: datetime | None = None  # Newest audit log entry already handled

    def load(self) -> None:
        """Raises on a damaged file: treating it as a first run would reset everyone."""
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as f:
            raw = json.load(f)
        self.clocks = {
            int(uid): Clock(
                datetime.fromisoformat(c["start"]),
                c["source"],
                datetime.fromisoformat(c["lost_at"]) if c.get("lost_at") else None,
                c.get("had_rank"),
            )
            for uid, c in raw["clocks"].items()
        }
        self.manual = {
            int(uid): ManualRank(m["rank"], datetime.fromisoformat(m["when"]))
            for uid, m in raw["manual"].items()
        }
        self.audit_seen = datetime.fromisoformat(raw["audit_seen"]) if raw["audit_seen"] else None
        self.migrated = True

    def save(self) -> None:
        raw = {
            "audit_seen": self.audit_seen.isoformat() if self.audit_seen else None,
            "manual": {
                str(uid): {"rank": m.rank, "when": m.when.isoformat()} for uid, m in self.manual.items()
            },
            "clocks": {
                str(uid): {
                    "start": c.start.isoformat(),
                    "source": c.source,
                    "lost_at": c.lost_at.isoformat() if c.lost_at else None,
                    "had_rank": c.had_rank,
                }
                for uid, c in self.clocks.items()
            },
        }
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(raw, f, indent=2)
        os.replace(tmp, self.path)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)
