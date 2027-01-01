"""Run with: python3 -m unittest test_ranks"""
import asyncio
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import messages
import ranks
import RoleBot as bot_module
from ranks import Clock, RoleEvent

RECRUIT, SQUIRE, KNIGHT = [rid for _, rid in ranks.ROLE_THRESHOLDS[:3]]
LEGEND = ranks.ROLE_THRESHOLDS[-1][1]
TRIAL, RAIDER = 1, 2
BOT_ID = 999


def berlin(*args):
    return datetime(*args, tzinfo=ranks.TIMEZONE)


NOW = berlin(2026, 6, 15, 20, 30)  # Fixed, so the tests give the same result at any time of day


def ago(days):
    return NOW - timedelta(days=days)


class Rules(unittest.TestCase):
    def test_trial_hold(self):
        self.assertIsNone(ranks.rank_for(0, True))
        self.assertIsNone(ranks.rank_for(29, True))
        self.assertEqual(ranks.rank_for(30, True), RECRUIT)
        self.assertEqual(ranks.rank_for(89, True), RECRUIT)
        self.assertEqual(ranks.rank_for(90, True), SQUIRE)

    def test_raider_has_no_hold(self):
        self.assertEqual(ranks.rank_for(0, False), RECRUIT)
        self.assertEqual(ranks.rank_for(89, False), RECRUIT)
        self.assertEqual(ranks.rank_for(90, False), SQUIRE)

    def test_next_rank(self):
        self.assertEqual(ranks.next_rank(5, True), (30, RECRUIT))
        self.assertEqual(ranks.next_rank(30, True), (90, SQUIRE))
        self.assertIsNone(ranks.next_rank(5000, False))

    def test_returning_trial_restarts_but_raider_continues(self):
        old = Clock(ago(400), "x", lost_at=ago(100))
        self.assertEqual(ranks.on_gain(old, NOW, True, "y").start, NOW)
        back = ranks.on_gain(old, NOW, False, "y")
        self.assertEqual(ranks.days_served(back.start, NOW), 300)
        self.assertEqual((back.source, back.lost_at), ("x" + ranks.BREAK_NOTE, None))

    def test_breaks_add_up(self):
        events = [RoleEvent(ago(300), set(), {RAIDER}), RoleEvent(ago(250), {RAIDER}, set()),
                  RoleEvent(ago(100), set(), {RAIDER}), RoleEvent(ago(80), {RAIDER}, set())]
        clock = ranks.replay(events, {RAIDER}, {TRIAL}, Clock(ago(400), "x"))
        self.assertEqual(ranks.days_served(clock.start, NOW), 330)
        self.assertEqual(clock.source, "x" + ranks.BREAK_NOTE)

    def test_break_limit_is_seven_days(self):
        for days, counted in ((7, 400), (8, 392)):
            back = ranks.on_gain(Clock(ago(400), "x", lost_at=ago(days)), NOW, False, "y")
            self.assertEqual(ranks.days_served(back.start, NOW), counted)

    def test_parse_served(self):
        good = {"14m": 425, "1y2m": 425, "1Y 2M": 425, "12m": 365, "24m": 730, "3m": 90, "6m": 180,
                "200d": 200, "1y6m10d": 555, "0d": 0}
        for text, days in good.items():
            self.assertEqual(ranks.parse_served(text), days, text)
        for text in ("", " ", "14", "abc", "2m1y", "-3m", "1.5y", "2024-01-01", "99999y"):
            self.assertIsNone(ranks.parse_served(text), text)

    def test_start_for_counts_exactly(self):
        for now in (berlin(2026, 6, 15, 0, 10), berlin(2026, 6, 15, 19, 59), NOW, berlin(2026, 12, 15, 23, 59)):
            for days in (0, 90, 425):
                self.assertEqual(ranks.days_served(ranks.start_for(days, now), now), days)

    def test_short_gap_keeps_clock(self):
        clock = ranks.on_gain(Clock(ago(400), "x", lost_at=ago(3)), NOW, True, "y")
        self.assertEqual((clock.start, clock.lost_at), (ago(400), None))

    def test_rejoin_with_unseen_loss_restarts(self):
        self.assertEqual(ranks.on_gain(Clock(ago(400), "x"), NOW, True, "y", joined_at=ago(1)).start, NOW)


class PromotionHour(unittest.TestCase):
    def test_same_date_counts_together_from_the_promotion_hour(self):
        for start in (berlin(2024, 1, 1, 0, 5), berlin(2024, 1, 1, 13, 0), berlin(2024, 1, 1, 22, 48)):
            self.assertEqual(ranks.days_served(start, berlin(2026, 12, 31, 19, 59, 59)), 1094)
            self.assertEqual(ranks.days_served(start, berlin(2026, 12, 31, 20, 0)), 1095)
            self.assertEqual(ranks.days_served(start, berlin(2027, 1, 1, 19, 59)), 1095)

    def test_first_day_and_before_the_start(self):
        for hour in (0, 10, 21):
            start = berlin(2026, 3, 1, hour)
            self.assertEqual(ranks.days_served(start, start), 0)
            self.assertEqual(ranks.days_served(start, start - timedelta(seconds=1)), -1)

    def test_summer_time_does_not_move_the_date(self):
        start = berlin(2026, 1, 10, 23, 30)
        self.assertEqual(ranks.days_served(start, berlin(2026, 7, 9, 20, 0)), 180)
        self.assertEqual(ranks.days_served(start, berlin(2026, 7, 9, 19, 59)), 179)

    def test_loop_runs_at_eight_german_time_all_year(self):
        loop = bot_module.update_roles
        for day in ((2026, 12, 29), (2026, 7, 1), (2026, 3, 29), (2026, 10, 25)):
            due = berlin(*day, 20)
            self.assertEqual(loop._get_next_sleep_time(berlin(*day, 9)), due)
            self.assertEqual(loop._get_next_sleep_time(berlin(*day, 20, 1)).date(), due.date() + timedelta(days=1))


class Replay(unittest.TestCase):
    def test_grant(self):
        clock = ranks.replay([RoleEvent(ago(3), {TRIAL}, set())], {TRIAL}, {TRIAL})
        self.assertEqual(clock.start, ago(3))

    def test_trial_to_raider_keeps_start(self):
        events = [RoleEvent(ago(20), {TRIAL}, set()), RoleEvent(ago(5), set(), {TRIAL}),
                  RoleEvent(ago(5) + timedelta(seconds=2), {RAIDER}, set())]
        self.assertEqual(ranks.replay(events, {RAIDER}, {TRIAL}).start, ago(20))

    def test_held_before_log_is_unknown(self):
        self.assertIsNone(ranks.replay([], {TRIAL}, {TRIAL}))
        self.assertIsNone(ranks.replay([RoleEvent(ago(5), {RAIDER}, {TRIAL})], {RAIDER}, {TRIAL}))


class Store(unittest.TestCase):
    def test_round_trip_and_damage(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.json")
            store = ranks.ClockStore(path)
            store.clocks = {5: Clock(ago(3), "x", ago(1))}
            store.manual = {9: ranks.ManualRank(-1, ago(2))}
            store.audit_seen = ago(1)
            store.save()
            again = ranks.ClockStore(path)
            again.load()
            self.assertEqual((again.clocks, again.manual, again.audit_seen, again.migrated),
                             (store.clocks, store.manual, ago(1), True))
            with open(path, "w") as f:
                f.write("{")
            with self.assertRaises(ValueError):
                ranks.ClockStore(path).load()


class Messages(unittest.TestCase):
    def test_every_rank_has_colour_and_messages(self):
        self.assertEqual(set(messages.PROMOTIONS), {rid for _, rid in ranks.ROLE_THRESHOLDS})
        for colour, texts in messages.PROMOTIONS.values():
            self.assertTrue(0 <= colour <= 0xFFFFFF)
            self.assertGreaterEqual(len(texts), 3)
            self.assertEqual(len(set(texts)), len(texts))
            for text in texts:
                self.assertEqual(text.count("{name}"), 1)
                self.assertNotIn("KURWA", text.upper())
        for text in messages.PROMOTIONS[SQUIRE][1]:
            self.assertIn("water", text)

    def test_rotation(self):
        messages._unused.clear()  # Other tests may have left a half-used rotation
        for _ in range(200):
            seen = [messages.next_promotion(KNIGHT) for _ in range(9)]
            for start in (0, 3, 6):
                self.assertEqual(len(set(seen[start:start + 3])), 3)
            for a, b in zip(seen, seen[1:]):
                self.assertNotEqual(a, b)


class FakeGuild:
    def __init__(self):
        self.id = bot_module.GUILD_ID
        self.chunked = True
        self.members = []
        self.roles = [NS(id=TRIAL, name="Trial"), NS(id=RAIDER, name="Raider")]
        self.roles += [NS(id=rid, name=f"rank{i}", guild=self) for i, (_, rid) in enumerate(ranks.ROLE_THRESHOLDS)]
        self.audit = []
        self.forbidden = False
        self.me = object()
        self.can_embed = True
        self.channel = NS(send=AsyncMock(), guild=self, mention="#promotions",
                          permissions_for=lambda _: NS(embed_links=self.can_embed, send_messages=True))

    def get_role(self, role_id):
        return next((r for r in self.roles if r.id == role_id), None)

    def get_channel(self, _):
        return self.channel

    def get_member(self, uid):
        return next((m for m in self.members if m.id == uid), None)

    async def audit_logs(self, **_):
        if self.forbidden:
            raise discord.Forbidden(MagicMock(status=403, reason="x"), "x")
        for entry in self.audit:
            yield entry

    def member(self, uid, joined, *role_ids):
        m = NS(id=uid, name=f"u{uid}", mention=f"<@{uid}>", bot=False, guild=self,
               joined_at=joined, display_avatar=NS(url=f"https://x/{uid}.png"), roles=[self.get_role(r) for r in role_ids],
               add_roles=AsyncMock(), remove_roles=AsyncMock())
        self.members.append(m)
        return m

    def grant(self, uid, role_id, when, by=1000, removed=()):
        self.audit.append(NS(target=NS(id=uid), created_at=when, user_id=by,
                             after=NS(roles=[NS(id=role_id)] if role_id else []),
                             before=NS(roles=[NS(id=r) for r in removed])))


class Bot(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.guild = FakeGuild()
        self.store = ranks.ClockStore(os.path.join(self.dir.name, "c.json"))
        self.now = NOW
        clock = patch.object(ranks, "utcnow", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)
        for name, value in {"clock_store": self.store, "_clocks_usable": True, "MEMBER_JOIN_OVERRIDES": {},
                            "MEMBER_JOIN_OVERRIDES_FILE": os.path.join(self.dir.name, "o.json"),
                            "RANK_DRY_RUN": False, "ROLE_LOSS_WAIT_SECONDS": 0, "RANK_CHECK_RETRY_SECONDS": 0,
                            "bot": NS(get_guild=lambda _: self.guild, user=NS(id=BOT_ID))}.items():
            p = patch.object(bot_module, name, value)
            p.start()
            self.addCleanup(p.stop)

    async def check(self):
        await bot_module._run_rank_check()

    async def test_reported_bug_live_grant_to_lurker(self):
        self.store.migrated = True
        after = self.guild.member(7, ago(200), TRIAL)
        await bot_module.on_member_update(NS(roles=[]), after)
        after.add_roles.assert_not_called()
        self.guild.channel.send.assert_not_called()
        self.assertGreaterEqual(self.store.clocks[7].start, NOW)

    async def test_trial_with_raider_team_role_is_still_held(self):
        trial = self.guild.member(7, ago(200), TRIAL, RAIDER, RECRUIT)
        self.guild.grant(7, TRIAL, ago(23))
        self.guild.grant(7, RAIDER, ago(23) + timedelta(seconds=1))
        await self.check()
        trial.remove_roles.assert_awaited_once_with(self.guild.get_role(RECRUIT))
        self.assertEqual(self.store.clocks[7].start, ago(23))

    async def test_live_new_raider_gets_recruit(self):
        self.store.migrated = True
        after = self.guild.member(7, ago(200), RAIDER)
        await bot_module.on_member_update(NS(roles=[]), after)
        after.add_roles.assert_awaited_once_with(self.guild.get_role(RECRUIT))
        self.guild.channel.send.assert_awaited_once()

    async def test_promotion_posts_card_and_pings(self):
        self.guild.member(7, ago(181), RAIDER, SQUIRE)
        await self.check()
        self.guild.channel.send.assert_awaited_once()
        call = self.guild.channel.send.await_args
        card = call.kwargs["embed"]
        self.assertEqual(call.args, ("<@7>",))
        self.assertEqual(card.title, "Promoted to rank2")
        self.assertIn("<@7>", card.description)
        self.assertNotIn("{name}", card.description)
        self.assertEqual(card.colour.value, 0x0070DD)
        self.assertEqual(card.thumbnail.url, "https://x/7.png")
        self.assertEqual(card.footer.text, "181 days served · Next rank: rank3")

    async def test_promotion_without_embed_permission_is_plain_text(self):
        self.guild.can_embed = False
        self.guild.member(7, ago(181), RAIDER, SQUIRE)
        await self.check()
        call = self.guild.channel.send.await_args
        self.assertIn("<@7>", call.args[0])
        self.assertEqual(call.kwargs, {})

    async def test_card_footer_at_the_ends(self):
        member = self.guild.member(7, ago(1), RAIDER)
        footer = lambda rid, days: bot_module._promotion_card(
            member, self.guild.get_role(rid), "{name}", days, False).footer.text
        self.assertEqual(footer(RECRUIT, 0), "First day · Next rank: rank1")
        self.assertEqual(footer(RECRUIT, 1), "1 day served · Next rank: rank1")
        self.assertEqual(footer(LEGEND, 1825), "1,825 days served")

    async def test_preview_command(self):
        author = self.guild.member(7, ago(1), RAIDER)
        ctx = NS(guild=self.guild, author=author, send=AsyncMock())
        await bot_module.test_promotion.callback(ctx)
        self.assertEqual(len(ctx.send.await_args.kwargs["embeds"]), 8)
        await bot_module.test_promotion.callback(ctx, rank="Rank1")
        call = ctx.send.await_args
        self.assertEqual(len({c.description for c in call.kwargs["embeds"]}), 3)
        self.assertFalse(call.kwargs["allowed_mentions"].users)
        ctx.send.reset_mock()
        await bot_module.test_promotion.callback(ctx, rank="rank5")  # Warlord has more than fit in one message
        shown = [call.kwargs["embeds"] for call in ctx.send.await_args_list]
        self.assertTrue(all(len(cards) <= 10 for cards in shown))
        self.assertEqual(len({c.description for cards in shown for c in cards}), 13)
        await bot_module.test_promotion.callback(ctx, rank="murloc")
        self.assertIn("Unknown rank", ctx.send.await_args.args[0])
        self.guild.channel.send.assert_not_called()

    async def test_first_run_strips_wrong_squire_silently_and_keeps_raider(self):
        trial = self.guild.member(7, ago(200), TRIAL, SQUIRE)
        raider = self.guild.member(8, ago(100), RAIDER, SQUIRE)
        self.guild.grant(7, TRIAL, ago(2))
        await self.check()
        trial.remove_roles.assert_awaited_once_with(self.guild.get_role(SQUIRE))
        trial.add_roles.assert_not_called()
        raider.add_roles.assert_not_called()
        raider.remove_roles.assert_not_called()
        self.guild.channel.send.assert_not_called()

    async def test_demotion_to_lower_rank_not_announced(self):
        trial = self.guild.member(7, ago(200), TRIAL, SQUIRE)
        await self.check()  # no audit entry: 45 day estimate
        trial.add_roles.assert_awaited_once_with(self.guild.get_role(RECRUIT))
        self.guild.channel.send.assert_not_called()

    async def test_no_audit_permission_changes_nothing_then_retries(self):
        trial = self.guild.member(7, ago(200), TRIAL, SQUIRE)
        self.guild.forbidden = True
        await self.check()
        trial.add_roles.assert_not_called()
        trial.remove_roles.assert_not_called()
        self.guild.forbidden = False
        self.guild.grant(7, TRIAL, ago(2))
        await self.check()
        trial.remove_roles.assert_awaited_once()

    async def test_override_wins(self):
        trial = self.guild.member(7, ago(5), TRIAL)
        self.guild.grant(7, TRIAL, ago(2))
        bot_module.MEMBER_JOIN_OVERRIDES[7] = ago(95)
        await self.check()
        trial.add_roles.assert_awaited_once_with(self.guild.get_role(SQUIRE))

    def untouched(self, member):
        member.add_roles.assert_not_called()
        member.remove_roles.assert_not_called()

    async def test_manual_recruit_on_trial_is_kept(self):
        manual = self.guild.member(7, ago(23), TRIAL, RECRUIT)
        self.guild.grant(7, TRIAL, ago(23))
        self.guild.grant(7, RECRUIT, ago(22))
        by_bot = self.guild.member(8, ago(23), TRIAL, RECRUIT)
        self.guild.grant(8, TRIAL, ago(23))
        self.guild.grant(8, RECRUIT, ago(22), by=BOT_ID)
        await self.check()
        self.untouched(manual)
        by_bot.remove_roles.assert_awaited_once()
        self.guild.audit.clear()  # Still kept once the entry has expired from the log
        self.store.load()
        await self.check()
        self.untouched(manual)

    async def test_manual_removal_and_demotion_are_kept(self):
        stripped = self.guild.member(7, ago(100), RAIDER)
        self.guild.grant(7, None, ago(1), removed=[SQUIRE])
        demoted = self.guild.member(8, ago(100), RAIDER, RECRUIT)
        self.guild.grant(8, RECRUIT, ago(1))
        self.guild.grant(8, None, ago(1) + timedelta(seconds=1), removed=[SQUIRE])
        await self.check()
        self.untouched(stripped)
        self.untouched(demoted)

    async def test_manual_rank_gives_way_to_higher_earned_rank(self):
        m = self.guild.member(7, ago(95), RAIDER, RECRUIT)
        self.guild.grant(7, RECRUIT, ago(20))
        await self.check()
        m.add_roles.assert_awaited_once_with(self.guild.get_role(SQUIRE))

    async def test_manual_rank_without_trial_or_raider(self):
        kept = self.guild.member(7, ago(95), SQUIRE)
        self.guild.grant(7, SQUIRE, ago(2))
        left_team = self.guild.member(8, ago(95), SQUIRE)
        self.guild.grant(8, SQUIRE, ago(5))
        self.guild.grant(8, None, ago(2), removed=[RAIDER])
        await self.check()
        self.untouched(kept)
        left_team.remove_roles.assert_awaited_once()

    async def test_left_server_then_back_as_trial(self):
        self.store.migrated = True
        self.store.clocks[7] = Clock(ago(400), "x")
        await self.check()  # absent: marked as lost
        self.assertIsNotNone(self.store.clocks[7].lost_at)

    async def test_everyone_due_today_is_promoted_together(self):
        early = self.guild.member(7, berlin(2025, 12, 17, 1, 0), RAIDER, SQUIRE)
        late = self.guild.member(8, berlin(2025, 12, 17, 23, 0), RAIDER, SQUIRE)
        tomorrow = self.guild.member(9, berlin(2025, 12, 18, 0, 30), RAIDER, SQUIRE)
        self.now = berlin(2026, 6, 15, 19, 59)
        await self.check()
        self.untouched(early)
        self.untouched(late)
        self.now = berlin(2026, 6, 15, 20, 0)
        await self.check()
        early.add_roles.assert_awaited_once_with(self.guild.get_role(KNIGHT))
        late.add_roles.assert_awaited_once_with(self.guild.get_role(KNIGHT))
        self.untouched(tomorrow)
        self.assertEqual(self.guild.channel.send.await_count, 2)

    async def test_restart_in_the_day_holds_missed_promotions_but_cleans_up(self):
        missed = self.guild.member(7, berlin(2025, 12, 17, 12, 0), RAIDER, SQUIRE)
        left_team = self.guild.member(8, ago(95), SQUIRE)
        self.now = berlin(2026, 6, 16, 3, 0)
        await bot_module._startup_rank_check()
        self.untouched(missed)
        left_team.remove_roles.assert_awaited_once_with(self.guild.get_role(SQUIRE))
        self.guild.channel.send.assert_not_called()
        self.now = berlin(2026, 6, 16, 20, 0)
        await self.check()
        missed.add_roles.assert_awaited_once_with(self.guild.get_role(KNIGHT))

    async def test_restart_the_same_evening_catches_up(self):
        missed = self.guild.member(7, berlin(2025, 12, 17, 12, 0), RAIDER, SQUIRE)
        self.now = berlin(2026, 6, 15, 23, 0)
        await bot_module._startup_rank_check()
        missed.add_roles.assert_awaited_once_with(self.guild.get_role(KNIGHT))

    async def lose_raider(self, member):
        """The member's last Trial/Raider role was just taken."""
        self.store.migrated = True
        self.now = berlin(2026, 6, 15, 11, 0)
        await bot_module.on_member_update(NS(roles=[self.guild.get_role(RAIDER)]), member)
        self.untouched(member)  # Not straight away
        return list(bot_module._pending_losses)

    async def test_rank_goes_shortly_after_losing_raider(self):
        member = self.guild.member(7, ago(95), SQUIRE)
        await asyncio.gather(*await self.lose_raider(member))
        member.remove_roles.assert_awaited_once_with(self.guild.get_role(SQUIRE))
        self.guild.channel.send.assert_not_called()
        self.assertFalse(bot_module._pending_losses)

    async def test_misclick_keeps_the_rank(self):
        member = self.guild.member(7, ago(95), SQUIRE)
        tasks = await self.lose_raider(member)
        member.roles.append(self.guild.get_role(RAIDER))
        await asyncio.gather(*tasks)
        self.untouched(member)

    async def test_losing_raider_without_audit_log_changes_nothing(self):
        self.guild.forbidden = True
        member = self.guild.member(7, ago(95), SQUIRE)
        await asyncio.gather(*await self.lose_raider(member))
        self.untouched(member)

    async def test_daily_check_tries_again_when_discord_fails(self):
        member = self.guild.member(7, ago(181), RAIDER, SQUIRE)
        member.add_roles.side_effect = [RuntimeError("Discord is down"), None]
        await bot_module.update_roles.coro()
        self.assertEqual(member.add_roles.await_count, 2)
        self.guild.channel.send.assert_awaited_once()

    def counted(self, uid):
        start = bot_module.MEMBER_JOIN_OVERRIDES.get(uid) or self.store.clocks[uid].start
        return ranks.days_served(start, self.now)

    async def test_returning_raider_continues_where_they_stopped(self):
        self.store.migrated = True
        self.store.clocks[7] = Clock(ago(1095), "x", lost_at=ago(600))
        member = self.guild.member(7, ago(1095), RAIDER)
        await bot_module.on_member_update(NS(roles=[]), member)
        self.assertEqual(self.counted(7), 495)
        await self.check()
        self.assertEqual(self.counted(7), 495)  # Not deducted a second time
        self.assertEqual({c.args[0].name for c in member.add_roles.await_args_list}, {"rank3"})

    async def test_return_while_offline(self):
        self.store.migrated = True
        self.store.clocks[7] = Clock(ago(400), "x", lost_at=ago(40))
        self.guild.member(7, ago(400), RAIDER)
        self.guild.grant(7, RAIDER, ago(10))
        for _ in range(2):
            await self.check()
            self.assertEqual(self.counted(7), 370)

    async def test_whole_break_while_offline(self):
        self.store.migrated = True
        self.store.audit_seen = ago(41)
        self.store.clocks[7] = Clock(ago(400), "x")
        self.store.clocks[8] = Clock(ago(400), "x")
        bot_module.MEMBER_JOIN_OVERRIDES[8] = ago(300)
        for uid in (7, 8):
            self.guild.member(uid, ago(400), RAIDER)
            self.guild.grant(uid, None, ago(40), removed=[RAIDER])
            self.guild.grant(uid, RAIDER, ago(10))
        for _ in range(2):
            await self.check()
            self.assertEqual((self.counted(7), self.counted(8)), (370, 270))

    async def test_loss_while_offline_uses_the_real_date(self):
        self.store.migrated = True
        self.store.audit_seen = ago(41)
        self.store.clocks = {7: Clock(ago(400), "x"), 8: Clock(ago(400), "x")}
        self.guild.member(7, ago(400))
        for uid in (7, 8):  # 8 has left the server
            self.guild.grant(uid, None, ago(20), removed=[RAIDER])
        await self.check()
        self.assertEqual((self.store.clocks[7].lost_at, self.store.clocks[8].lost_at), (ago(20), NOW))

    async def test_admin_start_date_pauses_too(self):
        self.store.migrated = True
        for uid, role in ((7, RAIDER), (8, TRIAL)):
            self.store.clocks[uid] = Clock(ago(1000), "x", lost_at=ago(50))
            bot_module.MEMBER_JOIN_OVERRIDES[uid] = ago(200)
        await bot_module.on_member_update(NS(roles=[]), self.guild.member(7, ago(1000), RAIDER))  # Live
        self.guild.member(8, ago(1000), TRIAL)
        await self.check()  # Found by the daily check
        self.assertEqual((self.counted(7), self.counted(8)), (150, 150))

    async def leave_and_return(self, member, days, role=RAIDER, back=RAIDER):
        """Lose the role now and get one back after this many days, live."""
        self.store.migrated = True
        before = NS(**vars(member))
        before.roles = member.roles + [self.guild.get_role(role)]
        await bot_module.on_member_update(before, member)
        await asyncio.gather(*list(bot_module._pending_losses))
        member.roles[:] = [self.guild.get_role(back)]
        self.now += timedelta(days=days)
        self.store.load()  # Also after a restart
        await bot_module.on_member_update(NS(roles=[]), member)

    async def test_returning_raider_gets_old_rank_back_silently(self):
        self.store.clocks[7] = Clock(ago(200), "x")
        member = self.guild.member(7, ago(200), KNIGHT)
        await self.leave_and_return(member, 60)
        member.add_roles.assert_awaited_once_with(self.guild.get_role(KNIGHT))
        self.guild.channel.send.assert_not_called()
        member.roles.append(self.guild.get_role(KNIGHT))
        self.now += timedelta(days=165)  # Day 365: a new rank is announced as usual
        await self.check()
        self.assertEqual(self.guild.channel.send.await_args.kwargs["embed"].title, "Promoted to rank3")

    async def test_rank_taken_by_hand_before_the_break_is_silent_too(self):
        self.store.clocks[7] = Clock(ago(200), "x")
        await self.leave_and_return(self.guild.member(7, ago(200)), 60)
        self.guild.channel.send.assert_not_called()

    async def test_role_swap_still_announces_a_first_rank(self):
        self.store.clocks[7] = Clock(ago(20), "x")
        member = self.guild.member(7, ago(20))
        await self.leave_and_return(member, 0, role=TRIAL)
        member.add_roles.assert_awaited_once_with(self.guild.get_role(RECRUIT))
        self.guild.channel.send.assert_awaited_once()

    async def test_older_breaks_without_a_noted_rank_are_silent(self):
        self.store.migrated = True
        self.store.clocks[7] = Clock(ago(200), "x", lost_at=ago(10))
        member = self.guild.member(7, ago(200), RAIDER)
        await self.check()  # Came back while the bot was offline
        member.add_roles.assert_awaited_once_with(self.guild.get_role(KNIGHT))
        self.guild.channel.send.assert_not_called()

    async def test_rank_earned_again_after_a_correction_is_announced(self):
        self.store.migrated = True
        self.store.clocks[7] = Clock(ago(500), "x", had_rank=3)
        member = self.guild.member(7, ago(500), RAIDER, KNIGHT)
        await self.served(member, "364d")
        self.now += timedelta(days=1)
        await self.check()
        self.guild.channel.send.assert_awaited_once()

    async def served(self, member, text):
        ctx = NS(guild=self.guild, send=AsyncMock())
        await bot_module.set_time_served.callback(ctx, member, served=text)
        return ctx.send.await_args.args[0]

    async def test_set_time_served(self):
        self.store.migrated = True
        self.store.clocks[7] = Clock(ago(890), "x")
        self.store.manual[7] = ranks.ManualRank(5, ago(3))
        member = self.guild.member(7, ago(890), RAIDER)
        member.roles.append(self.guild.get_role(ranks.ROLE_THRESHOLDS[4][1]))
        reply = await self.served(member, "1y 2m")
        self.assertIn("**425** day(s)", reply)
        self.assertIn("Earned rank: **rank3**", reply)
        self.assertIn("**rank4** on **2027-04-16**", reply)
        self.assertNotIn(7, self.store.manual)
        await self.check()
        member.add_roles.assert_awaited_once_with(self.guild.get_role(ranks.ROLE_THRESHOLDS[3][1]))
        self.guild.channel.send.assert_not_called()  # Going down is silent

    async def test_set_time_served_rejects_nonsense(self):
        member = self.guild.member(7, ago(890), RAIDER)
        self.assertIn("❌ Use years", await self.served(member, "a while"))
        self.assertIn("too long", await self.served(member, "30y"))
        self.assertEqual(bot_module.MEMBER_JOIN_OVERRIDES, {})

    async def test_set_time_served_without_a_role_is_paused(self):
        self.store.migrated = True
        self.store.clocks[7] = Clock(ago(890), "x", lost_at=ago(300))
        for uid in (7, 8):  # 8 never had a clock
            member = self.guild.member(uid, ago(890))
            self.assertIn("paused", await self.served(member, "100d"))
            ctx = NS(guild=self.guild, send=AsyncMock())
            await bot_module.rank_info.callback(ctx, member)
            self.assertIn("**100** day(s) counted", ctx.send.await_args.args[0])
        self.now = NOW + timedelta(days=60)
        for member in self.guild.members:
            member.roles.append(self.guild.get_role(RAIDER))
            await bot_module.on_member_update(NS(roles=[]), member)
            self.assertEqual(self.counted(member.id), 100)

    async def test_rank_info_after_a_break(self):
        self.store.migrated = True
        self.store.clocks[7] = Clock(ago(200), "x" + ranks.BREAK_NOTE)
        ctx = NS(guild=self.guild, send=AsyncMock())
        await bot_module.rank_info.callback(ctx, self.guild.member(7, ago(400), RAIDER))
        self.assertIn("breaks not counted", ctx.send.await_args.args[0])
        self.assertIn("• Next: **rank3**", ctx.send.await_args.args[0])

    async def test_dry_run_does_not_save_admin_dates(self):
        self.store.migrated = True
        self.store.clocks[7] = Clock(ago(400), "x", lost_at=ago(50))
        bot_module.MEMBER_JOIN_OVERRIDES[7] = ago(200)
        self.guild.member(7, ago(400), RAIDER)
        with patch.object(bot_module, "RANK_DRY_RUN", True):
            await self.check()
        self.assertFalse(os.path.exists(bot_module.MEMBER_JOIN_OVERRIDES_FILE))

    async def test_dry_run_touches_nothing(self):
        trial = self.guild.member(7, ago(200), TRIAL, SQUIRE)
        self.guild.grant(7, TRIAL, ago(2))
        with patch.object(bot_module, "RANK_DRY_RUN", True):
            await self.check()
        trial.remove_roles.assert_not_called()
        self.assertFalse(os.path.exists(self.store.path))


if __name__ == "__main__":
    unittest.main()
