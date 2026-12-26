"""Run with: python3 -m unittest test_ranks"""
import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, patch

import discord

import promotion_messages
import ranks
import RoleBot as bot_module
from ranks import Clock, RoleEvent

RECRUIT, SQUIRE, KNIGHT = [rid for _, rid in ranks.ROLE_THRESHOLDS[:3]]
LEGEND = ranks.ROLE_THRESHOLDS[-1][1]
TRIAL, RAIDER = 1, 2
BOT_ID = 999
NOW = ranks.utcnow()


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

    def test_returning_trial_restarts_but_raider_keeps(self):
        old = Clock(ago(400), "x", lost_at=ago(100))
        self.assertEqual(ranks.on_gain(old, NOW, True, "y").start, NOW)
        self.assertEqual(ranks.on_gain(old, NOW, False, "y").start, ago(400))

    def test_short_gap_keeps_clock(self):
        clock = ranks.on_gain(Clock(ago(400), "x", lost_at=ago(3)), NOW, True, "y")
        self.assertEqual((clock.start, clock.lost_at), (ago(400), None))

    def test_rejoin_with_unseen_loss_restarts(self):
        self.assertEqual(ranks.on_gain(Clock(ago(400), "x"), NOW, True, "y", joined_at=ago(1)).start, NOW)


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
        self.assertEqual(set(promotion_messages.PROMOTIONS), {rid for _, rid in ranks.ROLE_THRESHOLDS})
        for colour, messages in promotion_messages.PROMOTIONS.values():
            self.assertTrue(0 <= colour <= 0xFFFFFF)
            self.assertEqual(len(set(messages)), 3)
            for text in messages:
                self.assertEqual(text.count("{name}"), 1)
                self.assertNotIn("KURWA", text.upper())
        for text in promotion_messages.PROMOTIONS[SQUIRE][1]:
            self.assertIn("water", text)

    def test_rotation(self):
        promotion_messages._unused.clear()  # Other tests may have left a half-used rotation
        for _ in range(200):
            seen = [promotion_messages.next_message(KNIGHT) for _ in range(9)]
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
        self.channel = NS(send=AsyncMock(), mention="#promotions",
                          permissions_for=lambda _: NS(embed_links=self.can_embed, send_messages=True))

    def get_role(self, role_id):
        return next((r for r in self.roles if r.id == role_id), None)

    def get_channel(self, _):
        return self.channel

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
        for name, value in {"clock_store": self.store, "_clocks_usable": True, "MEMBER_JOIN_OVERRIDES": {},
                            "RANK_DRY_RUN": False, "bot": NS(get_guild=lambda _: self.guild, user=NS(id=BOT_ID))}.items():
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

    async def test_dry_run_touches_nothing(self):
        trial = self.guild.member(7, ago(200), TRIAL, SQUIRE)
        self.guild.grant(7, TRIAL, ago(2))
        with patch.object(bot_module, "RANK_DRY_RUN", True):
            await self.check()
        trial.remove_roles.assert_not_called()
        self.assertFalse(os.path.exists(self.store.path))

    async def test_pickle_failures_do_not_delete(self):
        with patch.object(bot_module.requests, "get", side_effect=bot_module.requests.RequestException("x")):
            self.assertEqual(await bot_module.check_image_for_pickle("http://x/a.png"), (False, 0.0))
        with patch.object(bot_module.requests, "get", return_value=NS(content=b"junk", raise_for_status=lambda: None)):
            self.assertEqual(await bot_module.check_image_for_pickle("http://x/a.png"), (False, 0.0))
        pdf = NS(filename="a.pdf", content_type="application/pdf", url="u")
        self.assertEqual(await bot_module.process_message_attachments(NS(attachments=[pdf], embeds=[])), (False, []))


if __name__ == "__main__":
    unittest.main()
