"""Pickle check and message handling. Run with: python3 -m unittest"""
import asyncio
import io
import os
import tempfile
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import numpy as np
import requests
from discord.ext import commands
from PIL import Image

import messages
import pickle_model
import pickle_rules
import RoleBot as bot_module


def picture(fmt="PNG", frames=1):
    out = io.BytesIO()
    images = [Image.new("RGB", (32, 32), (i * 20, 90, 30)) for i in range(frames)]
    images[0].save(out, fmt, **({"save_all": True, "append_images": images[1:]} if frames > 1 else {}))
    return out.getvalue()


class Response:
    def __init__(self, data=b"", content_type="image/png", status=200):
        self.data, self.headers, self.status = data, {"Content-Type": content_type}, status

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(str(self.status))

    def iter_content(self, size):
        return (self.data[i:i + size] for i in range(0, len(self.data), size))


PICKLE, OLIVE = 0.99, 0.3


class Rules(unittest.TestCase):
    def test_limit(self):
        self.assertTrue(pickle_rules.is_pickle(pickle_rules.MIN_SCORE))
        self.assertFalse(pickle_rules.is_pickle(pickle_rules.MIN_SCORE - 0.01))
        self.assertFalse(pickle_rules.is_pickle(float("nan")))

    def test_model_file_matches_the_code(self):
        with patch.object(pickle_model, "ImageEncoder"):
            model = pickle_model.PickleModel(bot_module.PICKLE_MODEL_PATH)
        model.encoder.encode.return_value = np.ones((6, 512)) / np.sqrt(512)
        self.assertTrue(0 <= model.score(None) <= 1)

    def test_views_of_odd_shapes(self):
        for size in ((1, 1), (1000, 3), (300, 200)):
            self.assertEqual(len(pickle_model.views(Image.new("RGBA", size))), 6)

    def test_frames(self):
        self.assertFalse(pickle_rules.frames_are_pickle([]))
        self.assertTrue(pickle_rules.frames_are_pickle([True]))
        self.assertFalse(pickle_rules.frames_are_pickle([True, False, False, False, False]))
        self.assertTrue(pickle_rules.frames_are_pickle([True, True, False, False, False]))
        self.assertEqual(pickle_rules.sample_positions(1), [0])
        self.assertEqual(pickle_rules.sample_positions(101), [0, 25, 50, 75, 100])

    def test_wording(self):
        for text in messages.PICKLE_MESSAGES:
            self.assertEqual(text.count("{name}"), 1)
        messages._unused.clear()
        n = len(messages.PICKLE_MESSAGES)
        self.assertEqual({messages.next_pickle() for _ in range(n)}, set(messages.PICKLE_MESSAGES))

    def test_night_in_central_europe(self):
        def at(*utc):
            return bot_module._is_sleepy_time(datetime(*utc, tzinfo=timezone.utc))
        # Winter: UTC+1
        self.assertFalse(at(2026, 12, 26, 22, 59))
        self.assertTrue(at(2026, 12, 26, 23, 0))
        self.assertTrue(at(2026, 12, 27, 4, 59))
        self.assertFalse(at(2026, 12, 27, 5, 0))
        # Summer: UTC+2
        self.assertFalse(at(2026, 7, 1, 21, 59))
        self.assertTrue(at(2026, 7, 1, 22, 0))
        self.assertFalse(at(2026, 7, 2, 4, 0))


class Base(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.detector = NS(score=MagicMock(return_value=PICKLE))
        self.get = MagicMock(return_value=Response(picture()))
        self.use(bot_module, "TRAINING_SAVE_DIR", self.folder)
        self.use(bot_module, "RANK_DRY_RUN", False)
        self.use(bot_module, "BRUV_CLIP_PATH", os.path.join(self.folder, "clip.mp4"))  # Doesn't exist by default
        self.use(bot_module, "CLIP_ENABLED", True)  # Tested even while it is switched off
        self.use(bot_module, "get_pickle_detector", lambda: self.detector)
        self.use(bot_module.requests, "get", self.get)
        self.use(bot_module.bot, "process_commands", AsyncMock())

    def use(self, target, name, value):
        p = patch.object(target, name, value)
        p.start()
        self.addCleanup(p.stop)

    def message(self, *attachments, embeds=(), channel_id=bot_module.COOKING_CHANNEL_ID, author_id=5, embed_links=True):
        channel = NS(id=channel_id, name="c", send=AsyncMock(), guild=NS(me=object()),
                     permissions_for=lambda _: NS(embed_links=embed_links))
        return NS(id=1, content="", channel=channel, guild=NS(id=bot_module.GUILD_ID), embeds=list(embeds),
                  author=NS(id=author_id, name="u", mention="<@5>", bot=False),
                  attachments=[NS(filename=f"{i}.x", content_type=t, url=f"https://cdn/{i}") for i, t in enumerate(attachments)],
                  delete=AsyncMock(), reply=AsyncMock())

    async def post(self, message):
        await bot_module.on_message(message)
        return message

    def assertKept(self, message):
        message.delete.assert_not_called()
        message.channel.send.assert_not_called()


class Cooking(Base):
    async def test_pickle_is_deleted_with_a_card(self):
        m = await self.post(self.message("image/png"))
        m.delete.assert_awaited_once()
        call = m.channel.send.await_args
        self.assertEqual(call.args, ("<@5>",))
        self.assertIn("<@5>", call.kwargs["embed"].description)
        self.assertIn("99%", call.kwargs["embed"].footer.text)

    async def test_switched_off_leaves_everything_alone(self):
        self.use(bot_module, "CLIP_ENABLED", False)
        self.assertKept(await self.post(self.message("image/png")))
        self.get.assert_not_called()

    async def test_plain_text_without_embed_permission(self):
        m = await self.post(self.message("image/png", embed_links=False))
        self.assertIn("<@5>", m.channel.send.await_args.args[0])

    async def test_olives_are_kept(self):
        self.detector.score.return_value = OLIVE
        self.assertKept(await self.post(self.message("image/png")))

    async def test_every_failure_keeps_the_message(self):
        failures = {
            "timeout": {"side_effect": requests.ReadTimeout()},
            "no connection": {"side_effect": requests.ConnectionError()},
            "gone": {"return_value": Response(status=404)},
            "empty": {"return_value": Response(b"")},
            "broken image": {"return_value": Response(picture()[:40])},
            "web page": {"return_value": Response(b"<html>", "text/html")},
            "broken video": {"return_value": Response(b"junk", "video/mp4")},
            "too big": {"return_value": Response(b"x" * (bot_module.MAX_DOWNLOAD_BYTES + 1))},
        }
        for name, behaviour in failures.items():
            with self.subTest(name), patch.object(bot_module.requests, "get", MagicMock(**behaviour)):
                self.assertKept(await self.post(self.message("image/png")))
        self.detector.score.assert_not_called()

    async def test_detector_problems_keep_the_message(self):
        self.detector.score.side_effect = RuntimeError("boom")
        self.assertKept(await self.post(self.message("image/png")))
        self.detector = None
        self.assertKept(await self.post(self.message("image/png")))

    async def test_one_failed_download_is_retried(self):
        self.get.side_effect = [requests.ReadTimeout(), Response(picture())]
        (await self.post(self.message("image/png"))).delete.assert_awaited_once()

    async def test_one_unchecked_or_clean_image_keeps_the_whole_message(self):
        self.get.side_effect = [Response(picture()), Response(status=404), Response(status=404)]
        self.assertKept(await self.post(self.message("image/png", "image/png")))
        self.get.side_effect = None
        self.detector.score.side_effect = [PICKLE, OLIVE]
        self.assertKept(await self.post(self.message("image/png", "image/png")))

    async def test_text_files_and_other_channels_are_ignored(self):
        self.assertKept(await self.post(self.message()))
        self.assertKept(await self.post(self.message("application/pdf", None)))
        self.assertKept(await self.post(self.message("image/png", channel_id=1)))
        self.get.assert_not_called()

    async def test_gif_needs_two_pickle_frames(self):
        self.get.return_value = Response(picture("GIF", 9), "image/gif")
        self.detector.score.side_effect = [PICKLE] + [OLIVE] * 4
        self.assertKept(await self.post(self.message("image/gif")))
        self.detector.score.side_effect = [OLIVE, PICKLE, PICKLE, OLIVE, OLIVE]
        (await self.post(self.message("image/gif"))).delete.assert_awaited_once()

    async def test_video_is_really_read(self):
        import cv2
        path = os.path.join(self.folder, "v.mp4")
        out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
        for i in range(20):
            out.write(np.full((64, 64, 3), i * 10, np.uint8))
        out.release()
        with open(path, "rb") as f:
            self.get.return_value = Response(f.read(), "video/mp4")
        (await self.post(self.message("video/mp4"))).delete.assert_awaited_once()
        self.assertEqual(self.detector.score.call_count, 5)

    async def test_previews_only_use_discords_copy(self):
        embed = discord.Embed.from_dict({"thumbnail": {"url": "http://localhost:5432/x", "proxy_url": "https://proxy/x"},
                                         "video": {"url": "http://169.254.169.254/"}})
        (await self.post(self.message(embeds=[embed]))).delete.assert_awaited_once()
        self.assertEqual([c.args[0] for c in self.get.call_args_list], ["https://proxy/x"])

    async def test_preview_added_later(self):
        embed = discord.Embed.from_dict({"thumbnail": {"url": "https://t/x", "proxy_url": "https://proxy/x"}})
        before, after = self.message(), self.message(embeds=[embed])
        await bot_module.on_message_edit(before, after)
        after.delete.assert_awaited_once()
        again = self.message(embeds=[embed])
        await bot_module.on_message_edit(after, again)
        self.assertKept(again)

    async def test_already_deleted_message_is_not_announced(self):
        m = self.message("image/png")
        m.delete.side_effect = discord.NotFound(MagicMock(status=404, reason="x"), "x")
        await self.post(m)
        m.channel.send.assert_not_called()

    async def test_own_guesses_are_saved_as_unreviewed(self):
        await self.post(self.message("image/png"))
        self.assertEqual(os.listdir(self.folder), ["unreviewed"])

    async def test_slow_download_does_not_block_the_bot(self):
        import time
        self.get.side_effect = lambda *a, **k: time.sleep(0.3) or Response(picture())
        task = asyncio.create_task(self.post(self.message("image/png")))
        ticks = 0
        while not task.done():
            await asyncio.sleep(0.01)
            ticks += 1
        self.assertGreater(ticks, 10)


class Others(Base):
    async def sleepy(self, night, **kwargs):
        with patch.object(bot_module, "_is_sleepy_time", lambda: night):
            return await self.post(self.message(**{"author_id": bot_module.SLEEPY_USER_ID, **kwargs}))

    async def test_sleepy_reply_only_at_night(self):
        (await self.sleepy(False)).reply.assert_not_called()
        for channel_id in (bot_module.PROMOTION_CHANNEL_ID, bot_module.COOKING_CHANNEL_ID, 3):
            m = await self.sleepy(True, channel_id=channel_id)
            m.reply.assert_awaited_once_with(bot_module.SLEEPY_MESSAGE)
            m.delete.assert_not_called()
        (await self.sleepy(True, author_id=5)).reply.assert_not_called()

    async def test_sleepy_reply_without_permission_is_harmless(self):
        m = self.message(author_id=bot_module.SLEEPY_USER_ID)
        m.reply.side_effect = discord.Forbidden(MagicMock(status=403, reason="x"), "x")
        with patch.object(bot_module, "_is_sleepy_time", lambda: True):
            await self.post(m)
        bot_module.bot.process_commands.assert_awaited_once()

    async def bruv(self, day, hour, **kwargs):
        now = datetime(2026, 6, day, hour, tzinfo=bot_module.ranks.TIMEZONE)
        m = self.message(author_id=bot_module.BRUV_USER_ID, **kwargs)
        with patch.object(bot_module.ranks, "utcnow", lambda: now):
            return await self.post(m)

    async def test_bruv_reply_once_a_day(self):
        self.use(bot_module, "_bruv_replied_on", None)
        for day, channel_id in ((15, bot_module.PROMOTION_CHANNEL_ID), (16, bot_module.COOKING_CHANNEL_ID), (17, 3)):
            m = await self.bruv(day, 0, channel_id=channel_id)
            m.reply.assert_awaited_once_with(bot_module.BRUV_MESSAGE)
            (await self.bruv(day, 23)).reply.assert_not_called()
        (await self.post(self.message(author_id=5))).reply.assert_not_called()

    async def test_bruv_reply_has_the_clip(self):
        self.use(bot_module, "_bruv_replied_on", None)
        with open(bot_module.BRUV_CLIP_PATH, "wb") as f:
            f.write(b"clip")
        m = await self.bruv(15, 12)
        self.assertEqual(m.reply.await_args.args, (bot_module.BRUV_MESSAGE,))
        self.assertEqual(m.reply.await_args.kwargs["file"].filename, "clip.mp4")

        m = self.message(author_id=bot_module.BRUV_USER_ID)
        m.reply.side_effect = [discord.Forbidden(MagicMock(status=403, reason="x"), "no files here"), None]
        self.use(bot_module, "_bruv_replied_on", None)
        await self.post(m)
        self.assertEqual(m.reply.await_args.kwargs, {})  # Only the text, and that counts for today
        self.assertIsNotNone(bot_module._bruv_replied_on)

    async def test_bruv_reply_without_permission_is_harmless(self):
        self.use(bot_module, "_bruv_replied_on", None)
        m = self.message(author_id=bot_module.BRUV_USER_ID)
        m.reply.side_effect = discord.Forbidden(MagicMock(status=403, reason="x"), "x")
        await self.post(m)
        bot_module.bot.process_commands.assert_awaited_once()
        m = await self.post(self.message(author_id=bot_module.BRUV_USER_ID))  # That one didn't count
        m.reply.assert_awaited_once()

    async def test_commands_only_in_our_server(self):
        self.assertTrue(await bot_module._only_in_our_server(NS(guild=NS(id=bot_module.GUILD_ID))))
        self.assertFalse(await bot_module._only_in_our_server(NS(guild=NS(id=1))))
        self.assertFalse(await bot_module._only_in_our_server(NS(guild=None)))

    async def test_command_errors_get_an_answer(self):
        ctx = NS(guild=NS(id=bot_module.GUILD_ID), send=AsyncMock(), command=bot_module.rank_info)
        await bot_module.on_command_error(ctx, commands.MissingPermissions(["administrator"]))
        self.assertIn("Only admins", ctx.send.await_args.args[0])
        await bot_module.on_command_error(ctx, commands.MemberNotFound("bob"))
        self.assertIn("Usage: `!rank_info", ctx.send.await_args.args[0])
        ctx.send.reset_mock()
        await bot_module.on_command_error(ctx, commands.CommandNotFound())
        ctx.send.assert_not_called()

    async def test_test_pickle_deletes_nothing(self):
        m = self.message("image/png")
        ctx = MagicMock(message=m, send=AsyncMock())
        await bot_module.test_pickle.callback(ctx)
        self.assertIn("**deleted**", ctx.send.await_args.args[0])
        with patch.object(bot_module.requests, "get", MagicMock(side_effect=requests.ReadTimeout())):
            await bot_module.test_pickle.callback(ctx)
        self.assertIn("could not be checked", ctx.send.await_args.args[0])
        m.delete.assert_not_called()


if __name__ == "__main__":
    unittest.main()
