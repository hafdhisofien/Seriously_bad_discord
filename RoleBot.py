import discord
import os
import io
import tempfile
import threading

# Load .env so DISCORD_TOKEN and GEMINI_API_KEY are available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
import asyncio
import json
import random
from dataclasses import dataclass
from discord.ext import commands, tasks
from datetime import datetime, time, timedelta, timezone
from PIL import Image
import requests

import messages
import pickle_model
import pickle_rules
import ranks
from ranks import ROLE_THRESHOLDS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# RANK_DRY_RUN=1: log what the rank check would change, then exit. Changes nothing.
RANK_DRY_RUN = os.environ.get("RANK_DRY_RUN") == "1"

intents = discord.Intents.default()
intents.members = True
intents.message_content = True  
bot = commands.Bot(command_prefix='!', intents=intents)

GUILD_ID = 1014861739780755519
PROMOTION_CHANNEL_ID = 1020680595757596802
COOKING_CHANNEL_ID = 1451575975035801744  # Channel where pickle images are BANNED

# Pickle detection: pickle_model.py scores an image, pickle_rules.py decides what counts as a pickle
CLIP_ENABLED = False  # Turned off for now. True turns the cooking channel check back on
PICKLE_MODEL_PATH = os.path.join(BASE_DIR, "pickle_model.npz")
MAX_DOWNLOAD_BYTES = 30 * 1024 * 1024  # Bigger files are left alone, so they can't fill the memory

# Save images for future offline training. The bot's own guesses go to "unreviewed":
# check them by hand before training, or it learns from its own mistakes.
SAVE_IMAGES_FOR_TRAINING = True
TRAINING_SAVE_DIR = os.path.join(BASE_DIR, "WhatAPickle/data/discord_collected")

# Global for lazy-loaded detector
pickle_detector = None
_detector_lock = threading.Lock()
_scoring_lock = threading.Lock()  # One image at a time, to go easy on the shared server

# Umor emoji ping: when :Umor: is used, ping this user in the same channel
UMOR_EMOJI_ID = "1472933034398318614"
UMOR_USER_ID = 359397805682589698

# When this user posts anywhere in the server at night, tell them to go to sleep
SLEEPY_USER_ID = 239089586964267008
SLEEPY_MESSAGE = "go to sleep lil bro"
SLEEPY_HOURS = range(0, 6)  # From midnight until 06:00

# The first message of the day from this user, anywhere in the server, gets this reply
BRUV_USER_ID = 138995976202354688
BRUV_MESSAGE = "shut up bruv"
BRUV_CLIP_PATH = os.path.join(BASE_DIR, "shut up bruv.mp4")  # Not in git. Without it, only the text is sent
_bruv_replied_on = None  # German date of the last reply. A restart forgets it


def _is_sleepy_time(now: datetime | None = None) -> bool:
    return (now or ranks.utcnow()).astimezone(ranks.TIMEZONE).hour in SLEEPY_HOURS


# Ranking only applies to members holding one of these roles.
# Matched case-insensitively by role name so it survives role ID changes.
TRIAL_ROLE_NAME = "trial"
CHECKED_ROLE_NAMES = {TRIAL_ROLE_NAME, "raider", "retail raider", "forever raider"}


def _get_checked_roles(guild: discord.Guild) -> list[discord.Role]:
    """Return the guild roles that make a member eligible for ranking."""
    return [role for role in guild.roles if role.name.strip().lower() in CHECKED_ROLE_NAMES]


def _held_checked_ids(member: discord.Member) -> set[int]:
    """IDs of the Trial/Raider roles this member holds."""
    return {role.id for role in _get_checked_roles(member.guild)} & {role.id for role in member.roles}


def _trial_ids(guild: discord.Guild) -> set[int]:
    return {role.id for role in guild.roles if role.name.strip().lower() == TRIAL_ROLE_NAME}


def _is_trial(member: discord.Member) -> bool:
    """True if the member holds Trial, even alongside a team role such as Forever Raider."""
    return bool(_held_checked_ids(member) & _trial_ids(member.guild))


START_DATE = datetime(2023, 12, 30, tzinfo=timezone.utc)

# Per-user promotion start overrides (user_id -> ISO date string).
# Used when someone lurked before becoming a guild member; promotion time counts from override date.
MEMBER_JOIN_OVERRIDES_FILE = os.path.join(BASE_DIR, "member_join_overrides.json")
MEMBER_JOIN_OVERRIDES: dict[int, datetime] = {}


def _load_member_join_overrides() -> None:
    """Load persisted overrides from disk into MEMBER_JOIN_OVERRIDES."""
    if not os.path.exists(MEMBER_JOIN_OVERRIDES_FILE):
        return
    try:
        with open(MEMBER_JOIN_OVERRIDES_FILE, encoding="utf-8") as f:
            raw = json.load(f)
        for user_id_str, date_str in raw.items():
            MEMBER_JOIN_OVERRIDES[int(user_id_str)] = datetime.fromisoformat(date_str)
    except (OSError, json.JSONDecodeError, ValueError) as e:
        print(f"⚠️ Could not load {MEMBER_JOIN_OVERRIDES_FILE}: {e}")


def _save_member_join_overrides() -> None:
    """Persist MEMBER_JOIN_OVERRIDES to disk."""
    if RANK_DRY_RUN:
        return
    raw = {str(uid): dt.isoformat() for uid, dt in MEMBER_JOIN_OVERRIDES.items()}
    with open(MEMBER_JOIN_OVERRIDES_FILE, "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2)


_load_member_join_overrides()

# When each member first got Trial/Raider. An override above always wins over this.
clock_store = ranks.ClockStore(os.path.join(BASE_DIR, "member_clocks.json"))
try:
    clock_store.load()
    _clocks_usable = True
except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
    _clocks_usable = False
    print(f"❌ Could not read {clock_store.path}: {e}. Ranking is OFF until it is repaired.")

_process_started = ranks.utcnow()  # Role changes after this are seen live

# Held for every clock or rank change, so the daily check and live events can't interleave
_rank_lock = asyncio.Lock()

# Someone who loses Trial/Raider keeps their rank this long, in case it was a misclick or a role swap
ROLE_LOSS_WAIT_SECONDS = 5 * 60
_pending_losses: set[asyncio.Task] = set()  # Python may drop a task that nothing refers to

RANK_CHECK_TRIES = 6  # If Discord has problems at the promotion hour, try again
RANK_CHECK_RETRY_SECONDS = 10 * 60


def _save_clocks() -> None:
    if not RANK_DRY_RUN:
        clock_store.save()


def _clock_for(member: discord.Member) -> tuple[datetime, str] | None:
    """(promotion clock start, where it came from), or None if unknown."""
    override = MEMBER_JOIN_OVERRIDES.get(member.id)
    if override is not None:
        return override, "set by an admin, later breaks not counted"
    clock = clock_store.clocks.get(member.id)
    return (clock.start, clock.source) if clock else None


def _rank_before_loss(member: discord.Member, when: datetime) -> int:
    """
    rank_index of the rank this member had, or had earned if an admin took it just before.
    Needs the member as they were before losing Trial/Raider.
    """
    held = max(map(ranks.rank_index, _held_rank_ids(member)), default=-1)
    clock = _clock_for(member)
    if clock is None or not _held_checked_ids(member):
        return held
    return max(held, ranks.rank_index(ranks.rank_for(ranks.days_served(clock[0], when), _is_trial(member))))


async def _fetch_role_events(guild: discord.Guild) -> dict[int, list[ranks.RoleEvent]] | None:
    """Trial/Raider role changes per member from the audit log, or None if it can't be read."""
    checked = {role.id for role in _get_checked_roles(guild)}
    rank_ids = {role_id for _, role_id in ROLE_THRESHOLDS}
    events: dict[int, list[ranks.RoleEvent]] = {}
    try:
        async for entry in guild.audit_logs(
            action=discord.AuditLogAction.member_role_update,
            after=ranks.utcnow() - ranks.AUDIT_WINDOW,
            limit=None,
        ):
            added = {r.id for r in getattr(entry.after, "roles", [])}
            removed = {r.id for r in getattr(entry.before, "roles", [])}
            if entry.target is not None and (added | removed) & (checked | rank_ids):
                events.setdefault(entry.target.id, []).append(ranks.RoleEvent(
                    entry.created_at, added & checked, removed & checked,
                    added & rank_ids, removed & rank_ids, manual=entry.user_id != bot.user.id,
                ))
    except discord.Forbidden:
        print("⚠️ The bot needs the View Audit Log permission. Until then no ranks are changed.")
        return None
    except discord.HTTPException as e:
        print(f"⚠️ Could not read the audit log, will retry at the next check: {e}")
        return None
    return events


def _held_rank_ids(member: discord.Member) -> set[int]:
    return {role_id for _, role_id in ROLE_THRESHOLDS} & {role.id for role in member.roles}


def _sync_manual_ranks(guild: discord.Guild, events: dict[int, list[ranks.RoleEvent]]) -> None:
    """Note ranks that were given or taken by hand, so the bot leaves them alone."""
    store = clock_store
    for member in guild.members:
        if member.bot:
            continue
        manual = ranks.manual_rank(
            events.get(member.id, []), _held_checked_ids(member), _held_rank_ids(member),
            store.manual.get(member.id), store.audit_seen,
        )
        if manual is None:
            store.manual.pop(member.id, None)
        else:
            store.manual[member.id] = manual
    newest = [e.when for member_events in events.values() for e in member_events]
    if newest:
        store.audit_seen = max(newest + ([store.audit_seen] if store.audit_seen else []))


async def _sync_from_audit_log(guild: discord.Guild) -> bool:
    """
    Refresh the manual ranks. False means the audit log can't be read; ranks must then be
    left alone, because a manual change could be undone without knowing it.
    """
    events = await _fetch_role_events(guild)
    if events is None:
        return False
    _sync_manual_ranks(guild, events)
    _save_clocks()
    return True


def _pause_override(user_id: int, known: ranks.Clock, events: list[ranks.RoleEvent], held: set[int],
                    now: datetime) -> None:
    """Breaks don't count for a start date set by an admin either. It never restarts, not even for a Trial."""
    start = MEMBER_JOIN_OVERRIDES.get(user_id)
    if start is None:
        return
    clock = ranks.replay(events, held, set(), ranks.Clock(start, "", known.lost_at))
    moved = ranks.after_break(clock.start, clock.lost_at, now)
    if moved != start:
        MEMBER_JOIN_OVERRIDES[user_id] = moved
        _save_member_join_overrides()


async def _sync_clocks(guild: discord.Guild) -> bool:
    """
    Bring clocks and manual ranks up to date, including changes made while the bot was offline.
    Returns False, with nothing changed, if the audit log can't be read.
    """
    events = await _fetch_role_events(guild)
    if events is None:
        return False

    now = ranks.utcnow()
    store = clock_store
    holders = {m.id: m for m in guild.members if not m.bot and _held_checked_ids(m)}

    first_run = not store.migrated
    if first_run:
        for member in holders.values():
            if not _is_trial(member):
                # Existing Raiders keep the clock they have always had
                store.clocks[member.id] = ranks.Clock(
                    max(member.joined_at or now, START_DATE), "Discord join date"
                )
        store.migrated = True

    if guild.chunked:  # Otherwise absent members may just not be loaded
        for user_id, clock in list(store.clocks.items()):
            if user_id not in holders:
                # Lost while the bot was offline: the audit log knows when, unless they left the server
                lost = [e.when for e in events.get(user_id, []) if e.removed and e.when > (store.audit_seen or clock.start)]
                member = guild.get_member(user_id)
                store.clocks[user_id] = ranks.on_loss(
                    clock, max(lost) if lost and member else now,
                    (_rank_before_loss(member, now) if member and _held_rank_ids(member) else None),
                )

    trial_ids = _trial_ids(guild)
    for member in holders.values():
        known = store.clocks.get(member.id)
        held = _held_checked_ids(member)
        mine = events.get(member.id, [])
        if known is not None and known.lost_at is None:
            # Maybe they lost the role and got it back while the bot was offline
            mine = [e for e in mine if store.audit_seen and store.audit_seen < e.when < _process_started]
            clock = ranks.replay(mine, held, trial_ids, known)
            if clock.lost_at is None:
                store.clocks[member.id] = clock
                _pause_override(member.id, known, mine, held, now)
            continue
        mine = [e for e in mine if known is None or e.when > known.lost_at]
        clock = ranks.replay(mine, held, trial_ids, known)
        if clock is None and first_run:
            start = max(member.joined_at or now, now - ranks.AUDIT_WINDOW)
            clock = ranks.Clock(start, "estimated: role is older than the audit log")
            print(
                f"⚠️ {member.name} ({member.id}) got Trial before the audit log begins. Using "
                f"{start.date()}. Correct it with !set_member_start if needed."
            )
        elif clock is None or clock.lost_at is not None:
            clock = ranks.on_gain(clock, now, _is_trial(member), "first seen by daily check")
        store.clocks[member.id] = clock
        if known is not None:
            _pause_override(member.id, known, mine, held, now)

    _sync_manual_ranks(guild, events)
    _save_clocks()
    return True


# ========== WHATAPICKLE DETECTOR ==========

def get_pickle_detector():
    """The pickle model, loaded on first use. None if it can't be loaded."""
    global pickle_detector
    with _detector_lock:  # Loading it twice at once would need twice the memory
        if pickle_detector is None:
            try:
                print("🔄 Loading the pickle detector...")
                pickle_detector = pickle_model.PickleModel(PICKLE_MODEL_PATH)
                print("✅ Pickle detector loaded")
            except Exception as e:
                print(f"❌ Could not load the pickle detector: {e}")
        return pickle_detector


def unload_pickle_detector():
    """Unload detector to free memory."""
    global pickle_detector
    if pickle_detector is not None:
        pickle_detector = None
        print("🗑️ Pickle detector unloaded")


def _save_frame_for_training_sync(frame_pil, is_pickle: bool, reviewed: bool):
    """Run in thread: save one image with a unique filename, sorted by label."""
    import hashlib
    parts = [] if reviewed else ["unreviewed"]
    out_dir = os.path.join(TRAINING_SAVE_DIR, *parts, "pickle" if is_pickle else "non_pickle")
    os.makedirs(out_dir, exist_ok=True)
    raw = io.BytesIO()
    frame_pil.save(raw, format="JPEG", quality=90)
    raw = raw.getvalue()
    name = f"discord_{ranks.utcnow():%Y%m%d_%H%M%S}_{hashlib.sha256(raw).hexdigest()[:8]}.jpg"
    path = os.path.join(out_dir, name)
    with open(path, "wb") as f:
        f.write(raw)
    print(f"💾 Saved for training: {path}")


class MediaError(Exception):
    """The image or video could not be fetched or read."""


@dataclass
class PickleCheck:
    """Result for one image or video. checked=False means it could not be judged, so it is kept."""
    name: str
    checked: bool
    is_pickle: bool = False
    score: float = 0.0


def _download_sync(url: str) -> tuple[bytes, str]:
    """Run in thread: (content, content type). Tries twice, since Discord's file server sometimes times out."""
    for attempt in range(2):
        try:
            with requests.get(url, timeout=10, stream=True) as response:
                response.raise_for_status()
                data = bytearray()
                for chunk in response.iter_content(64 * 1024):
                    data += chunk
                    if len(data) > MAX_DOWNLOAD_BYTES:
                        raise MediaError("file is too big")
                return bytes(data), response.headers.get("Content-Type", "").lower()
        except requests.RequestException as e:
            if attempt == 1:
                raise MediaError(f"download failed: {type(e).__name__}") from e


def _video_frames(data: bytes) -> list[Image.Image]:
    import cv2
    frames = []
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "clip.mp4")
        with open(path, "wb") as f:
            f.write(data)
        clip = cv2.VideoCapture(path)
        try:
            for position in pickle_rules.sample_positions(int(clip.get(cv2.CAP_PROP_FRAME_COUNT))):
                clip.set(cv2.CAP_PROP_POS_FRAMES, position)
                ok, frame = clip.read()
                if ok:
                    frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        finally:
            clip.release()
    return frames


def _load_frames_sync(url: str) -> list[Image.Image]:
    """Run in thread: the image, or frames spread over a GIF or video. Raises MediaError if there are none."""
    data, content_type = _download_sync(url)
    try:
        if content_type.startswith("video/"):
            frames = _video_frames(data)
        else:
            image = Image.open(io.BytesIO(data))
            frames = []
            for position in pickle_rules.sample_positions(getattr(image, "n_frames", 1)):
                image.seek(position)
                frames.append(image.convert("RGB"))
    except Exception as e:
        raise MediaError(f"cannot be read: {type(e).__name__}") from e
    if not frames:
        raise MediaError("no frames")
    return frames


def _check_url_sync(name: str, url: str) -> PickleCheck:
    """Run in thread, so a slow download or check never holds up the rest of the bot."""
    frames = _load_frames_sync(url)
    detector = get_pickle_detector()
    if detector is None:
        raise MediaError("the pickle detector is not available")

    with _scoring_lock:
        scores = [detector.score(frame) for frame in frames]
    verdicts = [pickle_rules.is_pickle(score) for score in scores]
    is_pickle = pickle_rules.frames_are_pickle(verdicts)
    best = scores.index(max(scores))
    check = PickleCheck(name, True, is_pickle, scores[best])
    print(f"🔍 {name}: score {check.score:.0%}, {sum(verdicts)} of {len(frames)} frame(s) | Pickle: {is_pickle}")

    if SAVE_IMAGES_FOR_TRAINING:
        try:
            _save_frame_for_training_sync(frames[best], is_pickle, reviewed=False)
        except OSError as e:
            print(f"⚠️ Could not save a training image: {e}")
    return check


async def check_for_pickle(name: str, urls: list[str]) -> PickleCheck:
    """
    Check one picture or clip, given its URLs in order of preference; the first readable one counts.
    Any problem gives checked=False. An image that could not be judged is never called a pickle.
    """
    for url in urls:
        try:
            return await asyncio.to_thread(_check_url_sync, name, url)
        except MediaError as e:
            print(f"⚠️ {name} not checked: {e}")
        except Exception as e:
            print(f"⚠️ {name} not checked: {type(e).__name__}: {e}")
    return PickleCheck(name, checked=False)


def _media_in_message(message) -> list[tuple[str, list[str]]]:
    """(name, URLs to try) for every image or video in a message, including GIF picker and link previews."""
    media = []
    for att in message.attachments:
        if (att.content_type or "").startswith(("image/", "video/")):
            media.append((att.filename, [att.url]))
    for embed in message.embeds:
        # Only Discord's own copies: the original link could point anywhere, even inside our server
        urls = [part.proxy_url for part in (embed.video, embed.image, embed.thumbnail) if part and part.proxy_url]
        if urls:
            media.append(("link preview", urls))
    return media


async def check_message_for_pickles(message) -> tuple[bool, list[PickleCheck]]:
    """(delete it?, results). Only True if every image was checked and every one is a pickle."""
    checks = [await check_for_pickle(name, urls) for name, urls in _media_in_message(message)]
    return bool(checks) and all(c.checked and c.is_pickle for c in checks), checks


async def _handle_cooking_message(message) -> None:
    """Delete pickles from the cooking channel and say so."""
    if not CLIP_ENABLED or message.channel.id != COOKING_CHANNEL_ID:
        return
    delete, checks = await check_message_for_pickles(message)
    if not delete:
        return
    try:
        await message.delete()
    except discord.NotFound:
        return  # Already gone
    except discord.HTTPException as e:
        print(f"❌ Could not delete a pickle from {message.author.name}: {e}")
        return

    print(f"🥒 Deleted a pickle from {message.author.name}")
    card = discord.Embed(
        title="🥒 Pickle removed",
        description=messages.next_pickle().replace("{name}", message.author.mention),
        colour=messages.PICKLE_COLOUR,
    )
    certainty = min(c.score for c in checks)
    card.set_footer(text=f"Pickle certainty: {certainty:.0%} · Not a pickle? Tell an officer.")
    try:
        await _send_card(message.channel, message.author.mention, card)
    except discord.HTTPException as e:
        print(f"⚠️ Could not post the pickle message: {e}")


async def _send_card(channel, mention: str, card: discord.Embed) -> None:
    """Post a card and ping the member, or post its text if cards aren't allowed there."""
    if channel.permissions_for(channel.guild.me).embed_links:
        # Mentions inside a card don't ping, so the member is also named outside it
        await channel.send(mention, embed=card)
    else:
        await channel.send(card.description)


@bot.event
async def on_ready():
    print(f'{bot.user} is online and watching for promotions.')
    if RANK_DRY_RUN:
        print("DRY RUN: no roles, messages or files will be changed.")
        try:
            await _startup_rank_check()
        finally:
            await bot.close()
        return

    # Set bot nickname to SBbot on the main guild
    guild = bot.get_guild(GUILD_ID)
    if guild:
        try:
            await guild.me.edit(nick="SBbot")
        except discord.Forbidden:
            print("❌ Missing permission to change bot nickname.")
        except Exception as e:
            print(f"⚠️ Error setting bot nickname: {e}")
    
    # Start update_roles task only if not already running
    if not update_roles.is_running():
        update_roles.start()
        await _startup_rank_check()

    # Preload pickle detector in background so first image doesn't block the bot
    if CLIP_ENABLED:
        async def _preload_detector():
            try:
                await asyncio.to_thread(get_pickle_detector)
            except Exception as e:
                print(f"⚠️ Preload detector: {e}")
        asyncio.create_task(_preload_detector())

@bot.event
async def on_member_update(before, after):
    """Start or stop a member's clock when their Trial/Raider roles change, and rank them on a gain."""
    guild = after.guild
    if RANK_DRY_RUN or guild.id != GUILD_ID or after.bot:
        return

    checked = {role.id for role in _get_checked_roles(guild)}
    held_before = checked & {role.id for role in before.roles}
    held_after = checked & {role.id for role in after.roles}
    if held_before == held_after:
        return

    now = ranks.utcnow()
    async with _rank_lock:
        # Before the first daily check there are no clocks yet; that check picks this member up.
        if not _clocks_usable or not clock_store.migrated:
            return
        try:
            clock = clock_store.clocks.get(after.id)
            if held_after and not held_before:
                clock_store.clocks[after.id] = ranks.on_gain(
                    clock, now, bool(held_after & _trial_ids(guild)), "role given", after.joined_at
                )
                if clock is not None:
                    _pause_override(after.id, clock, [], held_after, now)
                _save_clocks()
            elif held_before and not held_after and clock is not None:
                clock_store.clocks[after.id] = ranks.on_loss(clock, now, _rank_before_loss(before, now))
                _save_clocks()
            if held_before and not held_after:
                task = asyncio.create_task(_remove_rank_after_wait(after.id))
                _pending_losses.add(task)
                task.add_done_callback(_pending_losses.discard)

            if held_after - held_before and await _sync_from_audit_log(guild):
                await _apply_roles_for_member(after, guild, guild.get_channel(PROMOTION_CHANNEL_ID))
        except discord.Forbidden:
            print(f"❌ Missing permissions to update roles for {after.name}")
        except Exception as e:
            print(f"⚠️ Error updating roles for {after.name}: {e}")


async def _remove_rank_after_wait(member_id: int) -> None:
    """Take the rank of someone who lost Trial/Raider, unless they got a role back in the meantime."""
    await asyncio.sleep(ROLE_LOSS_WAIT_SECONDS)
    async with _rank_lock:
        guild = bot.get_guild(GUILD_ID)  # Looked up now: a reconnect replaces the old one
        member = guild.get_member(member_id) if guild else None
        if member is None or _held_checked_ids(member):
            return
        try:
            if await _sync_from_audit_log(guild):
                await _apply_roles_for_member(member, guild, None)
        except Exception as e:
            print(f"⚠️ Could not remove the rank of {member.name}, will retry at the next rank check: {e}")


@bot.event
async def on_member_remove(member):
    """Leaving the server loses every role, so the clock stops too."""
    if RANK_DRY_RUN or member.guild.id != GUILD_ID:
        return
    async with _rank_lock:
        clock = clock_store.clocks.get(member.id)
        if not _clocks_usable or clock is None:
            return
        now = ranks.utcnow()
        clock_store.clocks[member.id] = ranks.on_loss(clock, now, _rank_before_loss(member, now))
        try:
            _save_clocks()
        except OSError as e:
            print(f"⚠️ Could not save {clock_store.path}: {e}")


async def _reply_with_clip(message, text: str, clip_path: str) -> None:
    """Reply with the text and the clip, or only the text if the clip can't be sent."""
    if os.path.exists(clip_path):
        try:
            await message.reply(text, file=discord.File(clip_path))
            return
        except discord.HTTPException as e:
            print(f"⚠️ Could not send {os.path.basename(clip_path)}, sending only the text: {e}")
    await message.reply(text)


@bot.event
async def on_message(message):
    global _bruv_replied_on
    if RANK_DRY_RUN:
        return

    # Ignore messages from bots
    if message.author.bot:
        await bot.process_commands(message)
        return

    # Tell the sleepy one to go to bed when they post at night
    if message.guild is not None and message.author.id == SLEEPY_USER_ID and _is_sleepy_time():
        try:
            await message.reply(SLEEPY_MESSAGE)
        except discord.Forbidden:
            print(f"❌ Missing permissions to reply in #{message.channel.name}")
        except Exception as e:
            print(f"⚠️ Error sending sleepy reply: {e}")

    today = ranks.local_date(ranks.utcnow())
    if message.guild is not None and message.author.id == BRUV_USER_ID and _bruv_replied_on != today:
        previous, _bruv_replied_on = _bruv_replied_on, today  # Set first, so two quick messages get one reply
        try:
            await _reply_with_clip(message, BRUV_MESSAGE, BRUV_CLIP_PATH)
        except discord.Forbidden:
            _bruv_replied_on = previous  # Try again at their next message
            print(f"❌ Missing permissions to reply in #{message.channel.name}")
        except Exception as e:
            _bruv_replied_on = previous
            print(f"⚠️ Error sending bruv reply: {e}")

    # When :Umor: emoji is used, ping Umor in this channel
    if UMOR_EMOJI_ID in message.content:
        try:
            await message.channel.send(f"<@{UMOR_USER_ID}> GET OVER HERE")
        except discord.Forbidden:
            print(f"❌ Missing permissions to send message in #{message.channel.name}")
        except Exception as e:
            print(f"⚠️ Error sending Umor ping: {e}")

    # Commands first, so they never wait for an image check
    await bot.process_commands(message)
    await _handle_cooking_message(message)


@bot.event
async def on_message_edit(before, after):
    """Discord often adds the preview of a GIF or link a moment after the message, as an edit."""
    if RANK_DRY_RUN or after.author.bot:
        return
    if after.embeds and not before.embeds:
        await _handle_cooking_message(after)


@bot.check
async def _only_in_our_server(ctx) -> bool:
    """Being an admin of some other server must not give access to this bot's commands."""
    return ctx.guild is not None and ctx.guild.id == GUILD_ID


@bot.event
async def on_command_error(ctx, error):
    """Say what went wrong instead of staying silent."""
    if isinstance(error, commands.CommandNotFound) or ctx.guild is None or ctx.guild.id != GUILD_ID:
        return
    if isinstance(error, commands.MissingPermissions):
        reply = "❌ Only admins can use this command."
    elif isinstance(error, commands.UserInputError):
        reply = f"❌ {error}\nUsage: `!{ctx.command.qualified_name} {ctx.command.signature}`"
    else:
        print(f"⚠️ Error in !{ctx.command}: {error}")
        reply = "❌ Something went wrong. Details are in the bot's log."
    try:
        await ctx.send(reply, allowed_mentions=discord.AllowedMentions.none())
    except discord.HTTPException:
        pass


async def _run_rank_check(hold_promotions: bool = False) -> bool:
    """Sync every clock, then set every member's rank. False if it's worth trying again."""
    guild = bot.get_guild(GUILD_ID)
    if not guild:
        print("⚠️ Guild not found — skipping rank updates.")
        return False
    if not _clocks_usable:
        print(f"❌ {clock_store.path} is unreadable — skipping rank updates.")
        return True
    if not _get_checked_roles(guild):
        print("⚠️ No Trial/Raider roles found — skipping rank updates.")
        return True

    channel = guild.get_channel(PROMOTION_CHANNEL_ID)
    complete = True
    async with _rank_lock:
        if not await _sync_clocks(guild):
            print("⚠️ Audit log unavailable — leaving every rank as it is.")
            return False
        for member in list(guild.members):
            try:
                await _apply_roles_for_member(member, guild, channel, hold_promotions)
            except discord.Forbidden:
                print(f"❌ Missing permissions to update roles for {member.name}")
            except Exception as e:
                print(f"⚠️ Error updating roles for {member.name}: {e}")
                complete = False
    return complete


async def _startup_rank_check() -> None:
    """
    Catch up on what happened while the bot was offline. Promotions missed at the promotion hour
    still go out the same evening; after midnight they wait for the next one.
    """
    try:
        await _run_rank_check(hold_promotions=not ranks.is_promotion_time(ranks.utcnow()))
    except Exception as e:
        print(f"⚠️ Rank check at startup failed, will retry at the promotion hour: {e}")


@tasks.loop(time=time(ranks.PROMOTION_HOUR, tzinfo=ranks.TIMEZONE))
async def update_roles():
    """Everyone due today is promoted together. The day starts counting at this hour, see ranks.days_served."""
    for attempt in range(1, RANK_CHECK_TRIES + 1):
        try:
            if await _run_rank_check():
                print("✅ Daily rank check done.")
                return
        except Exception as e:
            # An uncaught error would stop the daily loop for good
            print(f"⚠️ Rank check failed: {e}")
        if attempt < RANK_CHECK_TRIES:
            print(f"🔁 Trying the rank check again in {RANK_CHECK_RETRY_SECONDS // 60} minutes.")
            await asyncio.sleep(RANK_CHECK_RETRY_SECONDS)


async def _forget_manual_rank(member: discord.Member) -> None:
    """A start date set by an admin is newer than any rank set by hand before it."""
    async with _rank_lock:
        # Sync first, or an entry not handled yet would bring the old manual rank back
        if _clocks_usable and clock_store.migrated and await _sync_from_audit_log(member.guild):
            if clock_store.manual.pop(member.id, None) is not None:
                _save_clocks()


async def _set_start(member: discord.Member, start: datetime) -> None:
    """
    Save a start date set by an admin. Without a Trial/Raider role it is paused from now on.
    Ranks above the one it gives are news again when they are earned.
    """
    MEMBER_JOIN_OVERRIDES[member.id] = start
    _save_member_join_overrides()
    async with _rank_lock:
        if _clocks_usable and clock_store.migrated:
            clock = clock_store.clocks.get(member.id) or ranks.Clock(start, "set by an admin")
            if _held_checked_ids(member):
                clock = ranks.Clock(clock.start, clock.source)
            else:
                now = ranks.utcnow()
                earned = ranks.rank_index(ranks.rank_for(ranks.days_served(start, now), False))
                clock = ranks.Clock(clock.start, clock.source, now, earned)
            clock_store.clocks[member.id] = clock
            _save_clocks()
    await _forget_manual_rank(member)


def _role_name(guild: discord.Guild, role_id: int | None) -> str:
    role = guild.get_role(role_id) if role_id else None
    return role.name if role else "no rank"


def _next_rank_line(guild: discord.Guild, start: datetime, days: int, is_trial: bool) -> str | None:
    upcoming = ranks.next_rank(days, is_trial)
    if not upcoming:
        return None
    needed, role_id = upcoming
    due = ranks.local_date(start) + timedelta(days=needed)
    return f"• Next: **{_role_name(guild, role_id)}** on **{due}** at {ranks.PROMOTION_HOUR}:00 German time"


@bot.command()
@commands.has_permissions(administrator=True)
async def set_time_served(ctx, member: discord.Member, *, served: str):
    """Set how long a member has really raided: !set_time_served @member 1y2m (or 14m, 200d)"""
    now = ranks.utcnow()
    days = ranks.parse_served(served)
    if days is None:
        await ctx.send("❌ Use years, months and days, e.g. `1y2m`, `14m` or `200d`.")
        return
    longest = ranks.days_served(START_DATE, now)
    if days > longest:
        await ctx.send(f"❌ That's too long. Time counts from {START_DATE.date()}, so {longest} days at most.")
        return

    start = ranks.start_for(days, now)
    await _set_start(member, start)

    lines = [f"✅ {member.mention} now has **{days}** day(s) counted."]
    if _held_checked_ids(member):
        is_trial = _is_trial(member)
        lines.append(f"• Earned rank: **{_role_name(ctx.guild, ranks.rank_for(days, is_trial))}**")
        lines.append(_next_rank_line(ctx.guild, start, days, is_trial))
        lines.append(f"The rank updates at {ranks.PROMOTION_HOUR}:00 German time, "
                     f"or run `!apply_member_roles {member.id}` now.")
    else:
        lines.append("They have no Trial/Raider role, so the clock is paused until they get one.")
    await ctx.send("\n".join(filter(None, lines)), allowed_mentions=discord.AllowedMentions.none())


@bot.command()
@commands.has_permissions(administrator=True)
async def set_member_start(ctx, member: discord.Member, start_date: str):
    """
    Override when a member's promotion timer starts (YYYY-MM-DD).
    Example: !set_member_start @Mafia 2026-05-28
    """
    try:
        parsed = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        await ctx.send("❌ Invalid date. Use `YYYY-MM-DD`, e.g. `2026-05-28`.")
        return

    await _set_start(member, parsed)

    days = max(ranks.days_served(parsed, ranks.utcnow()), 0)
    await ctx.send(
        f"✅ Promotion timer for {member.mention} now starts **{parsed.date().isoformat()}** "
        f"({days} day(s) counted so far). Roles will update at {ranks.PROMOTION_HOUR}:00 German time, "
        f"or run `!apply_member_roles {member.id}` now."
    )


@bot.command()
@commands.has_permissions(administrator=True)
async def clear_member_start(ctx, member: discord.Member):
    """Remove a custom promotion start date; go back to the recorded clock."""
    if member.id not in MEMBER_JOIN_OVERRIDES:
        await ctx.send(f"ℹ️ {member.mention} has no promotion start override.")
        return

    del MEMBER_JOIN_OVERRIDES[member.id]
    _save_member_join_overrides()
    await _forget_manual_rank(member)
    await ctx.send(
        f"✅ Removed promotion override for {member.mention}. "
        f"Run `!apply_member_roles {member.id}` to refresh roles now."
    )


def _promotion_card(member: discord.Member, role: discord.Role, text: str, days: int, is_trial: bool) -> discord.Embed:
    """The card announcing that a member reached this rank."""
    card = discord.Embed(
        title=f"Promoted to {role.name}",
        description=text.replace("{name}", member.mention),
        colour=messages.PROMOTIONS[role.id][0],
    )
    card.set_thumbnail(url=member.display_avatar.url)

    footer = f"{days:,} day{'' if days == 1 else 's'} served" if days > 0 else "First day"
    upcoming = ranks.next_rank(days, is_trial)
    next_role = role.guild.get_role(upcoming[1]) if upcoming else None
    if next_role:
        footer += f" · Next rank: {next_role.name}"
    card.set_footer(text=footer)
    return card


async def _apply_roles_for_member(member: discord.Member, guild: discord.Guild, channel: discord.abc.Messageable | None,
                                  hold_promotions: bool = False) -> str | None:
    """
    Give one member the rank they have earned. The only place ranks are changed.
    With hold_promotions, anyone due a higher rank is left for the next promotion hour.
    Call with _rank_lock held. Returns a status message, or None if skipped.
    """
    if member.bot:
        return None
    if not _get_checked_roles(guild):
        return f"Skipped {member.mention}: no Trial/Raider roles found."

    rank_ids = {role_id for _, role_id in ROLE_THRESHOLDS}
    current = [role for role in member.roles if role.id in rank_ids]

    manual = clock_store.manual.get(member.id)

    if not _held_checked_ids(member):
        if manual is not None:
            return f"ℹ️ {member.mention} keeps the rank an admin set by hand."
        target_id = None
        reason = "no Trial/Raider role"
    else:
        clock = _clock_for(member)
        if clock is None:
            return f"Skipped {member.mention}: promotion start date not known yet."
        start, source = clock
        days = ranks.days_served(start, ranks.utcnow())
        is_trial = _is_trial(member)
        target_id = ranks.rank_for(days, is_trial)
        if manual is not None:
            earned_then = ranks.rank_for(ranks.days_served(start, manual.when), is_trial)
            if not manual.beaten_by(ranks.rank_index(target_id), ranks.rank_index(earned_then)):
                if RANK_DRY_RUN and _held_rank_ids(member) != ({target_id} - {None}):
                    print(f"[DRY RUN] {member.name} ({member.id}): kept as is, rank set by hand on {manual.when.date()}")
                return f"ℹ️ {member.mention} keeps the rank an admin set by hand on {manual.when.date()}."
        reason = f"{'Trial' if is_trial else 'Raider'}, {days} days since {ranks.local_date(start)}, {source}"

    target = guild.get_role(target_id) if target_id else None
    if target_id and target is None:
        print(f"⚠️ Rank role {target_id} does not exist, leaving {member.name} as is")
        return f"Skipped {member.mention}: rank role `{target_id}` does not exist."

    to_remove = [role for role in current if role != target]
    to_add = target is not None and target not in current
    new_name = target.name if target else "no rank"
    if not to_remove and not to_add:
        return f"ℹ️ {member.mention} already has **{new_name}** ({reason})."

    promoted = to_add and all(ranks.rank_index(target.id) > ranks.rank_index(r.id) for r in current)
    if promoted and hold_promotions:
        print(f"⏳ {member.name} ({member.id}): {new_name} waits until {ranks.PROMOTION_HOUR}:00 ({reason})")
        return f"⏳ {member.mention} gets **{new_name}** at {ranks.PROMOTION_HOUR}:00 German time."

    old_name = ", ".join(role.name for role in current) or "no rank"
    prefix = "[DRY RUN] " if RANK_DRY_RUN else ""
    change = f"{member.name} ({member.id}): {old_name} -> {new_name} ({reason})"
    if RANK_DRY_RUN:
        print(f"{prefix}{change}")
        return f"{prefix}{change}"

    if to_add:
        await member.add_roles(target)
    if to_remove:
        await member.remove_roles(*to_remove)
    print(f"🎖️ {change}")

    recorded = clock_store.clocks.get(member.id)
    had_rank = recorded.had_rank if recorded and recorded.had_rank is not None else -1
    if promoted and channel and ranks.rank_index(target.id) > had_rank:
        try:
            text = messages.next_promotion(target.id)
            card = _promotion_card(member, target, text, days, is_trial)
            await _send_card(channel, member.mention, card)
        except discord.HTTPException as e:
            print(f"⚠️ Could not announce the promotion of {member.name}: {e}")

    return f"✅ {member.mention}: {old_name} → **{new_name}** ({reason})."


@bot.command()
@commands.has_permissions(administrator=True)
async def rank_info(ctx, member: discord.Member):
    """Show a member's promotion clock and next rank: !rank_info @member"""
    if not _held_checked_ids(member):
        reply = f"ℹ️ {member.mention} has no Trial/Raider role, so no rank applies."
        recorded, clock = clock_store.clocks.get(member.id), _clock_for(member)
        if recorded is not None and recorded.lost_at is not None:
            counted = max(ranks.days_served(clock[0], recorded.lost_at), 0)
            reply += f" Clock paused since **{ranks.local_date(recorded.lost_at)}** with **{counted}** day(s) counted."
        await ctx.send(reply, allowed_mentions=discord.AllowedMentions.none())
        return
    clock = _clock_for(member)
    if clock is None:
        await ctx.send(f"ℹ️ The promotion start date of {member.mention} is not known yet.")
        return

    start, source = clock
    days = max(ranks.days_served(start, ranks.utcnow()), 0)
    is_trial = _is_trial(member)

    lines = [
        f"**Rank info for {member.mention}** ({'Trial' if is_trial else 'Raider'})",
        f"• Clock started: **{ranks.local_date(start)}** ({source})",
        f"• Days counted: **{days}**",
        f"• Earned rank: **{_role_name(ctx.guild, ranks.rank_for(days, is_trial))}**",
    ]
    if is_trial and days < ranks.TRIAL_HOLD_DAYS:
        lines.append(f"• Trial hold: **{ranks.TRIAL_HOLD_DAYS - days}** day(s) left")
    manual = clock_store.manual.get(member.id)
    if manual is not None:
        lines.append(f"• Rank set by hand on **{manual.when.date()}**: kept until a higher one is earned")
    upcoming = _next_rank_line(ctx.guild, start, days, is_trial)
    if upcoming:
        lines.append(upcoming)
    await ctx.send("\n".join(lines), allowed_mentions=discord.AllowedMentions.none())


@bot.command()
@commands.has_permissions(administrator=True)
async def apply_member_roles(ctx, user_id: int):
    """Immediately recalculate promotion roles for one member by Discord user ID."""
    guild = bot.get_guild(GUILD_ID)
    if not guild:
        await ctx.send("❌ Guild not found.")
        return

    member = guild.get_member(user_id)
    if member is None:
        try:
            member = await guild.fetch_member(user_id)
        except discord.NotFound:
            await ctx.send(f"❌ Member `{user_id}` not found in this server.")
            return

    channel = guild.get_channel(PROMOTION_CHANNEL_ID)
    try:
        async with _rank_lock:
            if not _clocks_usable or not clock_store.migrated or not await _sync_from_audit_log(guild):
                await ctx.send("❌ Ranking is not available right now, check the bot's log.")
                return
            msg = await _apply_roles_for_member(member, guild, channel)
        await ctx.send(msg or "No changes made.")
    except discord.Forbidden:
        await ctx.send("❌ Missing permissions to change roles for that member.")
    except Exception as e:
        await ctx.send(f"❌ Error updating roles: {e}")


@bot.command()
@commands.has_permissions(administrator=True)
async def test_promotion(ctx, *, rank: str = ""):
    """Preview the promotion cards here, without pings: !test_promotion, or !test_promotion squire"""
    names = {}
    for threshold, role_id in ROLE_THRESHOLDS:
        role = ctx.guild.get_role(role_id)
        if role:
            names[role.name.lower()] = (role, max(threshold, ranks.TRIAL_HOLD_DAYS))

    wanted = rank.strip().lower()
    if wanted and wanted not in names:
        await ctx.send(f"❌ Unknown rank. Use one of: {', '.join(role.name for role, _ in names.values())}.")
        return

    cards = []
    for role, days in [names[wanted]] if wanted else names.values():
        texts = messages.PROMOTIONS[role.id][1]
        for text in texts if wanted else [random.choice(texts)]:
            cards.append(_promotion_card(ctx.author, role, text, days, is_trial=False))

    channel = ctx.guild.get_channel(PROMOTION_CHANNEL_ID)
    if channel is None:
        note = "⚠️ I can't find the promotion channel, so promotions won't be announced."
    elif not channel.permissions_for(ctx.guild.me).send_messages:
        note = f"⚠️ I can't send messages in {channel.mention}, so promotions won't be announced."
    elif not channel.permissions_for(ctx.guild.me).embed_links:
        note = f"⚠️ I need the Embed Links permission in {channel.mention}. Until then I'll post plain text there."
    else:
        note = f"✅ Preview only. Real promotions are posted in {channel.mention}."

    try:
        for start in range(0, len(cards), 10):  # Discord allows 10 cards per message
            await ctx.send(note if start == 0 else None, embeds=cards[start:start + 10],
                           allowed_mentions=discord.AllowedMentions.none())
    except discord.Forbidden:
        await ctx.send(f"{note}\n❌ I need the Embed Links permission in this channel to show the preview.")


@bot.command()
@commands.has_permissions(administrator=True)
async def clip_status(ctx):
    """Check pickle detector status"""
    global pickle_detector

    status = "✅ Loaded in memory" if pickle_detector is not None else "💤 Not loaded (will load on first image)"
    enabled = "✅ Enabled" if CLIP_ENABLED else "❌ Disabled"
    save_status = "✅ Saving" if SAVE_IMAGES_FOR_TRAINING else "❌ Off"

    await ctx.send(
        f"**Pickle Detection Status:**\n"
        f"• Status: {status}\n"
        f"• Enabled: {enabled}\n"
        f"• Deletes at a pickle score of {pickle_rules.MIN_SCORE:.0%} or more\n"
        f"• Images that can't be checked are never deleted\n"
        f"• Save for training: {save_status}\n"
        f"• Target Channel: <#{COOKING_CHANNEL_ID}> (ALL users)"
    )


@bot.command()
@commands.has_permissions(administrator=True)
async def clip_unload(ctx):
    """Unload detector to free memory"""
    global pickle_detector

    if pickle_detector is None:
        await ctx.send("ℹ️ Detector is not loaded.")
        return

    unload_pickle_detector()
    await ctx.send("✅ Detector unloaded. It will reload on next image.")


@bot.command()
@commands.has_permissions(administrator=True)
async def clip_preload(ctx):
    """Preload pickle detector"""
    global pickle_detector

    if pickle_detector is not None:
        await ctx.send("ℹ️ Detector is already loaded.")
        return

    await ctx.send("🔄 Loading detector...")
    det = await asyncio.to_thread(get_pickle_detector)
    if det is not None:
        await ctx.send(f"✅ Detector loaded on `{det.device}` ({det.mode})!")
    else:
        await ctx.send("❌ Failed to load detector. Check console for errors.")


@bot.command()
@commands.has_permissions(administrator=True)
async def pickle_teach(ctx, label: str):
    """Save a labeled image for training. Reply to a message that contains an image, then: !pickle_teach pickle or !pickle_teach non_pickle"""
    if label.lower() not in ("pickle", "non_pickle"):
        await ctx.send("❌ Use `!pickle_teach pickle` or `!pickle_teach non_pickle`")
        return
    ref = ctx.message.reference
    if not ref:
        await ctx.send("❌ Reply to a message that has an image (or video), then run this command.")
        return
    try:
        replied = await ctx.channel.fetch_message(ref.message_id)
    except Exception as e:
        await ctx.send(f"❌ Could not load the replied message: {e}")
        return
    media = _media_in_message(replied)
    if not media:
        await ctx.send("❌ That message has no image or video.")
        return
    await ctx.send("🔄 Downloading and saving for training...")
    try:
        frames = await asyncio.to_thread(_load_frames_sync, media[0][1][0])
    except MediaError as e:
        await ctx.send(f"❌ That image or video {e}.")
        return
    await asyncio.to_thread(_save_frame_for_training_sync, frames[0], label.lower() == "pickle", True)
    await ctx.send(f"✅ Saved as **{label.lower()}** for the next training.")


@bot.command()
async def test_pickle(ctx):
    """Check attached images for pickles without deleting anything"""
    if not _media_in_message(ctx.message):
        await ctx.send("❌ Please attach an image to test!")
        return

    async with ctx.typing():
        delete, checks = await check_message_for_pickles(ctx.message)

    lines = ["**Pickle check**"]
    for c in checks:
        if not c.checked:
            lines.append(f"⚠️ `{c.name}`: could not be checked, so it would be kept")
        else:
            verdict = "🥒 pickle" if c.is_pickle else "✅ not a pickle"
            lines.append(f"{verdict} `{c.name}` (score {c.score:.0%})")
    lines.append(f"In the cooking channel this message would be **{'deleted' if delete else 'kept'}**.")
    await ctx.send("\n".join(lines))


if __name__ == "__main__":
    bot.run(os.environ['DISCORD_TOKEN'])
