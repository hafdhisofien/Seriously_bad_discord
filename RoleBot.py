import discord
import os
import io

# Load .env so DISCORD_TOKEN and GEMINI_API_KEY are available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
import asyncio
import json
import random
from discord.ext import commands, tasks
from datetime import datetime, timedelta, timezone
from PIL import Image
import requests

import promotion_messages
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

# Pickle detection (WhatAPickle)
# Long-term: zero-shot alone is weak; train a head with !pickle_teach + finetune, set WHATAPICKLE_HEAD_PATH.
CLIP_ENABLED = True
PICKLE_CONFIDENCE_THRESHOLD = 0.55  # 0.5 is fine once you use a fine-tuned head
WHATAPICKLE_HEAD_PATH = "WhatAPickle/output/pickle_head_logreg.pkl"

# Save images for future offline training (builds dataset for re-training)
SAVE_IMAGES_FOR_TRAINING = True
TRAINING_SAVE_DIR = "WhatAPickle/data/discord_collected"
TRAINING_SAVE_MIN_CONFIDENCE = 0.85  # set to 0 to save every image (then curate mislabels by hand)

# Global for lazy-loaded detector
pickle_detector = None

# Umor emoji ping: when :Umor: is used, ping this user in the same channel
UMOR_EMOJI_ID = "1472933034398318614"
UMOR_USER_ID = 359397805682589698

# Whenever this user posts in the promotion channel, tell him to go to sleep
SLEEPY_USER_ID = 239089586964267008
SLEEPY_MESSAGE = "go to sleep lil bro"

# Auto-delete every message this user posts, in every channel of the server

EDIUM_USER_ID = 140913282767781888
EDIUM_PURGE_ENABLED = True
EDIUM_NOTICE = "edium detected, opinion rejected"

# Post the notice at most once per channel per interval, so bursts don't spam the channel
EDIUM_NOTICE_COOLDOWN_SECONDS = 30
_edium_last_notice: dict[int, float] = {}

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

# Held for every clock or rank change, so the daily check and live events can't interleave
_rank_lock = asyncio.Lock()


def _save_clocks() -> None:
    if not RANK_DRY_RUN:
        clock_store.save()


def _clock_for(member: discord.Member) -> tuple[datetime, str] | None:
    """(promotion clock start, where it came from), or None if unknown."""
    override = MEMBER_JOIN_OVERRIDES.get(member.id)
    if override is not None:
        return override, "manual override"
    clock = clock_store.clocks.get(member.id)
    return (clock.start, clock.source) if clock else None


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
                store.clocks[user_id] = ranks.on_loss(clock, now)

    trial_ids = _trial_ids(guild)
    for member in holders.values():
        known = store.clocks.get(member.id)
        if known is not None and known.lost_at is None:
            continue
        mine = [e for e in events.get(member.id, []) if known is None or e.when > known.lost_at]
        clock = ranks.replay(mine, _held_checked_ids(member), trial_ids, known)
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

    _sync_manual_ranks(guild, events)
    _save_clocks()
    return True


# ========== WHATAPICKLE DETECTOR ==========

def get_pickle_detector():
    """Lazy load WhatAPickle detector."""
    global pickle_detector
    if pickle_detector is not None:
        return pickle_detector
    try:
        from pickle_detector.detector import PickleDetector
        print("🔄 Loading WhatAPickle detector...")
        pickle_detector = PickleDetector(
            threshold=PICKLE_CONFIDENCE_THRESHOLD,
            head_path=WHATAPICKLE_HEAD_PATH or None,
            gemini_api_key=os.environ.get("GEMINI_API_KEY"),
        )
        print(f"✅ WhatAPickle detector loaded on {pickle_detector.device} ({pickle_detector.mode})")
        return pickle_detector
    except ImportError as e:
        print(f"❌ WhatAPickle not installed: {e}")
        return None
    except Exception as e:
        print(f"❌ Error loading detector: {e}")
        return None


def unload_pickle_detector():
    """Unload detector to free memory."""
    global pickle_detector
    if pickle_detector is not None:
        pickle_detector = None
        print("🗑️ Pickle detector unloaded")


def _save_frame_for_training_sync(frame_pil, is_pickle: bool, score: float, save_dir: str):
    """Run in thread: save one image to pickle/ or non_pickle/ with unique filename."""
    import hashlib
    from datetime import datetime
    subdir = "pickle" if is_pickle else "non_pickle"
    out_dir = os.path.join(save_dir, subdir)
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    raw = io.BytesIO()
    frame_pil.save(raw, format="JPEG", quality=90)
    raw = raw.getvalue()
    h = hashlib.sha256(raw).hexdigest()[:8]
    name = f"discord_{ts}_{h}.jpg"
    path = os.path.join(out_dir, name)
    with open(path, "wb") as f:
        f.write(raw)
    print(f"💾 Saved for training: {path}")


def _get_first_frame_from_url_sync(url: str):
    """Run in thread: download URL (image or video) and return first frame as PIL, or None on failure."""
    import tempfile
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
    except Exception as e:
        print(f"⚠️ Teach: failed to download: {e}")
        return None
    is_video = url.lower().endswith(('.mp4', '.webm', '.mov'))
    if is_video:
        try:
            import cv2
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp:
                tmp.write(response.content)
                tmp_path = tmp.name
            cap = cv2.VideoCapture(tmp_path)
            ret, frame = cap.read()
            cap.release()
            os.unlink(tmp_path)
            if not ret or frame is None:
                return None
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(frame_rgb)
        except Exception as e:
            print(f"⚠️ Teach: video frame extraction failed: {e}")
            return None
    try:
        image_data = io.BytesIO(response.content)
        image = Image.open(image_data).convert("RGB")
        return image
    except Exception as e:
        print(f"⚠️ Teach: image open failed: {e}")
        return None


async def check_image_for_pickle(image_url: str) -> tuple[bool, float]:
    """
    Check if an image contains a pickle using CLIP.
    For GIFs, checks multiple frames.
    Returns: (has_pickle: bool, confidence: float)
    """
    if not CLIP_ENABLED:
        return False, 0.0  # Skip check if disabled
    
    try:
        # Download media
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()
        
        # Check if it's a video (MP4/WebM - Discord converts GIFs to MP4)
        is_video = image_url.lower().endswith(('.mp4', '.webm', '.mov'))
        frames_to_check = []
        
        if is_video:
            # For videos (Discord GIFs converted to MP4), extract frames
            print(f"🎥 Analyzing video/GIF (MP4 format)...")
            try:
                import cv2
                import numpy as np
                import tempfile
                
                # Save video to temp file (opencv needs file path)
                with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                    tmp_file.write(response.content)
                    tmp_path = tmp_file.name
                
                # Open video with opencv
                cap = cv2.VideoCapture(tmp_path)
                
                # Extract first 5 frames
                frame_count = 0
                max_frames = 5
                
                while frame_count < max_frames:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Convert BGR (opencv) to RGB (PIL)
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_frame = Image.fromarray(frame_rgb)
                    frames_to_check.append(pil_frame)
                    frame_count += 1
                
                cap.release()
                
                # Clean up temp file
                import os
                os.unlink(tmp_path)
                
                print(f"🎥 Extracted {frame_count} frames from video")
                
                if not frames_to_check:
                    print(f"⚠️ No frames extracted from video")
                    return False, 0.0
                    
            except ImportError:
                print(f"⚠️ opencv-python not installed - run: pip install opencv-python")
                return False, 0.0  # Allow if opencv not available
            except Exception as e:
                print(f"⚠️ Error extracting video frames: {e}")
                return False, 0.0
        else:
            # Image (GIF, PNG, JPG, etc.)
            image_data = io.BytesIO(response.content)
            image = Image.open(image_data)
            
            # Check if it's a GIF (animated)
            is_gif = (image.format == "GIF" and getattr(image, "is_animated", False)) or \
                     (image_url.lower().endswith('.gif') and getattr(image, "n_frames", 1) > 1)
            
            if is_gif:
                # For GIFs, extract first 5 frames (or all if less than 5)
                try:
                    frame_count = min(5, getattr(image, "n_frames", 1))
                    print(f"🎞️ Analyzing GIF with {frame_count} frames...")
                    
                    for frame_idx in range(frame_count):
                        image.seek(frame_idx)
                        frame = image.convert("RGB")
                        frames_to_check.append(frame)
                except Exception as e:
                    print(f"⚠️ Error extracting GIF frames: {e}, checking first frame only")
                    frames_to_check = [image.convert("RGB")]
            else:
                # Static image
                frames_to_check = [image.convert("RGB")]
        
        # Load detector in a thread so HF download + model load don't block the event loop
        detector = await asyncio.to_thread(get_pickle_detector)
        if detector is None:
            return False, 0.0

        max_pickle_confidence = 0.0
        best_frame = None
        best_result = None
        is_multi = len(frames_to_check) > 1

        for frame_idx, frame in enumerate(frames_to_check):
            result = detector.detect(frame)
            if result.pickle_score > max_pickle_confidence:
                max_pickle_confidence = result.pickle_score
                best_frame = frame
                best_result = result
            if is_multi:
                print(f"🔍 Frame {frame_idx + 1}: {result.pickle_score:.2%} pickle confidence")
            if result.is_pickle:
                break

        has_pickle = max_pickle_confidence >= detector.threshold
        if is_multi:
            print(f"🎞️ Analysis complete: Max confidence {max_pickle_confidence:.2%} | Has pickle: {has_pickle}")
        else:
            if best_result and getattr(best_result, "zero_shot_score", None) is not None and getattr(best_result, "finetuned_score", None) is not None:
                print(f"🔍 Pickle: zero_shot={best_result.zero_shot_score:.2%} finetuned={best_result.finetuned_score:.2%} combined={max_pickle_confidence:.2%} | Has pickle: {has_pickle}")
            else:
                print(f"🔍 Pickle detection: {max_pickle_confidence:.2%} confidence | Has pickle: {has_pickle}")

        if SAVE_IMAGES_FOR_TRAINING and best_frame is not None:
            do_save = False
            if TRAINING_SAVE_MIN_CONFIDENCE <= 0:
                do_save = True
            elif has_pickle and max_pickle_confidence >= TRAINING_SAVE_MIN_CONFIDENCE:
                do_save = True
            elif not has_pickle and max_pickle_confidence <= (1 - TRAINING_SAVE_MIN_CONFIDENCE):
                do_save = True
            if do_save:
                asyncio.create_task(asyncio.to_thread(
                    _save_frame_for_training_sync,
                    best_frame,
                    has_pickle,
                    max_pickle_confidence,
                    TRAINING_SAVE_DIR,
                ))

        return has_pickle, max_pickle_confidence
        
    except requests.RequestException as e:
        print(f"⚠️ Failed to download image: {e}")
        return False, 0.0  # Allow if download fails
    except Exception as e:
        print(f"⚠️ Error checking image: {e}")
        return False, 0.0  # Allow if check fails


async def extract_media_from_embeds(message):
    """Extract image/video URLs from Discord embeds (GIF picker, Tenor, Giphy, etc.)"""
    media_urls = []
    
    # Check message embeds (from GIF picker)
    if message.embeds:
        print(f"🔗 Found {len(message.embeds)} embed(s)")
        for embed in message.embeds:
            # Check embed image
            if embed.image and embed.image.url:
                print(f"   - Embed image: {embed.image.url}")
                media_urls.append(("embed_image", embed.image.url))
            
            # Check embed video
            if embed.video and embed.video.url:
                print(f"   - Embed video: {embed.video.url}")
                media_urls.append(("embed_video", embed.video.url))
            
            # Check embed thumbnail
            if embed.thumbnail and embed.thumbnail.url:
                print(f"   - Embed thumbnail: {embed.thumbnail.url}")
                media_urls.append(("embed_thumbnail", embed.thumbnail.url))
    
    return media_urls


async def process_message_attachments(message):
    """Process all image/video attachments in a message for pickle detection"""
    results = []
    all_have_pickles = True
    
    # Check file attachments
    if message.attachments:
        print(f"📎 Found {len(message.attachments)} attachment(s)")
        for att in message.attachments:
            print(f"   - {att.filename} | Type: {att.content_type} | URL: {att.url}")
        
        # Include both images and videos (Discord converts GIFs to MP4)
        image_attachments = [
            att for att in message.attachments 
            if att.content_type and (
                att.content_type.startswith('image/') or 
                att.content_type.startswith('video/')
            )
        ]
        
        if image_attachments:
            print(f"✅ Processing {len(image_attachments)} file attachment(s)")
            
            for attachment in image_attachments:
                has_pickle, confidence = await check_image_for_pickle(attachment.url)
                results.append((attachment.filename, has_pickle, confidence))
                
                if not has_pickle:
                    all_have_pickles = False
    
    # Check embeds (GIF picker, Tenor, Giphy)
    embed_media = await extract_media_from_embeds(message)
    if embed_media:
        print(f"✅ Processing {len(embed_media)} embed media")
        
        for media_type, media_url in embed_media:
            has_pickle, confidence = await check_image_for_pickle(media_url)
            results.append((f"{media_type}", has_pickle, confidence))
            
            if not has_pickle:
                all_have_pickles = False
    
    # If no media found at all
    if not results:
        return False, []
    
    return all_have_pickles, results


async def _handle_edium_message(message) -> bool:
    """
    Delete a message from the blocked user and post the rejection notice.
    Returns True when the message was handled (so on_message should stop there).
    """
    if not EDIUM_PURGE_ENABLED or message.guild is None or message.author.id != EDIUM_USER_ID:
        return False

    try:
        await message.delete()
    except discord.NotFound:
        return True
    except discord.Forbidden:
        print(f"❌ Missing Manage Messages in #{message.channel} — could not delete edium's message")
        return True
    except Exception as e:
        print(f"⚠️ Error deleting edium's message: {e}")
        return True

    now = asyncio.get_running_loop().time()
    if now - _edium_last_notice.get(message.channel.id, 0.0) >= EDIUM_NOTICE_COOLDOWN_SECONDS:
        _edium_last_notice[message.channel.id] = now
        try:
            await message.channel.send(EDIUM_NOTICE)
        except discord.Forbidden:
            print(f"❌ Missing permissions to send the edium notice in #{message.channel}")
        except Exception as e:
            print(f"⚠️ Error sending edium notice: {e}")

    return True


@bot.event
async def on_ready():
    print(f'{bot.user} is online and watching for promotions.')
    if RANK_DRY_RUN:
        print("DRY RUN: no roles, messages or files will be changed.")
        try:
            await _run_rank_check()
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
                _save_clocks()
            elif held_before and not held_after and clock is not None:
                clock_store.clocks[after.id] = ranks.on_loss(clock, now)
                _save_clocks()

            if held_after - held_before and await _sync_from_audit_log(guild):
                await _apply_roles_for_member(after, guild, guild.get_channel(PROMOTION_CHANNEL_ID))
        except discord.Forbidden:
            print(f"❌ Missing permissions to update roles for {after.name}")
        except Exception as e:
            print(f"⚠️ Error updating roles for {after.name}: {e}")


@bot.event
async def on_member_remove(member):
    """Leaving the server loses every role, so the clock stops too."""
    if RANK_DRY_RUN or member.guild.id != GUILD_ID:
        return
    async with _rank_lock:
        clock = clock_store.clocks.get(member.id)
        if not _clocks_usable or clock is None:
            return
        clock_store.clocks[member.id] = ranks.on_loss(clock, ranks.utcnow())
        try:
            _save_clocks()
        except OSError as e:
            print(f"⚠️ Could not save {clock_store.path}: {e}")


@bot.event
async def on_message(message):
    if RANK_DRY_RUN:
        return

    # Ignore messages from bots
    if message.author.bot:
        await bot.process_commands(message)
        return

    # Blocked user: nuke the message everywhere, no commands processed
    if await _handle_edium_message(message):
        return

    # Tell the sleepy one to go to bed whenever he posts in the promotion channel
    if message.channel.id == PROMOTION_CHANNEL_ID and message.author.id == SLEEPY_USER_ID:
        try:
            await message.reply(SLEEPY_MESSAGE)
        except discord.Forbidden:
            print(f"❌ Missing permissions to reply in #{message.channel.name}")
        except Exception as e:
            print(f"⚠️ Error sending sleepy reply: {e}")

    # When :Umor: emoji is used, ping Umor in this channel
    if UMOR_EMOJI_ID in message.content:
        try:
            await message.channel.send(f"<@{UMOR_USER_ID}> GET OVER HERE")
        except discord.Forbidden:
            print(f"❌ Missing permissions to send message in #{message.channel.name}")
        except Exception as e:
            print(f"⚠️ Error sending Umor ping: {e}")

    # Check if message is in the cooking channel (applies to ALL users)
    if message.channel.id == COOKING_CHANNEL_ID:
        # Check messages with attachments OR embeds (GIF picker)
        if (message.attachments or message.embeds) and CLIP_ENABLED:
            has_pickle_image = False
            image_results = []
            
            try:
                # Show processing indicator
                async with message.channel.typing():
                    has_pickle_image, image_results = await process_message_attachments(message)
            except Exception as e:
                print(f"⚠️ Error processing media: {e}")
                has_pickle_image = False
            
            # DELETE message if pickle is detected in image
            if has_pickle_image:
                try:
                    await message.delete()
                    
                    # Create funny warning message
                    warning_text = (
                        f"🚫 {message.author.mention} tried to sneak in some pickles! "
                        f"Not on my watch! This is a pickle-free zone! 🥒❌"
                    )
                    
                    await message.channel.send(warning_text)
                    
                except discord.Forbidden:
                    print(f"❌ Missing permissions to delete message from {message.author.name}")
                except Exception as e:
                    print(f"⚠️ Error deleting pickle message: {e}")
    
    # Process commands (important for bot commands to still work)
    await bot.process_commands(message)

async def _run_rank_check() -> None:
    """Sync every clock, then set every member's rank."""
    guild = bot.get_guild(GUILD_ID)
    if not guild:
        print("⚠️ Guild not found — skipping rank updates.")
        return
    if not _clocks_usable:
        print(f"❌ {clock_store.path} is unreadable — skipping rank updates.")
        return
    if not _get_checked_roles(guild):
        print("⚠️ No Trial/Raider roles found — skipping rank updates.")
        return

    channel = guild.get_channel(PROMOTION_CHANNEL_ID)
    async with _rank_lock:
        if not await _sync_clocks(guild):
            print("⚠️ Audit log unavailable — leaving every rank as it is.")
            return
        for member in list(guild.members):
            try:
                await _apply_roles_for_member(member, guild, channel)
            except discord.Forbidden:
                print(f"❌ Missing permissions to update roles for {member.name}")
            except Exception as e:
                print(f"⚠️ Error updating roles for {member.name}: {e}")


@tasks.loop(hours=24)
async def update_roles():
    try:
        await _run_rank_check()
    except Exception as e:
        # An uncaught error would stop the daily loop for good
        print(f"⚠️ Rank check failed, will retry at the next one: {e}")


async def _forget_manual_rank(member: discord.Member) -> None:
    """A start date set by an admin is newer than any rank set by hand before it."""
    async with _rank_lock:
        # Sync first, or an entry not handled yet would bring the old manual rank back
        if _clocks_usable and clock_store.migrated and await _sync_from_audit_log(member.guild):
            if clock_store.manual.pop(member.id, None) is not None:
                _save_clocks()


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

    MEMBER_JOIN_OVERRIDES[member.id] = parsed
    _save_member_join_overrides()
    await _forget_manual_rank(member)

    now = datetime.now(timezone.utc)
    days = (now - parsed).days
    await ctx.send(
        f"✅ Promotion timer for {member.mention} now starts **{parsed.date().isoformat()}** "
        f"({days} day(s) counted so far). Roles will update on the next daily check, "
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
        colour=promotion_messages.PROMOTIONS[role.id][0],
    )
    card.set_thumbnail(url=member.display_avatar.url)

    footer = f"{days:,} day{'' if days == 1 else 's'} served" if days > 0 else "First day"
    upcoming = ranks.next_rank(days, is_trial)
    next_role = role.guild.get_role(upcoming[1]) if upcoming else None
    if next_role:
        footer += f" · Next rank: {next_role.name}"
    card.set_footer(text=footer)
    return card


async def _apply_roles_for_member(member: discord.Member, guild: discord.Guild, channel: discord.abc.Messageable | None) -> str | None:
    """
    Give one member the rank they have earned. The only place ranks are changed.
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
        days = (ranks.utcnow() - start).days
        is_trial = _is_trial(member)
        target_id = ranks.rank_for(days, is_trial)
        if manual is not None:
            earned_then = ranks.rank_for((manual.when - start).days, is_trial)
            if not manual.beaten_by(ranks.rank_index(target_id), ranks.rank_index(earned_then)):
                if RANK_DRY_RUN and _held_rank_ids(member) != ({target_id} - {None}):
                    print(f"[DRY RUN] {member.name} ({member.id}): kept as is, rank set by hand on {manual.when.date()}")
                return f"ℹ️ {member.mention} keeps the rank an admin set by hand on {manual.when.date()}."
        reason = f"{'Trial' if is_trial else 'Raider'}, {days} days since {start.date()}, {source}"

    target = guild.get_role(target_id) if target_id else None
    if target_id and target is None:
        print(f"⚠️ Rank role {target_id} does not exist, leaving {member.name} as is")
        return f"Skipped {member.mention}: rank role `{target_id}` does not exist."

    to_remove = [role for role in current if role != target]
    to_add = target is not None and target not in current
    new_name = target.name if target else "no rank"
    if not to_remove and not to_add:
        return f"ℹ️ {member.mention} already has **{new_name}** ({reason})."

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

    promoted = to_add and all(ranks.rank_index(target.id) > ranks.rank_index(r.id) for r in current)
    if promoted and channel:
        try:
            text = promotion_messages.next_message(target.id)
            card = _promotion_card(member, target, text, days, is_trial)
            if channel.permissions_for(guild.me).embed_links:
                # Mentions inside a card don't ping, so the member is also named outside it
                await channel.send(member.mention, embed=card)
            else:
                await channel.send(card.description)
        except discord.HTTPException as e:
            print(f"⚠️ Could not announce the promotion of {member.name}: {e}")

    return f"✅ {member.mention}: {old_name} → **{new_name}** ({reason})."


@bot.command()
@commands.has_permissions(administrator=True)
async def rank_info(ctx, member: discord.Member):
    """Show a member's promotion clock and next rank: !rank_info @member"""
    if not _held_checked_ids(member):
        await ctx.send(f"ℹ️ {member.mention} has no Trial/Raider role, so no rank applies.")
        return
    clock = _clock_for(member)
    if clock is None:
        await ctx.send(f"ℹ️ The promotion start date of {member.mention} is not known yet.")
        return

    start, source = clock
    days = (ranks.utcnow() - start).days
    is_trial = _is_trial(member)

    def role_name(role_id: int | None) -> str:
        role = ctx.guild.get_role(role_id) if role_id else None
        return role.name if role else "no rank"

    lines = [
        f"**Rank info for {member.mention}** ({'Trial' if is_trial else 'Raider'})",
        f"• Clock started: **{start.date()}** ({source})",
        f"• Days counted: **{days}**",
        f"• Earned rank: **{role_name(ranks.rank_for(days, is_trial))}**",
    ]
    if is_trial and days < ranks.TRIAL_HOLD_DAYS:
        lines.append(f"• Trial hold: **{ranks.TRIAL_HOLD_DAYS - days}** day(s) left")
    manual = clock_store.manual.get(member.id)
    if manual is not None:
        lines.append(f"• Rank set by hand on **{manual.when.date()}**: kept until a higher one is earned")
    upcoming = ranks.next_rank(days, is_trial)
    if upcoming:
        needed, role_id = upcoming
        lines.append(f"• Next: **{role_name(role_id)}** on **{(start + timedelta(days=needed)).date()}**")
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


@bot.command(name="edium_purge")
@commands.has_permissions(administrator=True)
async def edium_purge(ctx, state: str = ""):
    """Turn the auto-delete for the blocked user on or off: !edium_purge on | off | status"""
    global EDIUM_PURGE_ENABLED

    action = state.lower()
    if action in ("on", "enable", "enabled"):
        EDIUM_PURGE_ENABLED = True
    elif action in ("off", "disable", "disabled"):
        EDIUM_PURGE_ENABLED = False
    elif action not in ("", "status"):
        await ctx.send("❌ Use `!edium_purge on`, `!edium_purge off` or `!edium_purge status`.")
        return

    state_text = "✅ enabled" if EDIUM_PURGE_ENABLED else "❌ disabled"
    await ctx.send(f"Auto-delete for <@{EDIUM_USER_ID}> is {state_text} (server-wide).")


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
        messages = promotion_messages.PROMOTIONS[role.id][1]
        for text in messages if wanted else [random.choice(messages)]:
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
        await ctx.send(note, embeds=cards, allowed_mentions=discord.AllowedMentions.none())
    except discord.Forbidden:
        await ctx.send(f"{note}\n❌ I need the Embed Links permission in this channel to show the preview.")


@bot.command()
@commands.has_permissions(administrator=True)
async def clip_status(ctx):
    """Check pickle detector status"""
    global pickle_detector

    status = "✅ Loaded in memory" if pickle_detector is not None else "💤 Not loaded (will load on first image)"
    enabled = "✅ Enabled" if CLIP_ENABLED else "❌ Disabled"
    mode = getattr(pickle_detector, "mode", "—") if pickle_detector else "—"
    save_status = "✅ Saving" if SAVE_IMAGES_FOR_TRAINING else "❌ Off"

    await ctx.send(
        f"**Pickle Detection Status:**\n"
        f"• Status: {status}\n"
        f"• Mode: `{mode}`\n"
        f"• Enabled: {enabled}\n"
        f"• Threshold: `{PICKLE_CONFIDENCE_THRESHOLD:.0%}`\n"
        f"• Save for training: {save_status} → `{TRAINING_SAVE_DIR}`\n"
        f"• **BAN pickles** (deletes images with pickles)\n"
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


def _get_first_media_url_from_message(message) -> str | None:
    """Get first image/video URL from a message (attachments or embeds)."""
    for att in (message.attachments or []):
        if att.content_type and (
            att.content_type.startswith("image/") or att.content_type.startswith("video/")
        ):
            return att.url
    for embed in (message.embeds or []):
        if embed.image and embed.image.url:
            return embed.image.url
        if embed.thumbnail and embed.thumbnail.url:
            return embed.thumbnail.url
        if embed.video and embed.video.url:
            return embed.video.url
    return None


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
    url = _get_first_media_url_from_message(replied)
    if not url:
        await ctx.send("❌ That message has no image or video.")
        return
    await ctx.send("🔄 Downloading and saving for training...")
    frame = await asyncio.to_thread(_get_first_frame_from_url_sync, url)
    if frame is None:
        await ctx.send("❌ Failed to download or decode the image/video.")
        return
    is_pickle = label.lower() == "pickle"
    await asyncio.to_thread(
        _save_frame_for_training_sync,
        frame,
        is_pickle,
        0.0,
        TRAINING_SAVE_DIR,
    )
    await ctx.send(f"✅ Saved as **{label}** to `{TRAINING_SAVE_DIR}`. Run finetune then set `WHATAPICKLE_HEAD_PATH` and restart.")


@bot.command()
async def test_pickle(ctx):
    """Test pickle detection on attached images"""
    if not ctx.message.attachments:
        await ctx.send("❌ Please attach an image to test!")
        return
    
    await ctx.send("🔍 Analyzing image(s)...")
    
    async with ctx.channel.typing():
        has_pickle, results = await process_message_attachments(ctx.message)
    
    if not results:
        await ctx.send("❌ No valid images found.")
        return
    
    response = "**Pickle Detection Results:**\n"
    for filename, has_p, confidence in results:
        emoji = "🚫" if has_p else "✅"
        status = "WOULD BE DELETED" if has_p else "Safe"
        response += f"{emoji} `{filename}`: {confidence:.1%} pickle confidence - **{status}**\n"
    
    response += f"\n**Overall:** {'Pickles detected! Would be DELETED 🚫' if has_pickle else 'No pickles found! Safe to post ✅'}"
    await ctx.send(response)


if __name__ == "__main__":
    bot.run(os.environ['DISCORD_TOKEN'])
