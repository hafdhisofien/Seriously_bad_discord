"""The wording of every card the bot posts. Edit the text here; {name} becomes the member's mention."""
import random

# rank role ID -> (card colour, messages)
PROMOTIONS: dict[int, tuple[int, list[str]]] = {
    # Recruit. Raiders get this without being a Trial first, so don't mention the trial month.
    1382042066468737164: (0x9D9D9D, [
        "{name} is officially a Recruit! Hogger has been notified and is feeling confident.",
        "{name} made Recruit! The repair bill is yours now. No, the guild bank won't cover it.",
        "{name} is now a Recruit! First lesson: the fire on the floor is not a buff.",
    ]),
    # Squire
    1382044635681259640: (0x1EFF00, [
        "{name} is now a Squire! Grab the buckets: the raid drinks before the pull, and you're carrying the water.",
        "Three months in, {name} makes Squire! Mages conjure the water, Squires carry it. Chop chop.",
        "{name} is now a Squire! Your best-in-slot is two water buckets, and the healers are out of mana. Get moving.",
    ]),
    # Knight
    1382047496343388240: (0x0070DD, [
        "{name} is now a Knight! Six months in, and still blaming the healers.",
        "{name} put down the water buckets and picked up a sword! Now a Knight, still pulling before the tank.",
        "Arise, {name}, Knight of the guild! Shiny armour, grey parses.",
    ]),
    # Champion
    1382047626417143898: (0xA335EE, [
        "{name} is now a Champion! A whole year here, and the Great Vault still hates you.",
        "One year in, {name} makes Champion! That's 365 days of \"last pull, I promise\".",
        "{name} is now a Champion! You know every mechanic by now. You still stand in them.",
    ]),
    # Veteran
    1382061051142602822: (0x00CCFF, [
        "{name} is now a Veteran! Two years of wipes, and every single one was lag.",
        "{name} makes Veteran! Has paid for more repairs than most people have done quests.",
        "Two years in, {name} is a Veteran! Old enough to say \"this was harder before the nerf\".",
    ]),
    # Warlord
    1382058816878678116: (0xC41E3A, [
        "{name} is now a Warlord! Three years of war, mostly against the loot table.",
        "Bow to Warlord {name}! Three years in, commands armies, still forgets to bring a flask.",
        "{name} is now a Warlord! The last ones got a whole expansion, and all we remember is the garrison. Do better.",
        "{name} is now a Warlord! Commands legions, fears no enemy, still dies to trash on the way to the first boss.",
        "Kneel before Warlord {name}! Or don't. Nobody listens on voice chat anyway.",
        "{name} is now a Warlord! Three years in, and still asking which boss this is.",
        "WARLORD {name} HAS ENTERED THE ZONE! Now would someone please click the summoning stone.",
        "Three years in, {name} makes Warlord! That's three years of \"I'll respec after this pull\".",
        "{name} is now a Warlord! Feared by enemies, loved by every repair vendor in Azeroth.",
        "{name} is now a Warlord! Conquered raids, dungeons and the auction house. Still defeated by the jumping part.",
        "{name} is now a Warlord! Three years of battle scars, all of them from standing in the fire.",
        "All hail Warlord {name}! Three years of loyal service, rewarded with a red card and no loot.",
        "{name} is hereby promoted to a Warlord. You have seen many battles, 3 years of seriously bad raiding. "
        "This is your sanity check, can you do 3 more?",
    ]),
    # Elder
    1382066528421281802: (0xE6CC80, [
        "{name} is now an Elder! Next Lunar Festival, people will be clicking you for coins.",
        "Four years in, {name} is an Elder! Remembers when people read the boss guide before the pull.",
        "{name} is now an Elder! Reaction time: gone. Excuses: best in slot.",
    ]),
    # Legend
    1382071830797615114: (0xFF8000, [
        "{name} is now a Legend! Five years here. Even Leeroy thinks it's time to go outside.",
        "LEGENDARY DROP! {name} is now a Legend after five years. Soulbound, can't be traded, vendors for 3 silver.",
        "Did someone say **[{name}, Blessed Legend of the Windseeker]**? Five years, and still no bindings.",
    ]),
}

PICKLE_COLOUR = 0x6B8E23
PICKLE_MESSAGES = [
    "{name} tried to sneak a pickle past the raid. It has been kicked from the group.",
    "{name} pulled a pickle without a ready check. Instant wipe.",
    "{name} posted a pickle that does not meet the item level requirement for this channel.",
    "{name} linked **[Soggy Pickle]**. Quality: Poor. Vendored for 1 copper.",
    "{name} stood in the brine. One pickle down, no battle res.",
    "The cooking trainer has inspected the dish from {name} and unlearned the recipe. No pickles in here.",
]

_unused: dict[object, list[str]] = {}
_last: dict[object, str] = {}


def _rotate(key: object, messages: list[str]) -> str:
    """All messages are used in random order before one repeats, never the same twice in a row."""
    unused = _unused.setdefault(key, [])
    if not unused:
        unused.extend(random.sample(messages, len(messages)))
        if unused[-1] == _last.get(key):
            unused[0], unused[-1] = unused[-1], unused[0]
    _last[key] = unused.pop()
    return _last[key]


def next_promotion(role_id: int) -> str:
    return _rotate(role_id, PROMOTIONS[role_id][1])


def next_pickle() -> str:
    return _rotate("pickle", PICKLE_MESSAGES)
