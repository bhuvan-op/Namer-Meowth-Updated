"""QuestHelper cog — keeps your collection matched to Pokétwo's catching quests.

For users who turned it on (`qh on`), reading tasks messages only while they
are fresh (reply with `qh` to read an older one):

* Showdown Tasks message: each new region/type/gender quest gets a random list of
  Pokémon, which is added to the user's collection for that server. The list
  stays the same on later `ev q` runs; only Reroll changes it.
* "You completed task …": that quest's Pokémon are removed again.
* "You completed all N tasks": the whole list is removed.

Only Pokémon the helper added are ever removed, and one shared by two quests
stays until both are done. Legendaries, mythicals and Ultra Beasts are never
listed. The bot only reads Pokétwo's messages; it never catches anything.

`qh` shows the saved list (or reply to a tasks message with it).
`qh off` removes what the helper added and forgets the list.
"""
import asyncio
import csv
import heapq
import random
import re
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import discord
from discord.ext import commands

from config import EMBED_COLOR, POKETWO_USER_ID
from utils import is_rare_pokemon, is_role_blacklisted, load_pokemon_data
from .poketools import _component_texts

NO_MENTIONS = discord.AllowedMentions.none()

SAMPLE_SIZE = 10          # Pokémon listed per quest
MAX_QUESTS = 10           # keeps the embed within Discord's size limits
VIEW_TIMEOUT = 20         # seconds of inactivity before the buttons are removed
DEDUPE_CACHE_SIZE = 500   # replied-to (message_id, quests) signatures kept
CALLER_LIMIT = 10         # messages searched for the command Pokétwo answered
MAX_TASKS_AGE = 5         # seconds; older tasks messages are not read automatically


# ------------------------------------------------------------------ #
#  Parsing                                                             #
# ------------------------------------------------------------------ #

@dataclass(frozen=True)
class Quest:
    kind: str      # "region", "type" or "gender"
    value: str     # "Unova", "Dark", "Male", "Female", "Unknown", ...
    current: int
    total: int

    @property
    def remaining(self) -> int:
        return self.total - self.current

    @property
    def title(self) -> str:
        suffix = {"region": " region", "type": "-type", "gender": " gender"}
        return self.value + suffix[self.kind]


_HEADER_RE = re.compile(r"showdown\s+tasks", re.IGNORECASE)
_CUSTOM_EMOJI_RE = re.compile(r"<a?:\w+:\d+>")
_MARKDOWN_RE = re.compile(r"[*_`]")
_PROGRESS = r"\s*\(\s*(?P<current>[\d,]+)\s*/\s*(?P<total>[\d,]+)\s*\)"
_TASKS = {
    "region": r"catch\s+(?P<total_asked>[\d,]+)\s+pok[eé]mon\s+from\s+the\s+(?P<value>[A-Za-z]+)\s+region",
    "type": r"catch\s+(?P<total_asked>[\d,]+)\s+(?P<value>[A-Za-z]+)[\s-]+type\s+pok[eé]mon",
    # Accepts "male pokémon", "female gender pokémon", "pokémon of unknown gender", ...
    "gender": (
        r"catch\s+(?P<total_asked>[\d,]+)\s+(?:pok[eé]mon\s+(?:of|with)\s+(?:(?:the|an?)\s+)?)?"
        r"(?P<value>male|female|unknown|genderless)(?:[\s-]+gender(?:ed)?)?(?:[\s-]+pok[eé]mon)?"
    ),
}
_QUEST_RES = {kind: re.compile(task + _PROGRESS, re.IGNORECASE) for kind, task in _TASKS.items()}
_DONE_RES = {
    kind: re.compile(r"you\s+completed\s+task\s+" + task, re.IGNORECASE)
    for kind, task in _TASKS.items()
}
_ALL_DONE_RE = re.compile(r"you\s+completed\s+all\s+\d+\s+tasks", re.IGNORECASE)


# "@Pokétwo event", "p2 ev quests", "p!event" ...
_INVOCATION_RE = re.compile(
    rf"^\s*(?:<@!?{POKETWO_USER_ID}>|p2|p!)\s*.*?(?:\b|(?<=p2)|(?<=p!))(?:ev|event|events|quest|quests|showdown|tasks)\b",
    re.IGNORECASE,
)


async def replied_user(message: discord.Message) -> Optional[int]:
    """ID of the user whose command or slash command this message replies to."""
    interaction = message.interaction_metadata
    if interaction:
        return interaction.user.id

    reference = message.reference
    if reference and reference.message_id:
        command = reference.resolved
        if not isinstance(command, discord.Message):
            try:
                command = await message.channel.fetch_message(reference.message_id)
            except discord.HTTPException:
                return None
        if not command.author.bot:
            return command.author.id
    return None


async def find_caller(message: discord.Message) -> Optional[int]:
    """ID of the user who asked Pokétwo for this tasks message."""
    caller = await replied_user(message)
    if caller is not None:
        return caller

    # Not a reply: take the closest Pokétwo event command above it.
    try:
        async for command in message.channel.history(limit=CALLER_LIMIT, before=message):
            if not command.author.bot and _INVOCATION_RE.search(command.content):
                return command.author.id
    except discord.HTTPException:
        pass
    return None


def quest_value(word: str) -> str:
    """The stored spelling of a region, type or gender."""
    word = word.capitalize()
    return "Unknown" if word == "Genderless" else word


def message_text(message: discord.Message) -> str:
    """All readable text of a message: content, embeds and components."""
    parts = [message.content or ""]
    for embed in message.embeds:
        parts += [embed.title or "", embed.description or ""]
        for field in embed.fields:
            parts += [field.name or "", field.value or ""]
    parts += _component_texts(getattr(message, "components", None))
    return "\n".join(p for p in parts if p)


def parse_quests(text: str) -> Tuple[Quest, ...]:
    """Unfinished region/type/gender catching quests in a Showdown Tasks message."""
    if not _HEADER_RE.search(text):
        return ()

    quests: List[Quest] = []
    for line in text.splitlines():
        if "~~" in line or "✅" in line or ":white_check_mark:" in line:
            continue
        line = _MARKDOWN_RE.sub("", _CUSTOM_EMOJI_RE.sub("", line))
        for kind, pattern in _QUEST_RES.items():
            match = pattern.search(line)
            if not match:
                continue
            current = int(match["current"].replace(",", ""))
            total = int(match["total"].replace(",", ""))
            if current < total:
                quests.append(Quest(kind, quest_value(match["value"]), current, total))
            break
    return tuple(quests[:MAX_QUESTS])


# ------------------------------------------------------------------ #
#  Pools — swap this class for a JSON / MongoDB backed one             #
# ------------------------------------------------------------------ #

class CsvPoolProvider:
    """Pools of wild-spawning Pokémon, built from the bot's CSV data.

    To use another source, give `QuestHelper.pools` any object with the same
    `async get(kind, value) -> {name: weight}` method.
    """

    def __init__(self, types_path: str = "data/typeandregions.csv",
                 spawn_path: str = "data/spawnrate.csv",
                 genders_path: str = "data/genders.csv"):
        # name -> spawn chance. Names missing here (events, megas) can't be
        # caught in the wild, so they never enter a pool.
        weights: Dict[str, float] = {}
        with open(spawn_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                numerator, _, denominator = row["Chance"].partition("/")
                weights[row["Pokemon"].strip()] = int(numerator) / int(denominator)

        rare = {p["name"] for p in load_pokemon_data() if is_rare_pokemon(p)}

        # Species that only ever have one gender, so every catch of one counts.
        with open(genders_path, newline="", encoding="utf-8") as f:
            genders = {row["dex_number"]: row["gender"] for row in csv.DictReader(f)}

        self._pools: Dict[Tuple[str, str], Dict[str, float]] = {}
        with open(types_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = row["name"].strip()
                if name not in weights or name in rare:
                    continue
                keys = [("region", row["region"]), ("type", row["type1"]), ("type", row["type2"]),
                        ("gender", genders.get(row["dex_number"]))]
                for kind, value in keys:
                    if value:
                        pool = self._pools.setdefault((kind, value.strip().lower()), {})
                        pool[name] = weights[name]

    async def get(self, kind: str, value: str) -> Dict[str, float]:
        return self._pools.get((kind, value.lower()), {})


def sample(pool: Dict[str, float], k: int) -> List[str]:
    """Up to k different names, common spawns more likely than rare ones."""
    # Weighted sampling without replacement (Efraimidis–Spirakis).
    return heapq.nlargest(k, pool, key=lambda name: random.random() ** (1 / pool[name]))


def build_embed(quests: List[dict], note: str = "") -> discord.Embed:
    embed = discord.Embed(title="📋 Quest Helper", color=EMBED_COLOR)
    for data in quests:
        quest = Quest(data["kind"], data["value"], data["current"], data["total"])
        flag = f"--{quest.kind} {quest.value.lower()}"
        command = f"`<@{POKETWO_USER_ID}> pokemon {flag}`\n" if quest.kind != "gender" else ""
        embed.add_field(
            name=f"{quest.title}: {quest.remaining} left ({quest.current}/{quest.total})",
            value=(
                command
                + (", ".join(data["names"]) or "No Pokémon found for this quest.")
            )[:1024],
            inline=False,
        )
    embed.set_footer(text=note or "Random picks, weighted by spawn rate")
    return embed


# ------------------------------------------------------------------ #
#  Saved lists and the collection                                      #
# ------------------------------------------------------------------ #

async def apply_to_collection(db, user_id: int, state: dict, guild_id: Optional[int] = None) -> str:
    """Make collections match the saved list, then save it.

    Removes what the helper added that no quest lists any more, in every server,
    and adds what is missing in `guild_id`. Returns a note for the reply.
    """
    wanted = list(dict.fromkeys(n for quest in state["quests"] for n in quest["names"]))
    added = state["added"]

    for key, names in list(added.items()):
        gone = [n for n in names if n not in wanted]
        if gone:
            await db.remove_pokemon_from_collection(user_id, int(key), gone)
            added[key] = [n for n in names if n in wanted]
        if not added[key]:
            del added[key]

    new, note = [], ""
    if guild_id is not None and wanted:
        owned = await db.get_user_collection(user_id, guild_id)
        owned_keys = {n.lower() for n in owned}
        new = [n for n in wanted if n.lower() not in owned_keys]
        limit = await db.get_collection_limit(guild_id)
        if limit is not None:
            available = max(0, limit - len(owned))
            if len(new) > available:
                note = f"{len(new) - available} not added: this server's collection limit is {limit}."
                new = new[:available]
        note = note or "Added to your collection. Each quest's picks are removed when you finish it."
        if new:
            key = str(guild_id)  # MongoDB keys must be strings
            added[key] = list(dict.fromkeys(added.get(key, []) + new))

    # Saved first: if adding fails, nothing untracked is left in a collection.
    await db.save_quest_list(user_id, state)
    if new:
        await db.add_pokemon_to_collection(user_id, guild_id, new)
    return note


async def pick(pools, quest: Quest) -> dict:
    return {
        "kind": quest.kind, "value": quest.value,
        "current": quest.current, "total": quest.total,
        "names": sample(await pools.get(quest.kind, quest.value), SAMPLE_SIZE),
    }


async def sync_quests(db, pools, user_id: int, guild_id: Optional[int],
                      quests: Tuple[Quest, ...]) -> Tuple[List[dict], str]:
    """Update the saved list from a tasks message, keeping existing picks."""
    state = await db.get_quest_list(user_id)
    saved = {(q["kind"], q["value"], q["total"]): q for q in state["quests"]}
    state["quests"] = []
    for quest in quests:
        old = saved.get((quest.kind, quest.value, quest.total))
        state["quests"].append(
            {**old, "current": quest.current} if old else await pick(pools, quest))
    note = await apply_to_collection(db, user_id, state, guild_id)
    return state["quests"], note


# ------------------------------------------------------------------ #
#  Reroll button                                                       #
# ------------------------------------------------------------------ #

class RerollView(discord.ui.View):
    def __init__(self, cog: "QuestHelper", owner_id: int):
        super().__init__(timeout=VIEW_TIMEOUT)
        self.cog = cog
        self.owner_id = owner_id
        self.message: Optional[discord.Message] = None

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id == self.owner_id:
            return True
        await interaction.response.send_message(
            f"❌ Only <@{self.owner_id}> can use these buttons.",
            ephemeral=True,
            allowed_mentions=NO_MENTIONS,
        )
        return False

    @discord.ui.button(label="Reroll", emoji="🎲", style=discord.ButtonStyle.primary)
    async def reroll(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.defer()
        try:
            quests, note = await self.cog.reroll(self.owner_id, interaction.guild, interaction.user)
        except Exception as e:
            print(f"[QUEST] Could not reroll for {self.owner_id}: {e}")
            await interaction.followup.send("❌ Could not reroll. Please try again.", ephemeral=True)
            return
        if not quests:
            await interaction.followup.send("✅ You have no unfinished quests saved.", ephemeral=True)
            return
        await interaction.edit_original_response(
            embed=build_embed(quests, note), view=self, allowed_mentions=NO_MENTIONS)

    async def on_timeout(self):
        if self.message:
            try:
                await self.message.edit(view=None)
            except discord.HTTPException:
                pass
            self.message = None


# ------------------------------------------------------------------ #
#  Cog                                                                 #
# ------------------------------------------------------------------ #

class QuestHelper(commands.Cog):
    """Collection lists for Pokétwo catching quests."""

    def __init__(self, bot: commands.Bot):
        self.bot = bot
        self.pools = CsvPoolProvider()
        self._seen: "OrderedDict[Tuple[int, tuple], None]" = OrderedDict()
        # One change at a time per user, so two messages can't overwrite each other.
        self._locks: "defaultdict[int, asyncio.Lock]" = defaultdict(asyncio.Lock)

    async def _enabled(self, user_id: int) -> bool:
        db = self.bot.db
        if db is None:
            return False
        try:
            return await db.get_quest_helper(user_id)
        except Exception as e:
            print(f"[QUEST] Could not read the setting for {user_id}: {e}")
            return False

    async def _collection_guild(self, guild: Optional[discord.Guild], user_id: int) -> Optional[int]:
        """The server whose collection may be added to, if any."""
        if guild is None:
            return None
        try:
            member = guild.get_member(user_id) or await guild.fetch_member(user_id)
        except discord.HTTPException:
            return None
        return None if await is_role_blacklisted(self.bot.db, member) else guild.id

    async def _reply(self, target: discord.Message, owner_id: int, quests: List[dict], note: str):
        view = RerollView(self, owner_id)
        view.message = await target.reply(
            embed=build_embed(quests, note),
            view=view,
            mention_author=False,
            allowed_mentions=NO_MENTIONS,
        )

    async def _sync(self, message: discord.Message, user_id: int, quests: Tuple[Quest, ...]):
        async with self._locks[user_id]:
            guild_id = await self._collection_guild(message.guild, user_id)
            return await sync_quests(self.bot.db, self.pools, user_id, guild_id, quests)

    async def reroll(self, user_id: int, guild: Optional[discord.Guild], member):
        async with self._locks[user_id]:
            db = self.bot.db
            state = await db.get_quest_list(user_id)
            state["quests"] = [
                await pick(self.pools, Quest(q["kind"], q["value"], q["current"], q["total"]))
                for q in state["quests"]
            ]
            guild_id = None
            if guild and not await is_role_blacklisted(db, member):
                guild_id = guild.id
            note = await apply_to_collection(db, user_id, state, guild_id)
            return state["quests"], note

    async def complete(self, user_id: int, done: Optional[Tuple[str, str, int]] = None):
        """Drop one finished (kind, value, total) quest, or all of them if None."""
        async with self._locks[user_id]:
            state = await self.bot.db.get_quest_list(user_id)
            if not state["quests"] and not state["added"]:
                return
            state["quests"] = [
                q for q in state["quests"]
                if done is not None and (q["kind"], q["value"], q["total"]) != done
            ]
            await apply_to_collection(self.bot.db, user_id, state)

    async def _handle_completion(self, message: discord.Message) -> bool:
        """Act on "You completed …" messages. True if this was one."""
        text = _MARKDOWN_RE.sub("", _CUSTOM_EMOJI_RE.sub("", message_text(message)))
        done = None
        if not _ALL_DONE_RE.search(text):
            for kind, pattern in _DONE_RES.items():
                match = pattern.search(text)
                if match:
                    done = (kind, quest_value(match["value"]), int(match["total_asked"].replace(",", "")))
                    break
            if done is None:
                return False

        # Only a reply says whose task it was; never guess before removing.
        user_id = await replied_user(message)
        if user_id is not None and self.bot.db is not None:
            try:
                await self.complete(user_id, done)
            except Exception as e:
                print(f"[QUEST] Could not clear finished quests for {user_id}: {e}")
        return True

    async def _handle_tasks(self, message: discord.Message):
        # Pokétwo can edit a tasks message minutes after it was asked for.
        if (discord.utils.utcnow() - message.created_at).total_seconds() > MAX_TASKS_AGE:
            return
        text = message_text(message)
        if not _HEADER_RE.search(text):
            return
        quests = parse_quests(text)  # empty once every catching quest is done

        # Record before the first await, so two quick edits can't both reply.
        signature = (message.id, quests)
        if signature in self._seen:
            self._seen.move_to_end(signature)
            return
        self._seen[signature] = None
        if len(self._seen) > DEDUPE_CACHE_SIZE:
            self._seen.popitem(last=False)

        caller = await find_caller(message)
        if caller is None or not await self._enabled(caller):
            self._seen.pop(signature, None)  # they may turn it on later
            return

        try:
            saved, note = await self._sync(message, caller, quests)
            if saved:
                await self._reply(message, caller, saved, note)
        except Exception as e:
            self._seen.pop(signature, None)
            print(f"[QUEST] Could not handle {message.id}: {e}")

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        if message.author.id != POKETWO_USER_ID:
            return
        if not await self._handle_completion(message):
            await self._handle_tasks(message)

    # The raw event also fires for messages that are no longer in the cache
    # (e.g. sent before a restart), which on_message_edit would miss.
    @commands.Cog.listener()
    async def on_raw_message_edit(self, payload: discord.RawMessageUpdateEvent):
        if payload.message.author.id == POKETWO_USER_ID:
            await self._handle_tasks(payload.message)

    @commands.command(name="qh", aliases=["questhelper"])
    async def quest_helper(self, ctx: commands.Context, mode: str = ""):
        """Keep your collection matched to your catching quests.

        `qh on` / `qh off` turns it on or off for you. Turning it off removes
        the Pokémon it added. With it on, `qh` shows your saved list; reply to
        a Showdown Tasks message with `qh` to read that one.
        """
        async def say(text: str):
            await ctx.reply(text, mention_author=False, allowed_mentions=NO_MENTIONS)

        if ctx.guild and await is_role_blacklisted(self.bot.db, ctx.author):
            await say("🚫 You are blacklisted from using these commands in this server.")
            return

        user_id = ctx.author.id
        mode = mode.lower()
        if mode in ("on", "off"):
            try:
                await self.bot.db.set_quest_helper(user_id, mode == "on")
                if mode == "off":
                    await self.complete(user_id)
            except Exception as e:
                print(f"[QUEST] Could not save the setting for {user_id}: {e}")
                await say("❌ Could not save your setting. Please try again.")
                return
            await say(
                "✅ Quest helper turned **on** for you. Run Pokétwo's `ev q` to get your list."
                if mode == "on" else
                "✅ Quest helper turned **off**. The Pokémon it added were removed from your collection."
            )
            return

        if not await self._enabled(user_id):
            await say(f"❌ Quest helper is off for you. Turn it on with `{ctx.clean_prefix}qh on`.")
            return

        reference = ctx.message.reference
        if reference and reference.message_id:
            try:
                target = await ctx.channel.fetch_message(reference.message_id)
            except discord.HTTPException:
                await say("❌ Could not read that message.")
                return
            if not _HEADER_RE.search(message_text(target)):
                await say("❌ That isn't a Showdown Tasks message.")
                return
            caller = await find_caller(target)
            if caller is not None and caller != user_id:
                await say("❌ Those are someone else's quests.")
                return
            quests, note = await self._sync(target, user_id, parse_quests(message_text(target)))
        else:
            quests = (await self.bot.db.get_quest_list(user_id))["quests"]
            note = "Your saved list"

        if not quests:
            await say("❌ No unfinished region, type or gender quests saved. Run Pokétwo's `ev q`.")
            return
        await self._reply(ctx.message, user_id, quests, note)


async def setup(bot: commands.Bot):
    await bot.add_cog(QuestHelper(bot))
