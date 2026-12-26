"""QuestHelper cog — suggests Pokémon for Pokétwo's catching quests.

Watches Pokétwo's "Showdown Tasks" messages (new and edited; plain text,
classic embeds or Components V2) and replies with what is left to catch,
a Pokétwo filter command per quest and a random list of Pokémon that count.
Each quest has a button (e.g. Kanto, Grass) that adds its listed Pokémon to
the clicker's collection for this server; another button adds all of them.
The buttons are removed after VIEW_TIMEOUT seconds without a click.

Manual fallback: `qh` (reply to a tasks message, or run it shortly after one).

Only region and type quests are handled.
"""
import csv
import heapq
import random
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import discord
from discord.ext import commands

from config import EMBED_COLOR, POKETWO_USER_ID
from utils import is_role_blacklisted
from .poketools import _component_texts

NO_MENTIONS = discord.AllowedMentions.none()

SAMPLE_SIZE = 10          # Pokémon listed per quest
MAX_QUESTS = 10           # keeps the embed within Discord's size limits
VIEW_TIMEOUT = 20         # seconds of inactivity before the buttons are removed
DEDUPE_CACHE_SIZE = 500   # replied-to (message_id, quests) signatures kept
HISTORY_LIMIT = 25        # messages `qh` scans when not replying to one


# ------------------------------------------------------------------ #
#  Parsing                                                             #
# ------------------------------------------------------------------ #

@dataclass(frozen=True)
class Quest:
    kind: str      # "region" or "type"
    value: str     # "Unova", "Dark", ...
    current: int
    total: int

    @property
    def remaining(self) -> int:
        return self.total - self.current

    @property
    def title(self) -> str:
        return f"{self.value} region" if self.kind == "region" else f"{self.value}-type"


_HEADER_RE = re.compile(r"showdown\s+tasks", re.IGNORECASE)
_CUSTOM_EMOJI_RE = re.compile(r"<a?:\w+:\d+>")
_MARKDOWN_RE = re.compile(r"[*_`]")
_PROGRESS = r"\s*\(\s*(?P<current>[\d,]+)\s*/\s*(?P<total>[\d,]+)\s*\)"
_QUEST_RES = {
    "region": re.compile(
        r"catch\s+[\d,]+\s+pok[eé]mon\s+from\s+the\s+(?P<value>[A-Za-z]+)\s+region" + _PROGRESS,
        re.IGNORECASE,
    ),
    "type": re.compile(
        r"catch\s+[\d,]+\s+(?P<value>[A-Za-z]+)[\s-]+type\s+pok[eé]mon" + _PROGRESS,
        re.IGNORECASE,
    ),
}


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
    """Unfinished region/type catching quests in a Showdown Tasks message."""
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
                quests.append(Quest(kind, match["value"].capitalize(), current, total))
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
                 spawn_path: str = "data/spawnrate.csv"):
        # name -> spawn chance. Names missing here (events, megas) can't be
        # caught in the wild, so they never enter a pool.
        weights: Dict[str, float] = {}
        with open(spawn_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                numerator, _, denominator = row["Chance"].partition("/")
                weights[row["Pokemon"].strip()] = int(numerator) / int(denominator)

        self._pools: Dict[Tuple[str, str], Dict[str, float]] = {}
        with open(types_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = row["name"].strip()
                if name not in weights:
                    continue
                keys = [("region", row["region"]), ("type", row["type1"]), ("type", row["type2"])]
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


async def build_embed(
    quests: Tuple[Quest, ...], pools
) -> Tuple[discord.Embed, Dict[Tuple[str, str], List[str]]]:
    """The reply embed and the names it lists, keyed by (kind, value)."""
    picks: Dict[Tuple[str, str], List[str]] = {}
    embed = discord.Embed(title="📋 Quest Helper", color=EMBED_COLOR)
    for quest in quests:
        names = sample(await pools.get(quest.kind, quest.value), SAMPLE_SIZE)
        picks.setdefault((quest.kind, quest.value), []).extend(names)
        flag = f"--{quest.kind} {quest.value.lower()}"
        embed.add_field(
            name=f"{quest.title}: {quest.remaining} left ({quest.current}/{quest.total})",
            value=(
                f"`<@{POKETWO_USER_ID}> pokemon {flag}`\n"
                + (", ".join(names) or "No Pokémon found for this quest.")
            )[:1024],
            inline=False,
        )
    embed.set_footer(text="Random picks, weighted by spawn rate")
    return embed, picks


async def add_to_collection(db, user_id: int, guild_id: int, names: List[str]) -> str:
    """Add names to a collection within the server's limit. Returns the reply text."""
    owned = await db.get_user_collection(user_id, guild_id)
    owned_keys = {n.lower() for n in owned}
    new = [n for n in names if n.lower() not in owned_keys]
    if not new:
        return "✅ All of these are already in your collection."

    skipped = 0
    limit = await db.get_collection_limit(guild_id)
    if limit is not None:
        available = max(0, limit - len(owned))
        skipped = max(0, len(new) - available)
        new = new[:available]
        if not new:
            return (f"❌ Your collection is already at this server's limit of **{limit}** Pokémon. "
                    "Nothing was added.")

    await db.add_pokemon_to_collection(user_id, guild_id, new)

    reply = f"✅ Added {len(new)} Pokémon to your collection: {', '.join(new)}"
    note = f"\n⚠️ {skipped} skipped: this server's collection limit is **{limit}**." if skipped else ""
    return reply[:2000 - len(note)] + note


# ------------------------------------------------------------------ #
#  Buttons                                                             #
# ------------------------------------------------------------------ #

class QuestButton(discord.ui.Button):
    """Adds one quest's listed Pokémon to the clicker's collection."""

    def __init__(self, key: Tuple[str, str]):
        super().__init__(label=key[1], style=discord.ButtonStyle.secondary)
        self.key = key

    async def callback(self, interaction: discord.Interaction):
        await self.view.add_for(interaction, list(self.view.picks.get(self.key, [])))


class RerollView(discord.ui.View):
    def __init__(self, quests: Tuple[Quest, ...], pools):
        super().__init__(timeout=VIEW_TIMEOUT)
        self.quests = quests
        self.pools = pools
        self.message: Optional[discord.Message] = None
        self.picks: Dict[Tuple[str, str], List[str]] = {}  # what the embed lists
        for key in dict.fromkeys((q.kind, q.value) for q in quests):
            self.add_item(QuestButton(key))

    async def render(self) -> discord.Embed:
        embed, self.picks = await build_embed(self.quests, self.pools)
        return embed

    @discord.ui.button(label="Reroll", emoji="🎲", style=discord.ButtonStyle.primary)
    async def reroll(self, interaction: discord.Interaction, button: discord.ui.Button):
        await interaction.response.edit_message(
            embed=await self.render(),
            view=self,
            allowed_mentions=NO_MENTIONS,
        )

    @discord.ui.button(label="Add all", emoji="📦", style=discord.ButtonStyle.success)
    async def collect(self, interaction: discord.Interaction, button: discord.ui.Button):
        # A Pokémon can fit two quests, so drop repeats.
        await self.add_for(interaction, list(dict.fromkeys(
            name for names in self.picks.values() for name in names)))

    async def add_for(self, interaction: discord.Interaction, picks: List[str]):
        """Add picks (copied, so a later Reroll can't change them) to the collection."""
        await interaction.response.defer(ephemeral=True, thinking=True)
        db = interaction.client.db
        try:
            if interaction.guild is None:
                text = "❌ Collections are per server, so this only works in one."
            elif await is_role_blacklisted(db, interaction.user):
                text = "🚫 You are blacklisted from using these commands in this server."
            else:
                text = await add_to_collection(db, interaction.user.id, interaction.guild.id, picks)
        except Exception as e:
            print(f"[QUEST] Could not add to collection for {interaction.user.id}: {e}")
            text = "❌ Could not update your collection. Please try again."
        await interaction.followup.send(text, ephemeral=True, allowed_mentions=NO_MENTIONS)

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
    """Pokémon suggestions for Pokétwo catching quests."""

    def __init__(self, bot: commands.Bot):
        self.bot = bot
        self.pools = CsvPoolProvider()
        self._seen: "OrderedDict[Tuple[int, tuple], None]" = OrderedDict()

    async def _reply(self, target: discord.Message, quests: Tuple[Quest, ...]):
        view = RerollView(quests, self.pools)
        view.message = await target.reply(
            embed=await view.render(),
            view=view,
            mention_author=False,
            allowed_mentions=NO_MENTIONS,
        )

    async def _auto_reply(self, message: discord.Message):
        if message.author.id != POKETWO_USER_ID:
            return
        quests = parse_quests(message_text(message))
        if not quests:
            return

        # Record before the first await, so two quick edits can't both reply.
        signature = (message.id, quests)
        if signature in self._seen:
            self._seen.move_to_end(signature)
            return
        self._seen[signature] = None
        if len(self._seen) > DEDUPE_CACHE_SIZE:
            self._seen.popitem(last=False)

        try:
            await self._reply(message, quests)
        except discord.HTTPException as e:
            self._seen.pop(signature, None)
            print(f"[QUEST] Could not reply to {message.id}: {e}")

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        await self._auto_reply(message)

    # The raw event also fires for messages that are no longer in the cache
    # (e.g. sent before a restart), which on_message_edit would miss.
    @commands.Cog.listener()
    async def on_raw_message_edit(self, payload: discord.RawMessageUpdateEvent):
        await self._auto_reply(payload.message)

    @commands.command(name="qh", aliases=["questhelper"])
    async def quest_helper(self, ctx: commands.Context):
        """Suggest Pokémon for your unfinished catching quests.

        Reply to Pokétwo's Showdown Tasks message, or run it right after one.
        """
        if ctx.guild and await is_role_blacklisted(self.bot.db, ctx.author):
            await ctx.reply(
                "🚫 You are blacklisted from using these commands in this server.",
                mention_author=False,
                allowed_mentions=NO_MENTIONS,
            )
            return

        target, quests = await self._find_tasks(ctx)
        if not quests:
            await ctx.reply(
                "❌ No unfinished region or type catching quests found. "
                "Reply to a Pokétwo Showdown Tasks message with this command.",
                mention_author=False,
                allowed_mentions=NO_MENTIONS,
            )
            return
        await self._reply(target, quests)

    async def _find_tasks(self, ctx: commands.Context):
        """The replied-to tasks message, else the newest one in the channel."""
        try:
            reference = ctx.message.reference
            if reference and reference.message_id:
                message = await ctx.channel.fetch_message(reference.message_id)
                return message, parse_quests(message_text(message))

            async for message in ctx.channel.history(limit=HISTORY_LIMIT):
                if message.author.id != POKETWO_USER_ID:
                    continue
                text = message_text(message)
                if _HEADER_RE.search(text):
                    return message, parse_quests(text)
        except discord.HTTPException:
            pass
        return None, ()


async def setup(bot: commands.Bot):
    await bot.add_cog(QuestHelper(bot))
