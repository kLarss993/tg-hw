#!/usr/bin/env python3
"""Read new messages from the class Telegram group and forward them to the bot.

The script is read-only inside the group: it never sends messages, reactions or
read acknowledgements there. Classified messages are sent to the user's own bot
as plain text whose first line is #ДЗ, #НОВИНА or #ФОТО. Photo captions and
numeric-only messages are not classified; a photo is reported with a short
notification instead.
"""

import asyncio
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

from telethon import TelegramClient
from telethon.errors import FloodWaitError, RPCError
from telethon.sessions import StringSession


def env_int_default(name, default):
    try:
        return int(os.environ.get(name, "").strip())
    except (TypeError, ValueError):
        return default


LOOKBACK_MINUTES = max(1, env_int_default("LOOKBACK_MINUTES", 15))
MAX_MESSAGES = max(1, env_int_default("MAX_MESSAGES", 100))
MAX_SEND = max(0, env_int_default("MAX_SEND", 0))
DRY_RUN = os.environ.get("DRY_RUN", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_MAX_CALLS = 15
GEMINI_PAUSE_SECONDS = 5
GEMINI_TIMEOUT_SECONDS = 10

HW = "ДЗ"
NEWS = "НОВИНА"
PHOTO = "ФОТО"
SKIP = "ПРОПУСТИТИ"

NUMERIC_ONLY_RE = re.compile(r"^[\s\d.,:;+\-–—/\\()\[\]{}№#*•]+$")

GEMINI_PROMPT = (
    "Класифікуй повідомлення зі шкільного чату однією міткою: "
    "ДЗ (домашнє завдання зі сторінками/вправами), "
    "НОВИНА (важлива інформація: зміни, скасування, збори, контрольні, "
    "завтра щось відбудеться), "
    "ПРОПУСТИТИ (балачки, флуд, подяки). Відповідай одним словом."
)

NEWS_STEMS = (
    "скасов",
    "перенес",
    "замін",
    "контрольн",
    "зібранн",
    "збір",
    "екскурс",
    "канікул",
    "батьків",
)

def require_env(name):
    value = os.environ.get(name, "").strip()
    if not value:
        print(f"missing env: {name}", file=sys.stderr)
        raise SystemExit(1)
    return value


def require_int(name):
    try:
        return int(require_env(name))
    except ValueError:
        print(f"invalid env: {name}", file=sys.stderr)
        raise SystemExit(1)


def is_numeric_only(text):
    """True for messages like '1', '2)', '3-5' or '№ 4' with no words."""
    return bool(text) and NUMERIC_ONLY_RE.fullmatch(text) is not None


def is_photo_message(message):
    """True for a photo or an image sent as a file."""
    if getattr(message, "photo", None) is not None:
        return True
    document = getattr(message, "document", None)
    mime_type = getattr(document, "mime_type", "") or ""
    return mime_type.startswith("image/")


def photo_group_key(message):
    """Albums share grouped_id, so notify once per album."""
    grouped_id = getattr(message, "grouped_id", None)
    return grouped_id or f"message:{message.id}"


def photo_notification(count):
    if count == 1:
        return "📷 У групу скинули фото"
    return f"📷 У групу скинули {count} фото"


def has_word_start(text, stem):
    """True when stem begins a word (Cyrillic-aware)."""
    return re.search(rf"(?<![а-яіїєґa-z]){re.escape(stem)}", text) is not None


def has_standalone_word(text, word):
    return (
        re.search(
            rf"(?<![а-яіїєґa-z]){re.escape(word)}(?![а-яіїєґa-z])", text
        )
        is not None
    )


def has_form_word(text):
    # форма / форми / форму / формі / формою, but not "формат"
    return (
        re.search(
            r"(?<![а-яіїєґ])форм(?:а|и|у|і|ою|ах|ам|ами)?(?![а-яіїєґ])",
            text,
        )
        is not None
    )


def has_page(text):
    return (
        "стор" in text
        or re.search(r"(?<![а-яіїєґa-z])ст\.", text) is not None
    )


def has_exercise(text):
    return "вправ" in text or "впр" in text or "№" in text


def has_homework_signs(text):
    return (
        has_standalone_word(text, "дз")
        or "д/з" in text
        or "домашн" in text
        or has_page(text)
        or has_exercise(text)
    )


def rule_classify(text):
    """Return (label, certain). Uncertain results may be refined by Gemini."""
    lower = text.casefold()

    homework = (
        has_standalone_word(lower, "дз")
        or "д/з" in lower
        or "домашн" in lower
        or has_page(lower)
        or has_exercise(lower)
    )
    tomorrow = has_word_start(lower, "завтра") or "післязавтра" in lower
    news = (
        tomorrow
        or any(stem in lower for stem in NEWS_STEMS)
        or has_form_word(lower)
    )

    # A long message without any homework signs counts as news.
    if len(text) > 300 and not homework:
        news = True

    # Homework + "tomorrow" is homework only with a page or exercise.
    if homework and tomorrow:
        if has_page(lower) or has_exercise(lower):
            return HW, True
        return NEWS, True

    if news:
        return NEWS, True
    if homework:
        return HW, True
    return SKIP, False


def gemini_classify(text, api_key):
    """Return (label_or_None, http_status_or_None). Never raises."""
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": GEMINI_PROMPT
                        + "\n\nПовідомлення:\n"
                        + text[:4000]
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 32,
        },
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request, timeout=GEMINI_TIMEOUT_SECONDS
        ) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        return None, exc.code
    except Exception:
        return None, None

    try:
        data = json.loads(raw.decode("utf-8"))
        candidates = data.get("candidates") or []
        if not candidates:
            return None, None
        parts = (candidates[0].get("content") or {}).get("parts") or []
        answer = "".join(
            part.get("text", "")
            for part in parts
            if not part.get("thought")
        ).strip()
        answer = answer.strip(" \t\r\n.,;:!?\"'«»").upper()
        if answer in (HW, NEWS, SKIP):
            return answer, None
        return None, None
    except Exception:
        return None, None


async def send_to_bot(client, bot, label, text):
    payload = f"#{label}\n{text.strip()}"
    for _ in range(3):
        try:
            await client.send_message(
                bot, payload, parse_mode=None, link_preview=False
            )
            return True
        except FloodWaitError as exc:
            wait = min(exc.seconds + 1, 600)
            print(f"flood wait: {wait}s", flush=True)
            await asyncio.sleep(wait)
        except (RPCError, OSError, ConnectionError) as exc:
            print(f"send error: {type(exc).__name__}", flush=True)
            await asyncio.sleep(3)
    return False


async def read_messages(client, entity):
    for _ in range(3):
        try:
            return await client.get_messages(entity, limit=MAX_MESSAGES)
        except FloodWaitError as exc:
            wait = min(exc.seconds + 1, 600)
            print(f"flood wait: {wait}s", flush=True)
            await asyncio.sleep(wait)
        except (RPCError, OSError, ConnectionError) as exc:
            print(f"read error: {type(exc).__name__}", flush=True)
            await asyncio.sleep(5)
    print("read failed", file=sys.stderr)
    return None


async def find_entity(client, group_id):
    try:
        return await client.get_entity(group_id)
    except (ValueError, KeyError):
        # A fresh StringSession has no entity cache, so look the id up in dialogs.
        async for dialog in client.iter_dialogs():
            if dialog.id == group_id:
                return dialog.entity
    return None


async def run():
    api_id = require_int("API_ID")
    api_hash = require_env("API_HASH")
    session = require_env("SESSION")
    group_id = require_int("GROUP_ID")
    bot = require_env("BOT").lstrip("@")
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip() or None

    cutoff = datetime.now(timezone.utc) - timedelta(minutes=LOOKBACK_MINUTES)
    counts = {HW: 0, NEWS: 0, PHOTO: 0, SKIP: 0}
    sent = 0
    failed = 0
    limited = 0
    would_send = 0
    numeric_skipped = 0
    gemini_calls = 0
    gemini_enabled = bool(gemini_key)
    last_gemini_call = None

    client = TelegramClient(StringSession(session), api_id, api_hash)
    await client.connect()
    try:
        if not await client.is_user_authorized():
            print("session is not authorized", file=sys.stderr)
            return 1

        entity = await find_entity(client, group_id)
        if entity is None:
            print("group not found", file=sys.stderr)
            return 1

        messages = await read_messages(client, entity)
        if messages is None:
            return 1

        candidates = [
            message
            for message in messages
            if message.date
            and message.date >= cutoff
            and (message.text or is_photo_message(message))
        ]
        candidates.sort(key=lambda message: (message.date, message.id))

        photo_counts = {}
        text_messages = []
        for message in candidates:
            if is_photo_message(message):
                key = photo_group_key(message)
                photo_counts[key] = photo_counts.get(key, 0) + 1
            elif message.text:
                text_messages.append(message)

        pending = []
        for photo_count in photo_counts.values():
            counts[PHOTO] += 1
            pending.append((PHOTO, photo_notification(photo_count)))

        for message in text_messages:
            text = message.text.strip()
            if not text:
                counts[SKIP] += 1
                continue

            if is_numeric_only(text):
                counts[SKIP] += 1
                numeric_skipped += 1
                continue

            label, certain = rule_classify(text)

            if (
                not certain
                and gemini_enabled
                and gemini_calls < GEMINI_MAX_CALLS
            ):
                if last_gemini_call is not None:
                    pause = GEMINI_PAUSE_SECONDS - (
                        time.monotonic() - last_gemini_call
                    )
                    if pause > 0:
                        await asyncio.sleep(pause)
                gemini_label, status = gemini_classify(text, gemini_key)
                gemini_calls += 1
                last_gemini_call = time.monotonic()
                if status == 429:
                    # No retries after a quota error; use rules for the rest.
                    gemini_enabled = False
                if gemini_label in (HW, NEWS, SKIP):
                    label = gemini_label

            counts[label] += 1
            if label != SKIP:
                pending.append((label, text))

        if MAX_SEND and len(pending) > MAX_SEND:
            limited = len(pending) - MAX_SEND
            pending = pending[-MAX_SEND:]

        if DRY_RUN:
            would_send = len(pending)
        else:
            for label, text in pending:
                if await send_to_bot(client, bot, label, text):
                    sent += 1
                else:
                    failed += 1
    finally:
        await client.disconnect()

    dry_run_note = f" dry_run=1 would_send={would_send}" if DRY_RUN else ""
    print(
        f"messages={len(candidates)} hw={counts[HW]} news={counts[NEWS]} "
        f"photo={counts[PHOTO]} skip={counts[SKIP]} "
        f"numeric_skipped={numeric_skipped} gemini_calls={gemini_calls} "
        f"sent={sent} failed={failed} limited={limited}{dry_run_note}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(run()))
    except SystemExit:
        raise
    except Exception as exc:
        # Never print message text, names or ids.
        print(f"fatal: {type(exc).__name__}", file=sys.stderr)
        sys.exit(1)
