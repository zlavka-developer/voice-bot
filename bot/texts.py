"""User-facing bot messages (Russian). HTML parse mode."""

from __future__ import annotations

from html import escape

from .elevenlabs import ElevenLabsError


def start(max_chars: int, max_sample_seconds: int) -> str:
    return (
        "👋 <b>Привет! Я клонирую голос и озвучиваю им текст.</b>\n\n"
        "<b>Как пользоваться:</b>\n"
        "1️⃣ Пришлите <b>видео</b>, кружочек, голосовое или аудиофайл, где чётко слышно "
        "голос одного человека (лучше 30 сек – 2 мин, без музыки и шума).\n"
        "2️⃣ Подтвердите, что имеете право использовать этот голос.\n"
        f"3️⃣ Присылайте <b>текст до {max_chars} символов</b> — я пришлю аудио этим голосом.\n\n"
        "Голос запоминается: можно присылать сколько угодно текстов подряд. "
        "Новое видео заменит голос.\n\n"
        f"ℹ️ Файл — до 20 МБ (ограничение Telegram для ботов); "
        f"используются первые {max_sample_seconds // 60} мин звука.\n\n"
        "Команды:\n"
        "/voice — есть ли сохранённый голос\n"
        "/delete — удалить мой голос\n"
        "/help — эта справка\n\n"
        "⚠️ Клонируйте только <b>свой</b> голос или голос человека, который дал на это согласие. "
        "Выдавать себя за другого человека, обманывать или мошенничать с помощью "
        "чужого голоса запрещено."
    )


def no_access(user_id: int | None) -> str:
    return (
        "⛔️ Этот бот приватный.\n"
        f"Ваш Telegram ID: <code>{user_id}</code> — отправьте его владельцу бота, "
        "чтобы он добавил вас в ALLOWED_USER_IDS."
    )


DOWNLOADING = "📥 Получил файл, извлекаю голос…"
CLONING = "🧬 Клонирую голос… Обычно это занимает несколько секунд."
CANCELLED = "❌ Отменено. Образец удалён."
SAMPLE_EXPIRED = "⌛️ Образец устарел или бот перезапускался. Пришлите видео/аудио ещё раз."
BUSY = "⏳ Подождите, я ещё обрабатываю предыдущий запрос."
NO_VOICE = (
    "🎤 Сначала пришлите видео, кружочек, голосовое или аудио с голосом, "
    "который нужно клонировать."
)
VOICE_GONE = (
    "😕 Сохранённый голос не найден в ElevenLabs (возможно, его удалили). "
    "Пришлите видео/аудио ещё раз."
)
UNSUPPORTED = "🤔 Я понимаю видео, кружочки, голосовые, аудиофайлы и текст."
UNSUPPORTED_DOC = "🤔 Этот файл не похож на видео или аудио. Пришлите видео, аудио или голосовое."
UNKNOWN_COMMAND = "Не знаю такой команды. /help — справка."
NETWORK_ERROR = "🌐 Не удалось связаться с сервером озвучки. Попробуйте ещё раз через минуту."
INTERNAL_ERROR = "💥 Что-то пошло не так. Попробуйте ещё раз."
EMPTY_TEXT = "Пришлите непустой текст."
CONSENT_YES = "✅ Это мой голос / есть согласие"
CONSENT_NO = "❌ Отмена"


def too_big(size_mb: float) -> str:
    return (
        f"📦 Файл весит {size_mb:.1f} МБ, а Telegram разрешает ботам скачивать только до 20 МБ.\n"
        "Обрежьте или сожмите видео, либо просто запишите голосовое сообщение — "
        "30–60 секунд обычной речи хватит."
    )


def too_short(duration: float, min_seconds: int) -> str:
    return (
        f"⏱ Звука всего {duration:.0f} сек — этого мало для клонирования "
        f"(нужно минимум {min_seconds} сек, лучше 30+ сек). Пришлите запись подлиннее."
    )


def confirm_sample(duration: float, trimmed: bool) -> str:
    seconds = round(duration)
    note = " (взял начало записи)" if trimmed else ""
    hint = ""
    if duration < 20:
        hint = "\n\n💡 Запись короткая — голос получится, но с 30–60 сек речи сходство будет лучше."
    return (
        f"🎧 Образец готов: {seconds} сек{note}.{hint}\n\n"
        "Подтвердите, что это <b>ваш голос</b> или у вас есть <b>согласие</b> человека, "
        "чей это голос, на его клонирование."
    )


def cloned(max_chars: int) -> str:
    return (
        "✅ <b>Голос клонирован!</b>\n\n"
        f"Теперь присылайте текст до {max_chars} символов — озвучу его этим голосом."
    )


def voice_status(has_voice: bool) -> str:
    if has_voice:
        return "🎙 Голос сохранён. Присылайте текст — или новое видео, чтобы заменить голос."
    return NO_VOICE


def deleted(count: int) -> str:
    if count:
        return "🗑 Ваш голос удалён из ElevenLabs."
    return "У вас нет сохранённого голоса."


def text_too_long(length: int, max_chars: int) -> str:
    return (
        f"✂️ В тексте {length} символов, а максимум — {max_chars}. "
        f"Сократите на {length - max_chars} символов или разбейте на части."
    )


def generating(length: int) -> str:
    eta = "несколько секунд" if length < 500 else "до минуты" if length < 2500 else "1–2 минуты"
    return f"🗣 Озвучиваю {length} символов… Это займёт {eta}."


def elevenlabs_error(exc: ElevenLabsError) -> str:
    code = (exc.code or "").lower()
    msg = exc.message.lower()
    if code == "missing_api_key":
        return (
            "🛠 Бот ещё не до конца настроен: владелец не добавил ключ ElevenLabs "
            "(переменная ELEVENLABS_API_KEY). Попробуйте чуть позже."
        )
    if "quota" in code or "quota" in msg or "credits" in msg:
        return "💳 На аккаунте ElevenLabs закончились символы (кредиты). Пополните баланс или дождитесь обновления лимита."
    if "instant_voice_cloning" in code or "instant voice cloning" in msg or "can_not_use" in code:
        return (
            "🔒 Тариф ElevenLabs не позволяет клонировать голос. "
            "Нужна платная подписка (Starter или выше)."
        )
    if "voice_limit" in code or "voice_add_edit_limit" in code or "maximum amount of custom voices" in msg:
        return (
            "📛 Достигнут лимит голосов на аккаунте ElevenLabs. "
            "Удалите лишние голоса на elevenlabs.io (раздел Voices) или повысьте тариф."
        )
    if exc.http_status == 429 or "too_many" in code or "rate" in code:
        return "🚦 Слишком много запросов к ElevenLabs. Попробуйте через минуту."
    if "detected_unusual_activity" in code or "captcha" in code:
        return "🚫 ElevenLabs заблокировал запрос как подозрительный. Проверьте аккаунт на elevenlabs.io."
    if exc.http_status == 401 or code in {"invalid_api_key", "needs_authorization"}:
        return "🔑 Неверный или отключённый API-ключ ElevenLabs. Владельцу бота нужно проверить ELEVENLABS_API_KEY."
    return f"⚠️ Ошибка ElevenLabs: {escape(exc.message)}"
