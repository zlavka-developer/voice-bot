"""User-facing bot messages (Russian). HTML parse mode."""

from __future__ import annotations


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
        f"используются первые {max_sample_seconds} сек звука.\n"
        "Я сам выберу из записи самый чистый фрагмент речи. Озвучка идёт на сервере бота "
        "без платных сервисов, поэтому длинный текст готовится несколько минут — "
        "я покажу прогресс.\n\n"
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
CANCELLED = "❌ Отменено. Образец удалён."
SAMPLE_EXPIRED = "⌛️ Образец устарел или бот перезапускался. Пришлите видео/аудио ещё раз."
BUSY = "⏳ Подождите, я ещё обрабатываю предыдущий запрос."
NO_VOICE = (
    "🎤 Сначала пришлите видео, кружочек, голосовое или аудио с голосом, "
    "который нужно клонировать."
)
UNSUPPORTED = "🤔 Я понимаю видео, кружочки, голосовые, аудиофайлы и текст."
UNSUPPORTED_DOC = "🤔 Этот файл не похож на видео или аудио. Пришлите видео, аудио или голосовое."
UNKNOWN_COMMAND = "Не знаю такой команды. /help — справка."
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


def deleted(existed: bool) -> str:
    if existed:
        return "🗑 Ваш голос удалён."
    return "У вас нет сохранённого голоса."


def text_too_long(length: int, max_chars: int) -> str:
    return (
        f"✂️ В тексте {length} символов, а максимум — {max_chars}. "
        f"Сократите на {length - max_chars} символов или разбейте на части."
    )


def _wait_note(loaded: bool, queue_length: int) -> str:
    notes = []
    if queue_length > 0:
        notes.append(f"⏳ Сейчас в очереди: {queue_length}. Дождусь своей очереди.")
    if not loaded:
        notes.append("🧠 Загружаю нейросеть — первый запрос после перерыва дольше на ~1 минуту.")
    return ("\n\n" + "\n".join(notes)) if notes else ""


def cloning(loaded: bool, queue_length: int) -> str:
    return (
        "🧬 Клонирую голос: ищу в записи самый чистый фрагмент речи… Это займёт до минуты."
        + _wait_note(loaded, queue_length)
    )


def _eta(length: int) -> str:
    seconds = max(10, length // 8)  # ~8 characters per second on a typical CPU server
    if seconds < 60:
        return f"~{round(seconds, -1) or 10} сек"
    return f"~{round(seconds / 60)} мин"


def generating(length: int, loaded: bool, queue_length: int) -> str:
    return f"🗣 Озвучиваю {length} символов… Примерно {_eta(length)}." + _wait_note(loaded, queue_length)


def progress(length: int, done: int, total: int) -> str:
    filled = round(10 * done / total)
    bar = "▓" * filled + "░" * (10 - filled)
    return f"🗣 Озвучиваю {length} символов…\n{bar} {done}/{total} фрагментов"
