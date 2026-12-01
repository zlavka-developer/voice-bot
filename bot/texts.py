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
        "✍️ Пишите по-русски и со знаками препинания — на них я делаю паузы. Ударения и букву «ё» "
        "расставляю сам. Если слово всё же прозвучало не так, поставьте плюс перед ударной "
        "гласной: <code>з+амок</code> или <code>зам+ок</code>.\n\n"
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


# --------------------------------------------------------------------------- access


def _who(user_id: int, name: str = "", username: str = "") -> str:
    from html import escape

    label = f"<b>{escape(name)}</b>" if name else "Пользователь"
    if username:
        label += f" (@{escape(username)})"
    return f"{label}, ID <code>{user_id}</code>"


OWNER_HINT = (
    "\n\n👑 <b>Вы владелец бота.</b> Когда боту напишет новый человек, я пришлю вам заявку "
    "с кнопками «Разрешить» / «Отклонить».\n"
    "/users — кто имеет доступ (там же можно убрать человека)."
)
ACCESS_REQUESTED = (
    "⛔️ Этот бот приватный.\n"
    "Я отправил владельцу заявку на доступ — напишу вам, как только он ответит."
)
ACCESS_PENDING = "⏳ Заявка уже у владельца бота. Я напишу, когда он ответит."
ACCESS_GRANTED_USER = "✅ Владелец открыл вам доступ! Отправьте /start, чтобы начать."
ACCESS_REMOVED_USER = "Владелец бота закрыл вам доступ."
ACCESS_ALLOW = "✅ Разрешить"
ACCESS_DENY = "🚫 Отклонить"
ADMIN_ONLY = "Эта команда доступна только владельцу бота."
ADMIN_USAGE_ADD = "Напишите ID после команды, например: <code>/add 123456789</code>"
ADMIN_USAGE_REMOVE = "Напишите ID после команды, например: <code>/remove 123456789</code>"
ADMIN_OPEN_BOT = (
    "Сейчас бот открыт для всех: в настройках не задан владелец (ALLOWED_USER_IDS). "
    "Задайте его, чтобы управлять доступом."
)


def admin_request(user_id: int, name: str, username: str) -> str:
    return f"🙋 Новый человек просит доступ к боту:\n{_who(user_id, name, username)}"


def admin_granted(user_id: int, name: str = "", username: str = "") -> str:
    return f"✅ Доступ открыт: {_who(user_id, name, username)}"


def admin_already(user_id: int) -> str:
    return f"У пользователя <code>{user_id}</code> уже есть доступ."


def admin_denied(user_id: int, name: str = "", username: str = "") -> str:
    return f"🚫 Отклонено: {_who(user_id, name, username)}\nПередумаете — <code>/add {user_id}</code>"


def admin_removed(user_id: int, existed: bool) -> str:
    if existed:
        return f"🗑 Доступ закрыт: <code>{user_id}</code>"
    return f"Пользователя <code>{user_id}</code> нет в списке (владельца удалить нельзя)."


def admin_users(owners: list[int], users: dict[int, dict], pending: dict[int, dict]) -> str:
    lines = ["👥 <b>Кто может пользоваться ботом</b>", ""]
    lines += [f"👑 Владелец: <code>{uid}</code>" for uid in owners]
    if users:
        lines += ["", "Добавленные:"]
        lines += [f"• {_who(uid, u.get('name', ''), u.get('username', ''))}" for uid, u in users.items()]
    else:
        lines += ["", "Пока никого не добавлено."]
    if pending:
        lines += ["", "Ждут ответа:"]
        lines += [f"• {_who(uid, u.get('name', ''), u.get('username', ''))}" for uid, u in pending.items()]
    lines += [
        "",
        "Когда вам напишет новый человек, я пришлю заявку с кнопками.",
        "Вручную: <code>/add ID</code> — добавить, <code>/remove ID</code> — убрать.",
    ]
    return "\n".join(lines)


def remove_button(name: str, user_id: int) -> str:
    return f"❌ Убрать {name or user_id}"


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
        notes.append("🧠 Загружаю нейросеть — первый запрос после перерыва немного дольше.")
    return ("\n\n" + "\n".join(notes)) if notes else ""


def cloning(loaded: bool, queue_length: int) -> str:
    return (
        "🧬 Клонирую голос: ищу в записи самый чистый фрагмент речи… Это займёт до минуты."
        + _wait_note(loaded, queue_length)
    )


def _eta(seconds: float) -> str:
    if seconds < 50:
        return f"~{max(10, round(seconds / 10) * 10)} сек"
    return f"~{max(1, round(seconds / 60))} мин"


def generating(length: int, seconds: float, loaded: bool, queue_length: int) -> str:
    return f"🗣 Озвучиваю {length} символов… Примерно {_eta(seconds)}." + _wait_note(loaded, queue_length)


def progress(length: int, done: int, total: int) -> str:
    filled = round(10 * done / total)
    bar = "▓" * filled + "░" * (10 - filled)
    return f"🗣 Озвучиваю {length} символов…\n{bar} {done}/{total} фрагментов"
