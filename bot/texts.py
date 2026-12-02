"""User-facing bot messages (Russian). HTML parse mode."""

from __future__ import annotations

from .premium import Icon

# Icons of the custom emoji pack "TG iOS & macOS Icons". The second value is the ordinary emoji
# people see when custom ones are unavailable (the bot's owner has no Telegram Premium).
ROBOT = Icon("5258093637450866522", "🤖")
MIC = Icon("5260652149469094137", "🎙")
CHECK = Icon("5260416304224936047", "✅")
CROSS = Icon("5260342697075416641", "❌")
EDIT = Icon("5258331647358540449", "✍️")
INFO = Icon("5258503720928288433", "ℹ️")
WARN = Icon("5258474669769497337", "❗️")
STAR = Icon("5258165702707125574", "⭐️")
LOCK = Icon("5258476306152038031", "🔒")
CLOCK = Icon("5258419835922030550", "🕔")
TIMER = Icon("5258258882022612173", "⏲")
TRASH = Icon("5258130763148172425", "🗑")
USERS = Icon("5258513401784573443", "👥")
NEW_USER = Icon("5258362837411045098", "👤")
DOWNLOAD = Icon("5258336354642697821", "⬇️")
FOLDER = Icon("5258389041006518073", "📂")
BULB = Icon("5258216851472654189", "💡")
LINES = Icon("5257965174979042426", "📝")
CYCLE = Icon("5260687119092817530", "🔄")
BOLT = Icon("5258152182150077732", "⚡️")
SPEAKER = Icon("5260325873688518261", "🔊")


def error(message: object) -> str:
    return f"{WARN} {message}"


def _any_text(max_chars: int) -> str:
    return f"текст до {max_chars} символов" if max_chars else "текст любой длины"


def start(max_chars: int, max_sample_seconds: int) -> str:
    return (
        f"{ROBOT} <b>Привет! Я клонирую голос и озвучиваю им текст.</b>\n\n"
        "<b>Как пользоваться:</b>\n"
        f"{MIC} <b>Шаг 1.</b> Выберите готовый голос: /voices — или пришлите <b>видео</b>, кружочек, "
        "голосовое или аудиофайл, где чётко слышно голос одного человека (лучше 30 сек – 2 мин), "
        "и я клонирую его. Музыку на фоне я уберу сам, но с чистой записью голос получится похожее.\n"
        f"{CHECK} <b>Шаг 2.</b> Если клонируете голос — подтвердите, что имеете право его использовать.\n"
        f"{EDIT} <b>Шаг 3.</b> Присылайте <b>{_any_text(max_chars)}</b> — я пришлю "
        "озвучку этим голосом. Длинный текст можно прислать и файлом .txt.\n\n"
        "Голос запоминается: можно присылать сколько угодно текстов подряд. "
        "Новое видео заменит голос.\n\n"
        f"{LINES} Пишите по-русски и со знаками препинания — на них я делаю паузы. Ударения и букву «ё» "
        "расставляю сам. Если слово всё же прозвучало не так, поставьте плюс перед ударной "
        "гласной: <code>з+амок</code> или <code>зам+ок</code>.\n\n"
        f"{INFO} Запись — до 20 МБ (ограничение Telegram для ботов); "
        f"используются первые {max_sample_seconds} сек звука.\n"
        "Я сам выберу из записи самый чистый фрагмент речи. Озвучка идёт на сервере бота "
        "без платных сервисов, поэтому длинный текст готовится несколько минут — "
        "я покажу прогресс.\n\n"
        "Команды:\n"
        "/voices — готовые голоса: послушать и выбрать\n"
        "/voice — каким голосом я сейчас говорю\n"
        "/delete — удалить мой голос\n"
        "/help — эта справка\n\n"
        f"{WARN} Клонируйте только <b>свой</b> голос или голос человека, который дал на это согласие. "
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
    f"\n\n{STAR} <b>Вы владелец бота.</b> Когда боту напишет новый человек, я пришлю вам заявку "
    "с кнопками «Разрешить» / «Отклонить».\n"
    "/users — кто имеет доступ (там же можно убрать человека)."
)
ACCESS_REQUESTED = (
    f"{LOCK} Этот бот приватный.\n"
    "Я отправил владельцу заявку на доступ — напишу вам, как только он ответит."
)
ACCESS_PENDING = f"{CLOCK} Заявка уже у владельца бота. Я напишу, когда он ответит."
ACCESS_GRANTED_USER = f"{CHECK} Владелец открыл вам доступ! Отправьте /start, чтобы начать."
ACCESS_REMOVED_USER = f"{LOCK} Владелец бота закрыл вам доступ."
# Button labels: the icon is attached separately (see ``Icon.button``).
ACCESS_ALLOW = "Разрешить"
ACCESS_DENY = "Отклонить"
ADMIN_ONLY = "Эта команда доступна только владельцу бота."
ADMIN_USAGE_ADD = "Напишите ID после команды, например: <code>/add 123456789</code>"
ADMIN_USAGE_REMOVE = "Напишите ID после команды, например: <code>/remove 123456789</code>"
ADMIN_OPEN_BOT = (
    "Сейчас бот открыт для всех: в настройках не задан владелец (ALLOWED_USER_IDS). "
    "Задайте его, чтобы управлять доступом."
)


def admin_request(user_id: int, name: str, username: str) -> str:
    return f"{NEW_USER} Новый человек просит доступ к боту:\n{_who(user_id, name, username)}"


def admin_granted(user_id: int, name: str = "", username: str = "") -> str:
    return f"{CHECK} Доступ открыт: {_who(user_id, name, username)}"


def admin_already(user_id: int) -> str:
    return f"У пользователя <code>{user_id}</code> уже есть доступ."


def admin_denied(user_id: int, name: str = "", username: str = "") -> str:
    return f"{CROSS} Отклонено: {_who(user_id, name, username)}\nПередумаете — <code>/add {user_id}</code>"


def admin_removed(user_id: int, existed: bool) -> str:
    if existed:
        return f"{TRASH} Доступ закрыт: <code>{user_id}</code>"
    return f"Пользователя <code>{user_id}</code> нет в списке (владельца удалить нельзя)."


def admin_users(owners: list[int], users: dict[int, dict], pending: dict[int, dict]) -> str:
    lines = [f"{USERS} <b>Кто может пользоваться ботом</b>", ""]
    lines += [f"{STAR} Владелец: <code>{uid}</code>" for uid in owners]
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
    return f"Убрать {name or user_id}"


DOWNLOADING = f"{DOWNLOAD} Получил файл, извлекаю голос…"
CANCELLED = f"{CROSS} Отменено. Образец удалён."
SAMPLE_EXPIRED = f"{TIMER} Образец устарел или бот перезапускался. Пришлите видео/аудио ещё раз."
BUSY = f"{CLOCK} Подождите, я ещё обрабатываю предыдущий запрос."
NO_VOICE = (
    f"{MIC} Сначала выберите готовый голос — /voices — или пришлите видео, кружочек, голосовое "
    "или аудио с голосом, который нужно клонировать."
)
UNSUPPORTED = f"{INFO} Я понимаю видео, кружочки, голосовые, аудиофайлы и текст."
UNSUPPORTED_DOC = (
    f"{INFO} Этот файл не похож на видео, аудио или текст. Пришлите видео, аудио, голосовое "
    "или текстовый файл .txt."
)
UNKNOWN_COMMAND = "Не знаю такой команды. /help — справка."
INTERNAL_ERROR = f"{WARN} Что-то пошло не так. Попробуйте ещё раз."
EMPTY_TEXT = "Пришлите непустой текст."
CONSENT_YES = "Это мой голос / есть согласие"
CONSENT_NO = "Отмена"
RESULT_CAPTION = f"{SPEAKER} Озвучка готова"
STOP_BUTTON = "Остановить"
STOPPING = f"{CLOCK} Останавливаю… Закончу текущий фрагмент и остановлюсь."
STOPPING_ALERT = "Останавливаю"
NOTHING_TO_STOP = "Сейчас ничего не озвучивается"
TEXT_FILE_EMPTY = f"{INFO} В этом файле нет текста."


def too_big_text_file(size_mb: float, limit_mb: int) -> str:
    return f"{FOLDER} Текстовый файл весит {size_mb:.1f} МБ — это больше {limit_mb} МБ. Разделите его на несколько файлов."


def too_big(size_mb: float) -> str:
    return (
        f"{FOLDER} Файл весит {size_mb:.1f} МБ, а Telegram разрешает ботам скачивать только до 20 МБ.\n"
        "Обрежьте или сожмите видео, либо просто запишите голосовое сообщение — "
        "30–60 секунд обычной речи хватит."
    )


def too_short(duration: float, min_seconds: int) -> str:
    return (
        f"{TIMER} Звука всего {duration:.0f} сек — этого мало для клонирования "
        f"(нужно минимум {min_seconds} сек, лучше 30+ сек). Пришлите запись подлиннее."
    )


def confirm_sample(duration: float, trimmed: bool) -> str:
    seconds = round(duration)
    note = " (взял начало записи)" if trimmed else ""
    hint = ""
    if duration < 20:
        hint = f"\n\n{BULB} Запись короткая — голос получится, но с 30–60 сек речи сходство будет лучше."
    return (
        f"{MIC} Образец готов: {seconds} сек{note}.{hint}\n\n"
        "Подтвердите, что это <b>ваш голос</b> или у вас есть <b>согласие</b> человека, "
        "чей это голос, на его клонирование."
    )


def cloned(max_chars: int, cleaned: bool = False) -> str:
    note = ""
    if cleaned:
        note = (
            f"{BOLT} В записи была музыка или шум — я отделил от них голос. Если в озвучке всё же "
            "слышен фон или голос не похож, пришлите запись без музыки: с ней сходство выше.\n\n"
        )
    return (
        f"{CHECK} <b>Голос клонирован!</b>\n\n{note}"
        f"Теперь присылайте {_any_text(max_chars)} — озвучу его этим голосом."
    )


def voice_status(has_voice: bool, preset_name: str = "") -> str:
    if preset_name:
        return (
            f"{MIC} Сейчас я говорю готовым голосом «{preset_name}». Присылайте текст.\n"
            "Сменить голос — /voices, клонировать свой — пришлите видео или аудио."
        )
    if has_voice:
        return (
            f"{MIC} Сейчас я говорю голосом, который вы клонировали. Присылайте текст — или новое "
            "видео, чтобы заменить голос. Готовые голоса — /voices."
        )
    return NO_VOICE


# --------------------------------------------------------------------------- ready-made voices

VOICES_TITLE = f"{SPEAKER} <b>Готовые голоса</b>"
VOICES_HINT = "Нажмите на имя, чтобы послушать, и «Выбрать» — чтобы я озвучивал этим голосом."
VOICES_OPEN_APP = "Открыть с прослушкой"
VOICES_PICK = "Выбрать"
VOICES_OWN = "Мой голос"
VOICES_NONE = "Готовых голосов в этой сборке бота нет. Пришлите видео или аудио — я клонирую голос из записи."
NO_OWN_VOICE = "У вас пока нет своего голоса. Пришлите видео или аудио — я клонирую голос из записи."
OWN_VOICE_SELECTED = f"{CHECK} Теперь я говорю <b>вашим</b> голосом. Присылайте текст."
MENU_BUTTON = "Голоса"


def voices_menu(voices: list[tuple[str, str]], current: str, has_own: bool) -> str:
    """``voices``: (name, about) of every ready-made voice; ``current``: the name in use."""
    lines = [VOICES_TITLE, ""]
    lines += [f"• <b>{name}</b> — {about}" for name, about in voices]
    lines += ["", VOICES_HINT]
    if current:
        lines += ["", f"Сейчас выбран: <b>{current}</b>."]
    elif has_own:
        lines += ["", "Сейчас я говорю голосом, который вы клонировали."]
    return "\n".join(lines)


def preset_selected(name: str) -> str:
    return f"{CHECK} Выбран голос <b>«{name}»</b>. Присылайте текст — озвучу его этим голосом."


def preview_caption(name: str, about: str) -> str:
    return f"{SPEAKER} <b>{name}</b> — {about}"


def deleted(existed: bool) -> str:
    if existed:
        return f"{TRASH} Ваш голос удалён."
    return "У вас нет сохранённого голоса."


def text_too_long(length: int, max_chars: int) -> str:
    return (
        f"{LINES} В тексте {length} символов, а максимум — {max_chars}. "
        f"Сократите на {length - max_chars} символов или разбейте на части."
    )


def _wait_note(loaded: bool, queue_length: int) -> str:
    notes = []
    if queue_length > 0:
        notes.append(f"{CLOCK} Сейчас в очереди: {queue_length}. Дождусь своей очереди.")
    if not loaded:
        notes.append(f"{BOLT} Загружаю нейросеть — первый запрос после перерыва немного дольше.")
    return ("\n\n" + "\n".join(notes)) if notes else ""


def cloning(loaded: bool, queue_length: int) -> str:
    return (
        f"{CYCLE} Клонирую голос: убираю фоновую музыку, если она есть, и ищу в записи самый чистый "
        "фрагмент речи… Это займёт до минуты."
        + _wait_note(loaded, queue_length)
    )


def _eta(seconds: float) -> str:
    if seconds < 50:
        return f"~{max(10, round(seconds / 10) * 10)} сек"
    minutes = max(1, round(seconds / 60))
    if minutes < 90:
        return f"~{minutes} мин"
    hours, minutes = divmod(round(minutes / 10) * 10, 60)
    return f"~{hours} ч {minutes} мин" if minutes else f"~{hours} ч"


def generating(length: int, seconds: float, loaded: bool, queue_length: int, parts: int = 1) -> str:
    note = f" Пришлю {parts} файлами, каждый — как только будет готов." if parts > 1 else ""
    return (
        f"{SPEAKER} Озвучиваю {length} символов… Примерно {_eta(seconds)}.{note}"
        + _wait_note(loaded, queue_length)
    )


def progress(length: int, done: int, total: int, part: int = 1, parts: int = 1) -> str:
    filled = round(10 * done / total)
    bar = "▓" * filled + "░" * (10 - filled)
    which = f"Часть {part} из {parts}\n" if parts > 1 else ""
    return f"{SPEAKER} Озвучиваю {length} символов…\n{which}{bar} {done}/{total} фрагментов"


def result_caption(part: int = 1, parts: int = 1) -> str:
    return f"{RESULT_CAPTION}: часть {part} из {parts}" if parts > 1 else RESULT_CAPTION


def sent_so_far(sent: int, parts: int) -> str:
    """What the user already has when a long voiceover stops before its end."""
    if parts <= 1 or sent <= 0:
        return ""
    return f" Готовые части ({sent} из {parts}) уже отправлены выше."


def stopped(sent: int, parts: int) -> str:
    return f"{CROSS} Остановил озвучку.{sent_so_far(sent, parts)}"
