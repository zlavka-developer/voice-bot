"""Who may use the bot.

The owner(s) come from the ALLOWED_USER_IDS / ADMIN_USER_IDS settings and can never be
removed from inside Telegram. Everyone else is added or removed by the owner right in the
chat (the bot asks the owner when a stranger writes); that list is kept in a JSON file in
the data directory so it survives restarts and redeploys.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

log = logging.getLogger(__name__)


class AccessStore:
    def __init__(self, path: Path, owners: frozenset[int], admins: frozenset[int] | None = None):
        self.path = path
        self.owners = owners                         # from settings: always allowed
        self.admins = admins if admins else owners   # may approve / remove others
        self.users: dict[int, dict] = {}             # added from Telegram: id -> {name, username, added}
        self.pending: dict[int, dict] = {}           # asked for access, owner has not answered yet
        self.blocked: set[int] = set()               # owner said no
        self._load()

    # ------------------------------------------------------------------ persistence

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError):
            log.exception("Could not read %s — starting with an empty access list", self.path)
            return
        self.users = {int(k): v for k, v in data.get("users", {}).items()}
        self.pending = {int(k): v for k, v in data.get("pending", {}).items()}
        self.blocked = {int(x) for x in data.get("blocked", [])}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {"users": self.users, "pending": self.pending, "blocked": sorted(self.blocked)},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ queries

    @property
    def open_to_everyone(self) -> bool:
        """No owner configured: the bot is not restricted at all."""
        return not self.owners

    def is_admin(self, user_id: int | None) -> bool:
        return user_id is not None and user_id in self.admins

    def is_allowed(self, user_id: int | None) -> bool:
        if self.open_to_everyone:
            return True
        return user_id is not None and (user_id in self.owners or user_id in self.admins or user_id in self.users)

    def is_blocked(self, user_id: int | None) -> bool:
        return user_id in self.blocked

    def describe(self, user_id: int) -> dict:
        return self.users.get(user_id) or self.pending.get(user_id) or {}

    # ------------------------------------------------------------------ changes

    def request(self, user_id: int, name: str, username: str | None) -> bool:
        """Record that a stranger asked for access. True if this is a new request."""
        if user_id in self.pending:
            return False
        self.pending[user_id] = {"name": name, "username": username or "", "asked": int(time.time())}
        self._save()
        return True

    def add(self, user_id: int, name: str = "", username: str | None = None) -> bool:
        """Allow a user. False if they were already allowed."""
        if self.is_allowed(user_id) and not self.open_to_everyone:
            self.pending.pop(user_id, None)
            return False
        known = self.pending.pop(user_id, {})
        self.blocked.discard(user_id)
        self.users[user_id] = {
            "name": name or known.get("name", ""),
            "username": username or known.get("username", ""),
            "added": int(time.time()),
        }
        self._save()
        return True

    def remove(self, user_id: int) -> bool:
        """Take access away from a user added in Telegram. Owners cannot be removed."""
        existed = self.users.pop(user_id, None) is not None
        if existed:
            self._save()
        return existed

    def deny(self, user_id: int) -> None:
        self.pending.pop(user_id, None)
        self.users.pop(user_id, None)
        self.blocked.add(user_id)
        self._save()
