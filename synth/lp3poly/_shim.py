"""Stand-ins for the two lp3 base classes the ported polymer modules need."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Refusal(Exception):
    code = "REFUSED"

    def __init__(self, code: str | None = None, detail: str = "", *, field: str | None = None,
                 extra: dict[str, Any] | None = None):
        self.code, self.detail, self.field, self.extra = code or type(self).code, detail, field, dict(extra or {})
        super().__init__(f"{self.code}: {detail}" if detail else self.code)
