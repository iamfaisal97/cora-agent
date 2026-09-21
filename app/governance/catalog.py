"""Static identity vocabulary kept separate from authorization policy."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


_CATALOG_PATH = Path(__file__).with_name("identity_catalog.yaml")


class IdentityCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    departments: tuple[str, ...] = Field(min_length=1, max_length=500)
    roles: tuple[str, ...] = Field(min_length=1, max_length=500)

    @field_validator("departments", "roles")
    @classmethod
    def _unique_nonblank(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not value for value in values) or len(set(values)) != len(values):
            raise ValueError("identity catalog values must be nonblank and unique")
        return values


@lru_cache(maxsize=1)
def load_identity_catalog() -> IdentityCatalog:
    with _CATALOG_PATH.open("r", encoding="utf-8") as stream:
        return IdentityCatalog.model_validate(yaml.safe_load(stream))

