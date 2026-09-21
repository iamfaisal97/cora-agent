"""Shared domain types with no dependency on graph or retrieval modules."""

from typing import Annotated, Literal

from pydantic import StringConstraints


RiskLevel = Literal["Low", "Medium", "High", "Critical"]
SensitivityLevel = Literal["public", "internal", "confidential", "restricted"]
Sha256Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
