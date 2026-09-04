"""Stable HTTP error contract shared by the API and frontend.

The legacy ``detail`` field is intentionally preserved while clients migrate.
New clients must branch on ``error.code`` and use ``error.location`` for UI
highlighting instead of parsing human-readable messages.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import HTTPException

from dsnnml.service.schemas import ApiError, ErrorLocation


def error_payload(
    code: str,
    message: str,
    *,
    field: Optional[str] = None,
    node_id: Optional[str] = None,
    stage_id: Optional[str] = None,
    component: Optional[str] = None,
    suggestion: str = "",
    retryable: bool = False,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a JSON-safe error object without depending on Pydantic major version."""
    error = ApiError(
        code=code,
        message=message,
        location=ErrorLocation(
            field=field,
            node_id=node_id,
            stage_id=stage_id,
            component=component,
        ),
        suggestion=suggestion,
        retryable=retryable,
        details=details or {},
    )
    if hasattr(error, "model_dump"):
        return error.model_dump(exclude_none=True)
    return error.dict(exclude_none=True)


class ApiHTTPException(HTTPException):
    """HTTP exception carrying both legacy detail and the stable error object."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        legacy_detail: Any = None,
        field: Optional[str] = None,
        node_id: Optional[str] = None,
        stage_id: Optional[str] = None,
        component: Optional[str] = None,
        suggestion: str = "",
        retryable: bool = False,
        details: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(
            status_code=status_code,
            detail=message if legacy_detail is None else legacy_detail,
            headers=headers,
        )
        self.error = error_payload(
            code,
            message,
            field=field,
            node_id=node_id,
            stage_id=stage_id,
            component=component,
            suggestion=suggestion,
            retryable=retryable,
            details=details,
        )
