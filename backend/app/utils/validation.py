"""
Minimal, dependency-free request validation.

This gives the project a schema-based validation pattern (fields, types,
required-ness, custom validators) without depending on a package that may
not be installable in every environment. If/when the project adds
`marshmallow` or `pydantic`, `Schema.load()` below is the single seam to
swap out.
"""

from typing import Any, Callable
from flask import request

from app.errors.exceptions import ValidationAPIError


class Field:
    def __init__(
        self,
        field_type: type = str,
        required: bool = True,
        default: Any = None,
        validators: list[Callable[[Any], bool]] | None = None,
    ):
        self.field_type = field_type
        self.required = required
        self.default = default
        self.validators = validators or []


class Schema:
    """Subclass and declare `Field` class attributes to define a schema."""

    def _fields(self):
        return {
            name: value
            for name, value in vars(type(self)).items()
            if isinstance(value, Field)
        }

    def load(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValidationAPIError(
                "Request body must be a JSON object.",
                details={"body": "expected a JSON object"},
            )

        cleaned: dict = {}
        errors: dict = {}

        for name, field in self._fields().items():
            if name not in payload or payload[name] is None:
                if field.required:
                    errors[name] = "This field is required."
                else:
                    cleaned[name] = field.default
                continue

            value = payload[name]
            if not isinstance(value, field.field_type):
                errors[name] = f"Expected type {field.field_type.__name__}."
                continue

            for validator in field.validators:
                if not validator(value):
                    errors[name] = "Failed validation."
                    break
            else:
                cleaned[name] = value

        if errors:
            raise ValidationAPIError("Request validation failed.", details=errors)

        return cleaned


def validate_json(schema_cls: type[Schema]):
    """Decorator: parses & validates request.json against schema_cls, injects `validated_data`."""

    def decorator(view_func):
        def wrapper(*args, **kwargs):
            payload = request.get_json(silent=True)
            if payload is None:
                raise ValidationAPIError(
                    "Request body must be valid JSON.",
                    details={"body": "missing or invalid JSON"},
                )
            validated = schema_cls().load(payload)
            kwargs["validated_data"] = validated
            return view_func(*args, **kwargs)

        wrapper.__name__ = view_func.__name__
        return wrapper

    return decorator
