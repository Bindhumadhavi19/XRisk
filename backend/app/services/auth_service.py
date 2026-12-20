"""
Authentication and JWT token lifecycle service for XRisk.

Handles user registration, password hashing (Werkzeug scrypt/pbkdf2), credential
verification, signed HS256 JWT issuance, and strict token validation.
"""

from datetime import datetime, timedelta, timezone
import re
from typing import Any
import uuid

from flask import current_app
import jwt
from werkzeug.security import check_password_hash, generate_password_hash

from app.errors.exceptions import UnauthorizedAPIError, ValidationAPIError
from app.repositories.user_repository import UserRepository, to_public_user

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128


def _validate_email(raw_email: Any) -> str:
    if not isinstance(raw_email, str) or not raw_email.strip():
        raise ValidationAPIError(
            "Email address is required.",
            details={"email": "Provide a valid email address."},
        )
    cleaned = raw_email.strip().lower()
    if len(cleaned) > 254 or not EMAIL_REGEX.match(cleaned):
        raise ValidationAPIError(
            "Invalid email address format.",
            details={"email": "Provide a valid email address."},
        )
    return cleaned


def _validate_password_strength(raw_password: Any) -> str:
    if not isinstance(raw_password, str) or not raw_password:
        raise ValidationAPIError(
            "Password is required.",
            details={"password": "Provide a password."},
        )
    if len(raw_password) < MIN_PASSWORD_LENGTH or len(raw_password) > MAX_PASSWORD_LENGTH:
        raise ValidationAPIError(
            f"Password must be between {MIN_PASSWORD_LENGTH} and {MAX_PASSWORD_LENGTH} characters.",
            details={"password": f"Minimum length is {MIN_PASSWORD_LENGTH} characters."},
        )
    has_letter = any(ch.isalpha() for ch in raw_password)
    has_digit = any(ch.isdigit() for ch in raw_password)
    if not (has_letter and has_digit):
        raise ValidationAPIError(
            "Password must contain at least one letter and one digit.",
            details={"password": "Include both letters and numbers."},
        )
    return raw_password


def _validate_name(raw_name: Any) -> str:
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValidationAPIError(
            "Full name is required.",
            details={"name": "Provide a non-empty display name."},
        )
    cleaned = raw_name.strip()
    if len(cleaned) > 100:
        raise ValidationAPIError(
            "Name exceeds maximum allowed length (100 characters).",
            details={"name": "Maximum length is 100 characters."},
        )
    return cleaned


class AuthService:
    """Service managing registration, login, and JWT verification."""

    def __init__(self, user_repository: UserRepository | None = None) -> None:
        self._user_repository = user_repository

    @property
    def user_repository(self) -> UserRepository:
        if self._user_repository is None:
            self._user_repository = UserRepository()
        return self._user_repository

    def _jwt_secret(self) -> str:
        secret = current_app.config.get("JWT_SECRET_KEY")
        if not isinstance(secret, str) or len(secret) < 16:
            raise RuntimeError("JWT_SECRET_KEY is not properly configured.")
        return secret

    def _issue_access_token(self, user: dict[str, Any]) -> tuple[str, int]:
        expires_delta: timedelta = current_app.config.get(
            "JWT_ACCESS_TOKEN_EXPIRES", timedelta(minutes=60)
        )
        now = datetime.now(timezone.utc)
        exp = now + expires_delta
        payload = {
            "sub": user["user_id"],
            "email": user["email"],
            "name": user["name"],
            "role": user.get("role", "analyst"),
            "iat": int(now.timestamp()),
            "exp": int(exp.timestamp()),
            "jti": uuid.uuid4().hex,
        }
        token = jwt.encode(payload, self._jwt_secret(), algorithm="HS256")
        if isinstance(token, bytes):
            token = token.decode("utf-8")
        return token, int(expires_delta.total_seconds())

    def register_user(self, *, name: str, email: str, password: str) -> dict[str, Any]:
        """Register a new user account, hash password securely, and return JWT."""
        clean_name = _validate_name(name)
        clean_email = _validate_email(email)
        clean_password = _validate_password_strength(password)

        password_hash = generate_password_hash(clean_password)
        user = self.user_repository.create_user(
            email=clean_email,
            name=clean_name,
            password_hash=password_hash,
        )
        token, expires_in = self._issue_access_token(user)
        return {
            "access_token": token,
            "token_type": "Bearer",
            "expires_in": expires_in,
            "user": user,
        }

    def login_user(self, *, email: str, password: str) -> dict[str, Any]:
        """Verify email and password against stored hash and issue signed JWT."""
        clean_email = _validate_email(email)
        if not isinstance(password, str) or not password:
            raise ValidationAPIError(
                "Password is required.",
                details={"password": "Provide your password."},
            )

        user_doc = self.user_repository.find_by_email(clean_email)
        if not user_doc or not check_password_hash(
            str(user_doc.get("password_hash", "")), password
        ):
            raise UnauthorizedAPIError("Invalid email or password.")

        if not user_doc.get("is_active", True):
            raise UnauthorizedAPIError("Account is disabled.")

        public_user = to_public_user(user_doc) or {}
        token, expires_in = self._issue_access_token(public_user)
        return {
            "access_token": token,
            "token_type": "Bearer",
            "expires_in": expires_in,
            "user": public_user,
        }

    def verify_access_token(self, token: str) -> dict[str, Any]:
        """Validate JWT signature, expiration, and backing user account."""
        try:
            claims = jwt.decode(
                token,
                self._jwt_secret(),
                algorithms=["HS256"],
                options={"require": ["sub", "exp", "iat"]},
            )
        except jwt.ExpiredSignatureError:
            raise UnauthorizedAPIError(
                "Authentication token has expired. Please sign in again."
            ) from None
        except jwt.InvalidTokenError:
            raise UnauthorizedAPIError("Invalid authentication token.") from None

        user_id = claims.get("sub")
        if not isinstance(user_id, str) or not user_id.strip():
            raise UnauthorizedAPIError("Invalid authentication token subject.")

        user_doc = self.user_repository.find_by_user_id(user_id)
        if not user_doc or not user_doc.get("is_active", True):
            raise UnauthorizedAPIError("User account is no longer active or not found.")

        return to_public_user(user_doc) or {}
