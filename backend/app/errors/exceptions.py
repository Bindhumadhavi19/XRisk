"""
Custom exception hierarchy for the API.

Services and repositories should raise these instead of returning
error tuples, so error handling stays centralized in
app/errors/handlers.py rather than scattered across route functions.
"""


class APIError(Exception):
    """Base class for all handled API errors."""

    code = "API_ERROR"
    status_code = 400

    def __init__(self, message: str, details=None, status_code: int | None = None):
        super().__init__(message)
        self.message = message
        self.details = details
        if status_code is not None:
            self.status_code = status_code


class ValidationAPIError(APIError):
    code = "VALIDATION_ERROR"
    status_code = 422


class NotFoundAPIError(APIError):
    code = "NOT_FOUND"
    status_code = 404


class UnauthorizedAPIError(APIError):
    code = "UNAUTHORIZED"
    status_code = 401


class ForbiddenAPIError(APIError):
    code = "FORBIDDEN"
    status_code = 403


class ConflictAPIError(APIError):
    code = "CONFLICT"
    status_code = 409


class ServiceUnavailableAPIError(APIError):
    code = "SERVICE_UNAVAILABLE"
    status_code = 503
