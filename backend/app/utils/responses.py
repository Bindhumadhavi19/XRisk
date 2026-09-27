"""
Consistent JSON response envelope used by every endpoint in the API.

Success:
{
  "success": true,
  "data": { ... },
  "message": "optional human readable message",
  "meta": { ... }        # optional, e.g. pagination
}

Error:
{
  "success": false,
  "error": {
    "code": "NOT_FOUND",
    "message": "Resource not found",
    "details": { ... }    # optional, e.g. field-level validation errors
  }
}
"""

from flask import jsonify


def success_response(data=None, message: str | None = None, status_code: int = 200, meta: dict | None = None):
    body = {"success": True, "data": data}
    if message is not None:
        body["message"] = message
    if meta is not None:
        body["meta"] = meta
    response = jsonify(body)
    response.status_code = status_code
    return response


def error_response(code: str, message: str, status_code: int = 400, details=None):
    body = {"success": False, "error": {"code": code, "message": message}}
    if details is not None:
        body["error"]["details"] = details
    response = jsonify(body)
    response.status_code = status_code
    return response
