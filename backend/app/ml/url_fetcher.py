"""
Secure remote CSV fetcher with SSRF protection.

Validates URLs against scheme, credential, hostname, and DNS/IP rules
(rejecting loopback, private, link-local, reserved, multicast, and cloud
metadata addresses on both the initial request and any HTTP redirects)
before downloading and validating CSV content.
"""

import ipaddress
from pathlib import PurePosixPath
import socket
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from app.errors.exceptions import ValidationAPIError
from app.ml.dataset import MIN_DATASET_ROWS, parse_csv_text

DEFAULT_URL_MAX_BYTES = 5 * 1024 * 1024  # 5 MB limit for remote CSV imports
DEFAULT_URL_TIMEOUT_SECONDS = 8.0
MAX_REDIRECTS = 3
MAX_URL_CSV_ROWS = 10000
MAX_URL_CSV_COLUMNS = 200

BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
    "instance-data",
}

DISALLOWED_CONTENT_TYPES = (
    "text/html",
    "application/xhtml+xml",
    "application/json",
    "application/javascript",
    "text/javascript",
    "image/",
    "audio/",
    "video/",
)


def _is_public_ip(ip_str: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped

    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    ):
        return False

    # Explicit cloud metadata IPv4 check (169.254.169.254)
    if str(ip_obj) == "169.254.169.254":
        return False

    return True


def validate_public_csv_url(url: str) -> str:
    """
    Validate that `url` is a safe public HTTP/HTTPS URL and that all of its
    DNS records resolve exclusively to public IP addresses.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValidationAPIError(
            "A valid HTTP/HTTPS CSV URL is required.",
            details={"csv_url": "Provide a non-empty public URL."},
        )

    cleaned = url.strip()
    if any(ch.isspace() for ch in cleaned):
        raise ValidationAPIError(
            "URL must not contain whitespace characters.",
            details={"csv_url": "Invalid URL format."},
        )

    try:
        parsed = urllib.parse.urlsplit(cleaned)
    except ValueError:
        raise ValidationAPIError(
            "Malformed URL.",
            details={"csv_url": "Unable to parse URL."},
        ) from None

    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise ValidationAPIError(
            "Only public 'http://' and 'https://' URLs are allowed.",
            details={"csv_url": f"Unsupported URL scheme '{scheme or 'none'}'."},
        )

    if parsed.username is not None or parsed.password is not None:
        raise ValidationAPIError(
            "URLs containing embedded credentials are not allowed.",
            details={"csv_url": "Remove username/password from the URL."},
        )

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise ValidationAPIError(
            "URL is missing a valid hostname.",
            details={"csv_url": "Hostname is required."},
        )

    if (
        hostname in BLOCKED_HOSTNAMES
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
        or hostname.endswith(".localhost")
    ):
        raise ValidationAPIError(
            "Access to local or internal hostnames is forbidden.",
            details={"csv_url": "Destination host is not a public address."},
        )

    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError:
        raise ValidationAPIError(
            "URL contains an invalid port.",
            details={"csv_url": "Invalid port number."},
        ) from None

    if port not in {80, 443}:
        raise ValidationAPIError(
            "Only standard HTTP (80) and HTTPS (443) ports are allowed for remote CSV URLs.",
            details={"csv_url": f"Port {port} is not permitted."},
        )

    # Literal IP check first
    try:
        ipaddress.ip_address(hostname)
        is_literal_ip = True
    except ValueError:
        is_literal_ip = False

    if is_literal_ip:
        if not _is_public_ip(hostname):
            raise ValidationAPIError(
                "Access to private, loopback, link-local, or reserved IP addresses is forbidden.",
                details={"csv_url": "Destination IP is not a public address."},
            )
        return cleaned

    # Resolve DNS and verify all resolved addresses are public
    try:
        addr_info = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise ValidationAPIError(
            "Unable to resolve the remote hostname.",
            details={"csv_url": "DNS lookup failed for the provided hostname."},
        ) from None

    if not addr_info:
        raise ValidationAPIError(
            "Unable to resolve the remote hostname.",
            details={"csv_url": "No DNS records returned for hostname."},
        )

    resolved_ips = {item[4][0] for item in addr_info if item and len(item) >= 5 and item[4]}
    if not resolved_ips or not all(_is_public_ip(ip_str) for ip_str in resolved_ips):
        raise ValidationAPIError(
            "URL resolves to a private, loopback, or restricted network address.",
            details={"csv_url": "Destination host is not publicly routable."},
        )

    return cleaned


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validates every redirect target against SSRF rules before following."""

    def __init__(self) -> None:
        super().__init__()
        self.redirect_count = 0

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.redirect_count += 1
        if self.redirect_count > MAX_REDIRECTS:
            raise ValidationAPIError(
                f"Remote URL exceeded the maximum redirect limit ({MAX_REDIRECTS}).",
                details={"csv_url": "Too many HTTP redirects."},
            )
        resolved_url = urllib.parse.urljoin(req.full_url, newurl)
        validate_public_csv_url(resolved_url)
        return super().redirect_request(req, fp, code, msg, headers, resolved_url)


def _infer_filename_from_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    name = PurePosixPath(parsed.path or "").name.strip()
    if not name:
        return "remote_dataset.csv"
    if not name.lower().endswith(".csv"):
        return f"{name}.csv"
    return name


def fetch_csv_from_url(
    url: str,
    *,
    max_bytes: int = DEFAULT_URL_MAX_BYTES,
    timeout_seconds: float = DEFAULT_URL_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """
    Safely download and validate a public CSV dataset from `url`.
    """
    clean_url = validate_public_csv_url(url)
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    req = urllib.request.Request(
        clean_url,
        headers={
            "User-Agent": "XRisk-Dataset-Importer/1.0",
            "Accept": "text/csv, text/plain;q=0.9, */*;q=0.1",
        },
        method="GET",
    )

    try:
        with opener.open(req, timeout=timeout_seconds) as resp:
            status_code = getattr(resp, "status", 200)
            if status_code != 200:
                raise ValidationAPIError(
                    f"Remote server returned HTTP {status_code}.",
                    details={"csv_url": f"Expected HTTP 200, received {status_code}."},
                )

            final_url = resp.geturl() or clean_url
            if final_url != clean_url:
                validate_public_csv_url(final_url)

            content_type = (resp.headers.get("Content-Type") or "").lower().split(";")[0].strip()
            if any(content_type.startswith(bad) for bad in DISALLOWED_CONTENT_TYPES):
                raise ValidationAPIError(
                    f"URL did not return a CSV file (received Content-Type '{content_type}').",
                    details={"csv_url": "URL must point directly to a raw CSV file, not an HTML or JSON page."},
                )

            content_length_hdr = resp.headers.get("Content-Length")
            if content_length_hdr and content_length_hdr.isdigit():
                if int(content_length_hdr) > max_bytes:
                    raise ValidationAPIError(
                        "Remote CSV file exceeds the maximum allowed download size.",
                        details={"max_size_bytes": max_bytes},
                    )

            raw_bytes = resp.read(max_bytes + 1)
    except ValidationAPIError:
        raise
    except urllib.error.HTTPError as exc:
        raise ValidationAPIError(
            f"Remote server returned HTTP {exc.code} while fetching the CSV URL.",
            details={"csv_url": f"HTTP {exc.code} response from remote server."},
        ) from None
    except (urllib.error.URLError, TimeoutError, socket.timeout):
        raise ValidationAPIError(
            "Unable to download CSV from the provided URL (connection failed or timed out).",
            details={"csv_url": "Remote host was unreachable or timed out."},
        ) from None
    except Exception:
        raise ValidationAPIError(
            "Failed to fetch CSV from the provided URL.",
            details={"csv_url": "Unexpected error while reading remote CSV stream."},
        ) from None

    if len(raw_bytes) > max_bytes:
        raise ValidationAPIError(
            "Remote CSV file exceeds the maximum allowed download size.",
            details={"max_size_bytes": max_bytes},
        )

    if not raw_bytes or not raw_bytes.strip():
        raise ValidationAPIError(
            "Remote URL returned an empty file.",
            details={"csv_url": "Downloaded file contains 0 bytes."},
        )

    if b"\x00" in raw_bytes[:4096]:
        raise ValidationAPIError(
            "Remote URL returned binary data instead of a UTF-8 CSV file.",
            details={"csv_url": "Binary responses are not supported."},
        )

    try:
        csv_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValidationAPIError(
            "Remote CSV file must be UTF-8 encoded.",
            details={"csv_url": "Unable to decode response as UTF-8 text."},
        ) from None

    leading_sample = csv_text.lstrip()[:64].lower()
    if leading_sample.startswith("<!doctype html") or leading_sample.startswith("<html"):
        raise ValidationAPIError(
            "URL returned an HTML webpage instead of a raw CSV dataset.",
            details={"csv_url": "Use a direct raw CSV link (e.g. raw.githubusercontent.com)."},
        )

    headers, rows = parse_csv_text(csv_text)
    if len(headers) > MAX_URL_CSV_COLUMNS:
        raise ValidationAPIError(
            f"Remote CSV has too many columns ({len(headers)}; maximum allowed is {MAX_URL_CSV_COLUMNS}).",
            details={"column_count": len(headers), "max_columns": MAX_URL_CSV_COLUMNS},
        )
    if len(rows) > MAX_URL_CSV_ROWS:
        raise ValidationAPIError(
            f"Remote CSV has too many rows ({len(rows)}; maximum allowed is {MAX_URL_CSV_ROWS}).",
            details={"row_count": len(rows), "max_rows": MAX_URL_CSV_ROWS},
        )
    if len(rows) < MIN_DATASET_ROWS:
        raise ValidationAPIError(
            f"Remote CSV has insufficient data ({len(rows)} rows; at least {MIN_DATASET_ROWS} rows required).",
            details={"row_count": len(rows), "min_required_rows": MIN_DATASET_ROWS},
        )

    return {
        "url": clean_url,
        "filename": _infer_filename_from_url(clean_url),
        "csv_text": csv_text,
        "headers": headers,
        "rows": rows,
        "row_count": len(rows),
        "column_count": len(headers),
        "preview_rows": rows[:5],
        "suggested_target": headers[-1],
    }
