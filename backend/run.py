"""
Local development entry point.

Production deployments should use a WSGI server (gunicorn, uwsgi, ...)
pointed at `app:create_app()` instead of running this file directly.
Example: gunicorn "app:create_app()"
"""

import os

from dotenv import load_dotenv

# Load .env before importing the app so os.environ is populated
# for app/config.py to read.
load_dotenv()

from app import create_app  # noqa: E402

app = create_app(os.environ.get("FLASK_ENV", "development"))

if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=app.config["DEBUG"],
    )
