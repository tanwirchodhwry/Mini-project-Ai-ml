"""Authentication helpers for SkyGuard."""

from __future__ import annotations

from functools import wraps

from flask import flash, redirect, request, session, url_for
from werkzeug.security import check_password_hash

import database


def current_user():
    """Return the signed-in user row, or None."""
    user_id = session.get("user_id")
    if user_id is None:
        return None
    return database.get_user_by_id(user_id)


def authenticate(username: str, password: str) -> database.sqlite3.Row | None:
    user = database.get_user(username)
    if user is not None and check_password_hash(user["password_hash"], password or ""):
        return user
    return None


def login_required(view):
    """Redirect anonymous visitors to the login page."""
    @wraps(view)
    def wrapper(*args, **kwargs):
        if session.get("user_id") is None:
            flash("Please sign in to continue.", "error")
            return redirect(url_for("login", next=request.url))
        return view(*args, **kwargs)
    return wrapper
