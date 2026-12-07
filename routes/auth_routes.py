# routes/auth_routes.py
"""
Authentication routes module.
Handles login, logout, and access data endpoints.
"""

import os
import secrets
import logging
import time
import threading
from flask import Blueprint, request, jsonify, render_template, session, redirect, url_for
from modules.auth import (
    load_access_data,
    validate_designation,
    set_user_session,
    clear_user_session,
    require_login,
    create_local_user,
    verify_local_user,
    validate_new_credentials,
    email_in_use,
    login_session_user,
    google_login_from_credential,
)
from modules import access, cognito, email_otp, mailer

logger = logging.getLogger(__name__)

auth_bp = Blueprint('auth', __name__)

# ── Simple in-memory rate limiter for login ───────────────────────────────────
_login_attempts: dict = {}
_login_lock = threading.Lock()
_RATE_LIMIT_WINDOW = 60   # seconds
_RATE_LIMIT_MAX    = 5    # attempts per window per IP

# Sign-up has its own, looser bucket: every step (send code, check code, finish) counts.
_signup_attempts: dict = {}
_SIGNUP_WINDOW, _SIGNUP_MAX = 600, 20   # per IP per 10 minutes
_SIGNUP_SESSION_TTL = 30 * 60           # a verified email stays usable for 30 minutes

def _signup_rate_ok(ip: str) -> bool:
    now = time.time()
    with _login_lock:
        history = [t for t in _signup_attempts.get(ip, []) if now - t < _SIGNUP_WINDOW]
        if len(history) >= _SIGNUP_MAX:
            _signup_attempts[ip] = history
            return False
        history.append(now)
        _signup_attempts[ip] = history
        return True

def _login_rate_limit_ok(ip: str) -> bool:
    now = time.time()
    with _login_lock:
        history = [t for t in _login_attempts.get(ip, []) if now - t < _RATE_LIMIT_WINDOW]
        if len(history) >= _RATE_LIMIT_MAX:
            _login_attempts[ip] = history
            return False
        history.append(now)
        _login_attempts[ip] = history
        return True


@auth_bp.route('/')
def index():
    """Redirect directly to AIVA chat"""
    return redirect(url_for('auth.aiva'))


@auth_bp.route('/login')
def login():
    """Serve the AIVA login page (local accounts + optional Google Sign-In)."""
    if session.get('aiva_user_id'):
        return redirect(url_for('auth.aiva'))
    try:
        return render_template(
            'aiva_login.html',
            cognito_enabled=cognito.is_configured(),
            password_login=access.is_open(),
            denied=request.args.get('denied') == '1',
        )
    except Exception as e:
        return f"Template error: {e}", 500


# ── Cognito hosted sign-in (authorization code + PKCE) ───────────────────────

def _cognito_redirect_uri() -> str:
    return os.environ.get('COGNITO_REDIRECT_URI', '').strip() or url_for('auth.cognito_callback', _external=True)


@auth_bp.route('/auth/cognito/login')
def cognito_login():
    """Send the browser to the Cognito hosted login (sign in or sign up)."""
    if not cognito.is_configured():
        return redirect(url_for('auth.login'))
    verifier, challenge = cognito.new_pkce()
    state = secrets.token_urlsafe(24)
    session['cognito_state'] = state
    session['cognito_verifier'] = verifier
    provider = 'Google' if request.args.get('provider') == 'google' else ''
    return redirect(cognito.authorize_url(_cognito_redirect_uri(), state, challenge, provider,
                                                signup=request.args.get('mode') == 'signup'))


@auth_bp.route('/auth/callback')
def cognito_callback():
    """Finish the Cognito sign-in: exchange the code, verify the ID token, start the app session."""
    state = session.pop('cognito_state', None)
    verifier = session.pop('cognito_verifier', None)
    code = request.args.get('code', '')
    if (request.args.get('error') or not code or not state or not verifier
            or not secrets.compare_digest(state, request.args.get('state', ''))):
        return redirect(url_for('auth.login'))
    tokens = cognito.exchange_code(code, _cognito_redirect_uri(), verifier)
    claims = cognito.verify_id_token((tokens or {}).get('id_token', ''))
    if not claims:
        return redirect(url_for('auth.login'))
    email = access.verified_email(claims)
    if not access.email_allowed(email):
        clear_user_session()
        session['aiva_auth_via'] = 'cognito'   # lets /logout end the Cognito session too
        return redirect(url_for('auth.login', denied=1))
    user_id, display_name = cognito.user_from_claims(claims)
    login_session_user(user_id, display_name)
    session['aiva_email'] = claims.get('email', '')
    session['aiva_verified_email'] = email
    session['aiva_auth_via'] = 'cognito'
    return redirect(url_for('auth.aiva'))


@auth_bp.route('/chatbot')
@require_login
def chatbot():
    """Serve the main chatbot interface"""
    try:
        from flask import make_response
        response = make_response(render_template('chatbot_new.html'))
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        return response
    except Exception as e:
        return f"Template error: {e}", 500


@auth_bp.route('/aiva')
def aiva():
    """Serve the AIVA AI chat interface — requires a logged-in user."""
    if not session.get('aiva_user_id'):
        return redirect(url_for('auth.login'))
    if not session.get('user_designation'):
        session['user_designation'] = 'Admin'
    display_name = session.get('aiva_display_name') or \
        session.get('aiva_user_id', '').split(':', 1)[-1] or 'AIVA User'
    try:
        from flask import make_response
        response = make_response(render_template(
            'graphrag_chat_ui.html',
            user_name=display_name,
            user_email=session.get('aiva_verified_email', ''),
            user_initial=(display_name[:1] or 'A').upper(),
        ))
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        return response
    except Exception as e:
        return f"Template error: {e}", 500


@auth_bp.route('/api/login', methods=['POST'])
def api_login():
    """Handle user login"""
    client_ip = request.headers.get('X-Forwarded-For', request.remote_addr or '').split(',')[0].strip()
    if not _login_rate_limit_ok(client_ip):
        return jsonify({'error': 'Too many login attempts. Please wait and try again.'}), 429
    try:
        data = request.get_json()
        if not data or 'designation' not in data:
            return jsonify({'error': 'No designation provided'}), 400
        
        designation = data['designation'].strip()
        if not designation:
            return jsonify({'error': 'Empty designation'}), 400
        
        if not validate_designation(designation):
            return jsonify({'error': 'Invalid designation'}), 400
        
        set_user_session(designation)
        
        return jsonify({
            'message': 'Login successful',
            'designation': designation,
            'redirect_url': url_for('auth.chatbot')
        })
        
    except Exception as e:
        logger.error(f"Login API error: {e}")
        return jsonify({'error': 'Login failed'}), 500


# ── AIVA account auth (login page) ───────────────────────────────────────────

def _client_ip() -> str:
    return request.headers.get('X-Forwarded-For', request.remote_addr or '').split(',')[0].strip()


@auth_bp.route('/api/auth/signup/start', methods=['POST'])
def api_signup_start():
    """Step 1: take an email and send it a 6-digit code."""
    if not _signup_rate_ok(_client_ip()):
        return jsonify({'error': 'Too many attempts. Please wait a few minutes.'}), 429
    if not mailer.is_configured():
        return jsonify({'error': 'Email sign-up is not set up on this server yet.'}), 503
    email = email_otp.normalize_email((request.get_json(silent=True) or {}).get('email', ''))
    if not email_otp.valid_email(email):
        return jsonify({'error': 'Enter a valid email address.'}), 400
    if email_in_use(email):
        return jsonify({'error': 'That email already has an account. Sign in instead.'}), 409
    code, err = email_otp.issue(email)
    if err:
        return jsonify({'error': err}), 429
    sent = mailer.send(
        email, 'Your AIVA verification code',
        f'Your AIVA verification code is {code}.\n\nIt expires in 10 minutes. '
        'If you did not ask for it, you can ignore this email.')
    if not sent:
        email_otp.forget(email)
        return jsonify({'error': 'We could not send the email. Try again shortly.'}), 502
    session.pop('signup_email', None)
    return jsonify({'message': 'Code sent. Check your inbox.'})


@auth_bp.route('/api/auth/signup/verify', methods=['POST'])
def api_signup_verify():
    """Step 2: check the code. On success this browser may finish sign-up for that email."""
    if not _signup_rate_ok(_client_ip()):
        return jsonify({'error': 'Too many attempts. Please wait a few minutes.'}), 429
    data = request.get_json(silent=True) or {}
    email = email_otp.normalize_email(data.get('email', ''))
    ok, err = email_otp.check(email, data.get('code', ''))
    if not ok:
        return jsonify({'error': err}), 400
    session['signup_email'] = email
    session['signup_verified_at'] = time.time()
    return jsonify({'message': 'Email verified.'})


@auth_bp.route('/api/auth/signup/complete', methods=['POST'])
def api_signup_complete():
    """Step 3: with a verified email, set the password and pick a username."""
    if not _signup_rate_ok(_client_ip()):
        return jsonify({'error': 'Too many attempts. Please wait a few minutes.'}), 429
    email = session.get('signup_email')
    if not email or time.time() - session.get('signup_verified_at', 0) > _SIGNUP_SESSION_TTL:
        session.pop('signup_email', None)
        return jsonify({'error': 'Please verify your email first.', 'restart': True}), 403
    data = request.get_json(silent=True) or {}
    password = data.get('password', '')
    if password != data.get('confirm', ''):
        return jsonify({'error': 'The two passwords do not match.', 'field': 'password'}), 400
    err = validate_new_credentials(data.get('username', ''), password)
    if err:
        return jsonify({'error': err, 'field': 'password' if 'assword' in err else 'username'}), 400
    user_id, err = create_local_user(data.get('username', ''), password, email)
    if err:
        return jsonify({'error': err, 'field': 'username'}), 400
    session.pop('signup_email', None)
    session.pop('signup_verified_at', None)
    login_session_user(user_id, user_id.split(':', 1)[-1])
    session['aiva_email'] = email
    session['aiva_auth_via'] = 'password'
    return jsonify({'message': 'Account created', 'user_id': user_id,
                    'redirect_url': url_for('auth.aiva')}), 201


@auth_bp.route('/api/auth/login', methods=['POST'])
def api_auth_login():
    """Log in with a local account."""
    client_ip = request.headers.get('X-Forwarded-For', request.remote_addr or '').split(',')[0].strip()
    if not _login_rate_limit_ok(client_ip):
        return jsonify({'error': 'Too many attempts. Please wait and try again.'}), 429
    data = request.get_json(silent=True) or {}
    user_id = verify_local_user(data.get('username', ''), data.get('password', ''))
    if not user_id:
        return jsonify({'error': 'Invalid username or password'}), 401
    login_session_user(user_id, user_id.split(':', 1)[-1])
    session['aiva_auth_via'] = 'password'
    return jsonify({'message': 'Login successful', 'user_id': user_id,
                    'redirect_url': url_for('auth.aiva')})


@auth_bp.route('/api/auth/google', methods=['POST'])
def api_auth_google():
    """Log in with a Google Sign-In credential (ID token), verified server-side."""
    data = request.get_json(silent=True) or {}
    verified = google_login_from_credential(data.get('credential', ''))
    if not verified:
        return jsonify({'error': 'Google sign-in could not be verified'}), 401
    user_id, display_name = verified
    login_session_user(user_id, display_name)
    return jsonify({'message': 'Login successful', 'user_id': user_id,
                    'redirect_url': url_for('auth.aiva')})


@auth_bp.route('/api/auth/me', methods=['GET'])
def api_auth_me():
    """Return the logged-in user (login page uses this to skip itself)."""
    uid = session.get('aiva_user_id')
    return jsonify({'logged_in': bool(uid), 'user_id': uid})


@auth_bp.route('/logout')
def logout_page():
    """Log out and return to the login page."""
    via_cognito = session.get('aiva_auth_via') == 'cognito'
    clear_user_session()
    if via_cognito and cognito.is_configured():
        # also end the Cognito hosted-login session
        logout_uri = os.environ.get('COGNITO_LOGOUT_URI', '').strip() or url_for('auth.index', _external=True)
        return redirect(cognito.logout_url(logout_uri))
    return redirect(url_for('auth.login'))


@auth_bp.route('/api/logout', methods=['POST'])
def api_logout():
    """Handle user logout"""
    try:
        clear_user_session()
        return jsonify({'message': 'Logged out successfully', 'redirect_url': url_for('auth.login')})
    except Exception as e:
        logger.error(f"Logout API error: {e}")
        return jsonify({'error': 'Logout failed'}), 500


@auth_bp.route('/api/access-data')
def api_access_data():
    """Return valid designation names for the login page dropdown — no access matrix."""
    try:
        access_data = load_access_data()
        return jsonify({'designations': list(access_data.keys())})
    except Exception as e:
        logger.error(f"Access data API error: {e}")
        return jsonify({'error': 'Failed to load access data'}), 500