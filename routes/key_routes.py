# routes/key_routes.py
"""Endpoints for the signed-in user's own LLM API keys."""

from flask import Blueprint, jsonify, request, session

from modules import user_keys

key_bp = Blueprint('keys', __name__)


def _uid():
    return session.get('aiva_user_id')


@key_bp.before_request
def _need_sign_in():
    # Keys belong to an account, never to an anonymous browser session.
    if not _uid():
        return jsonify({'error': 'Sign in first.'}), 401


@key_bp.route('/api/user/llm-keys', methods=['GET'])
def list_keys():
    return jsonify(user_keys.list_keys(_uid()))


@key_bp.route('/api/user/llm-keys/<provider>', methods=['PUT'])
def save_key(provider):
    data = request.get_json(silent=True) or {}
    err = user_keys.save_key(_uid(), provider, data.get('api_key', ''),
                             data.get('model', ''), data.get('base_url', ''))
    if err:
        return jsonify({'error': err}), 400
    return jsonify(user_keys.list_keys(_uid()))


@key_bp.route('/api/user/llm-keys/<provider>', methods=['DELETE'])
def delete_key(provider):
    user_keys.delete_key(_uid(), provider)
    return jsonify(user_keys.list_keys(_uid()))


@key_bp.route('/api/user/llm-keys/active', methods=['POST'])
def set_active():
    """Body {"provider": "openai"}; an empty provider switches back to the server default."""
    data = request.get_json(silent=True) or {}
    err = user_keys.set_active(_uid(), data.get('provider', ''))
    if err:
        return jsonify({'error': err}), 400
    return jsonify(user_keys.list_keys(_uid()))


@key_bp.route('/api/user/llm-keys/<provider>/test', methods=['POST'])
def test_key(provider):
    ok, message = user_keys.check_key(_uid(), provider)
    return jsonify({'ok': ok, 'message': message})
