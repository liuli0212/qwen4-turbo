import os
import base64
import io
import json
import urllib.request
from pathlib import Path

KEY = Path.home().joinpath('.hermes/qwen-turbo.key').read_text().strip()
HDR = {'Authorization': f'Bearer {KEY}', 'Content-Type': 'application/json'}


def post(payload):
    req = urllib.request.Request(
        'http://127.0.0.1:'+os.getenv('Q4_PORT','8317')+'/v1/chat/completions',
        data=json.dumps(payload).encode(),
        headers=HDR,
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.status, r.read().decode()


def main():
    st, body = post({
        'model': 'Qwen4-35B-A3B-oQ6e-mtp',
        'messages': [{'role': 'user', 'content': 'Use get_weather to check Beijing weather.'}],
        'tools': [{
            'type': 'function',
            'function': {
                'name': 'get_weather',
                'description': 'Get weather for a city',
                'parameters': {
                    'type': 'object',
                    'properties': {'city': {'type': 'string'}},
                    'required': ['city'],
                },
            },
        }],
        'tool_choice': 'auto',
        'max_tokens': 128,
        'stream': False,
    })
    print('TOOL:', st, body)

    from PIL import Image
    buf = io.BytesIO()
    Image.new('RGB', (64, 64), (255, 0, 0)).save(buf, format='PNG')
    b64 = base64.b64encode(buf.getvalue()).decode()
    st, body = post({
        'model': 'Qwen4-35B-A3B-oQ6e-mtp',
        'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'What color is this image? Reply in one word.'},
            {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{b64}'}},
        ]}],
        'max_tokens': 32,
        'stream': False,
    })
    print('VISION:', st, body)


if __name__ == '__main__':
    main()
