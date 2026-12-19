import os
"""Disconnect mid-stream, then verify a fresh generation and reasoning."""
import httpx
from pathlib import Path
h={'Authorization':'Bearer '+Path.home().joinpath('.hermes/qwen-turbo.key').read_text().strip()}
p='http://127.0.0.1:'+os.getenv('Q4_PORT','8317')+'/v1/chat/completions'
def payload(text):
    return dict(model='Qwen4-35B-A3B-oQ6e-mtp',messages=[dict(role='user',content=text)],max_tokens=256)
client=httpx.Client(trust_env=False,timeout=120)
with client.stream('POST',p,json=dict(**payload('Write out the list of all numbers from 1 through 1000.'),stream=True),headers=h) as reply:
    reply.raise_for_status()
    for line in reply.iter_lines():
        if '"content"' in line:break
    else:raise AssertionError('missing text before disconnect')
r=client.post(p,json=payload('只回答 6 加 7 的计算结果'),headers=h)
r.raise_for_status()
s=r.json()['choices'][0]['message']['content']
print('post-disconnect answer:',s[:24])
assert '13' in s
r=client.post(p,json=dict(**payload('只回答 6 加 7 的计算结果'),reasoning=dict(effort='low')),headers=h)
r.raise_for_status()
m=r.json()['choices'][0]['message']
print('separate reasoning:', bool(m.get('reasoning_content')),'answer:',(m['content'] or '')[:24])
assert m.get('reasoning_content') and '13' in (m.get('content') or '')
