import os
"""Run against the local loopback server after installation."""
from pathlib import Path
import base64,io,json,urllib.request,urllib.error
from PIL import Image
key=Path.home().joinpath('.hermes/qwen-turbo.key').read_text().strip()

def query(text,**cfg):
    req=dict(model='Qwen4-35B-A3B-oQ6e-mtp',messages=[dict(role='user',content=text)],max_tokens=cfg.pop('max_tokens',32),**cfg)
    url='http://127.0.0.1:'+os.getenv('Q4_PORT','8317')+'/v1/chat/completions'
    with urllib.request.urlopen(urllib.request.Request(url,data=json.dumps(req).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'}),timeout=180) as r:
        result=json.load(r)
        print('result:',result['choices'][0]['message'].get('content'),result['usage']['prompt_tokens_details'])
        return result
for c in ('blue','green','red'):
    bio=io.BytesIO()
    Image.new('RGB',(288,256),c).save(bio,format='PNG')
    url='data:image/png;base64,'+base64.b64encode(bio.getvalue()).decode()
    r=query([dict(type='image_url',image_url=dict(url=url)),dict(type='text',text='What color is the image? Just the one English word.')])
    assert c in r['choices'][0]['message']['content'].lower()
try: query([dict(type='image_url',image_url=dict(url='file:///test.png'))])
except urllib.error.HTTPError as e: assert e.code==400
else:raise RuntimeError()
r=query('Only reply with the result of 2+2',temperature=0.2,top_k=1,seed=121)
z=query('Which letter comes after A? Answer with just that letter.',temperature=0.5,top_k=1,seed=7788)
assert 'B' in z['choices'][0]['message']['content']
r2=query('Only reply with the result of 2+2',temperature=0.2,top_k=1,seed=121)
assert r['choices'][0]['message']==r2['choices'][0]['message'] and '4' in r['choices'][0]['message']['content']
again=query('Only reply with the result of 2+2',temperature=0.2,top_k=1,seed=121)
assert again['usage']['prompt_tokens_details']['cached_tokens']==again['usage']['prompt_tokens']
assert r['choices'][0]['message']==again['choices'][0]['message']
q=query('Print numbers from 1 to 100 separated by spaces.',stop='5',max_tokens=128)
assert '5' not in q['choices'][0]['message']['content']
print('Smoke tests passed')
