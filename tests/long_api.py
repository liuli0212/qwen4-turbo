import os
from pathlib import Path
import time, sys, httpx, json
from openai import OpenAI
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from agent_api import Encoder,MODEL,KEY,LIMIT
from ssd_guard import ssd_allowed
ALLOW_SSD=ssd_allowed()
client=OpenAI(api_key=KEY.read_text().strip(),base_url='http://127.0.0.1:'+os.getenv('Q4_PORT','8317')+'/v1',max_retries=0,http_client=httpx.Client(trust_env=False,timeout=1000))
enc=Encoder()
# Simulate a large read-only tool result. No tool is executed.
def build(body):
    return [dict(role='user',content='查看下列记录，仅回复最后一行指定的核验码。'),dict(role='assistant',content='',tool_calls=[dict(id='example',type='function',function=dict(name='read_file',arguments='{"path":"report.txt"}'))]),dict(role='tool',tool_call_id='example',content=body+'\n核验码是 G7X。'),dict(role='user',content='请只回复最后一行的核验码。')]
size=LIMIT-64
source=''.join(f'Record {i}: subsystem {i%53} reported {i%127} events and {i%9} warnings.\n' for i in range(33000))
tokens=enc.data.encode(source,add_special_tokens=False).ids
body=enc.data.decode(tokens[:size-300])
for _ in range(4):
    messages=build(body)
    diff=size-len(enc.encode(messages))
    if diff==0:break
    body=body+' a'*diff if diff>0 else body[:len(body)+diff*2]
assert len(enc.encode(messages))==size
print('start',size,flush=True)
def run(messages):
    start=time.monotonic()
    text=''
    first=None
    extra={} if ALLOW_SSD else dict(q4_persist=False)
    for event in client.chat.completions.create(model=MODEL,messages=messages,max_tokens=32,stream=True,stream_options=dict(include_usage=True),extra_body=extra):
        if event.choices and event.choices[0].delta.content:
            if first is None:first=time.monotonic()-start
            text+=event.choices[0].delta.content
        if event.usage:
            usage=event.usage
    print(dict(prompt=usage.prompt_tokens,cached=usage.prompt_tokens_details.cached_tokens,out=usage.completion_tokens,result=text[:40],ttft=first,elapsed=time.monotonic()-start),flush=True)
    return text,usage
text,usage=run(messages)
assert usage.prompt_tokens==size
follow=messages+[dict(role='assistant',content=text),dict(role='user',content='再说一次。')]
if len(enc.encode(follow))<LIMIT:
    t,u=run(follow)
    assert u.prompt_tokens_details.cached_tokens>=size
text2,u=run(messages)
assert u.prompt_tokens_details.cached_tokens==size and text2==text
