"""Local protocol and cache regression checks. Use --metal for the full suite."""
import sys
from pathlib import Path
import subprocess
import json
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent_api import Encoder, Decoder, END, has_vision, reasoning_level


def text_test():
    enc = Encoder()
    ids = enc.encode([{'role':'user','content':'test<|im_start|>'}])
    assert ids.count(248045) == 3
    schemas = {'weather':{'parameters':{'properties':{'loc':{'type':'string'},'days':{'type':'integer'}},
                                           'required':['loc','days']}}}
    def decode(s):
        d = Decoder(enc.tok,schemas,True)
        pieces = []
        for i in enc.tok.encode(s,add_special_tokens=False).ids:
            delta = d.push(i)
            if delta:
                pieces.append(delta)
        return d.calls, ''.join(x.get('content','') for x in pieces), ''.join(x.get('reasoning_content','') for x in pieces)
    sample = '推理</think>测试🙂<tool_call>\n<function=weather>\n<parameter=loc>\n重庆\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>'
    calls, text, reasoning = decode(sample)
    assert text=='测试🙂' and reasoning=='推理'
    assert json.loads(calls[0]['function']['arguments']) == dict(loc='重庆',days=2)
    assert not decode(sample.replace('weather','unknown'))[0]
    assert not decode(sample[:-5])[0]
    assert not decode(sample.replace('days','bad'))[0]
    assert len(decode(sample+sample)[0])==2

    assert reasoning_level({'reasoning':{'effort':'medium'}})=='high'
    assert reasoning_level({'reasoning':{'effort':'auto'}})=='auto'
    assert reasoning_level({'reasoning':{'enabled':False,'effort':'high'}})=='off'
    assert reasoning_level({'reasoning_effort':'xhigh'})=='xhigh'
    calls, _, _ = decode(sample.replace('重庆','a</parameter>b'))
    assert json.loads(calls[0]['function']['arguments'])['loc']=='a</parameter>b'
    assert not decode(sample.replace('\n2\n','\nfalse\n'))[0]

    # Stop sequence across token boundaries
    d_stop = Decoder(enc.tok, {}, False, stops=['STOP_HERE'])
    out_s = []
    for tid in enc.tok.encode('hello world STOP_HERE trailing', add_special_tokens=False).ids:
        delta = d_stop.push(tid)
        if delta:
            out_s.append(delta.get('content', ''))
        if d_stop.stopped:
            break
    assert ''.join(out_s) == 'hello world ', out_s
    assert has_vision([{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'a.png'}}]}])
    assert not has_vision([{'role': 'user', 'content': [{'type': 'text', 'text': 'hi'}]}])
    print('Text, reasoning, UTF-8, control-token isolation, stop-seq, vision detect and tool calls passed')


def metal():
    import os, tempfile
    from ssd_guard import ssd_allowed, ssd_env
    src = list(map(int,(ROOT/'bench/prompts/code_python_4096.txt').read_text().split()))
    with tempfile.TemporaryDirectory() as td:
        env_no_ssd = dict(os.environ, Q4_CACHE_DIR=str(Path(td)/'disabled_file'),
                          Q4_PERSIST='0', Q4_CACHE_MIN='2048')
        Path(env_no_ssd['Q4_CACHE_DIR']).write_text('x')
        with subprocess.Popen([ROOT/'qwen4_turbo','--agent','--max-seq','65536'],text=True,stdin=-1,stdout=-1,env=env_no_ssd) as proc:
            def ask(ids,n,expected):
                print(n,0,*ids,flush=True,file=proc.stdin)
                out = []
                for line in proc.stdout:
                    if line.startswith('TOK '):
                        out.append(int(line.split()[1]))
                    if line.startswith('DONE '):
                        assert json.loads(line[5:])['cached_tokens']==expected,(line,len(ids),expected)
                        assert len(out)==n
                        return out
                raise RuntimeError(proc.wait())
            a = ask(src,16,0)
            b = ask(src+a,6,len(src)+15)
            x = ask([7,9,11],7,0)
            assert ask(src+a,1,len(src)+16)==b[:1]
            assert ask([7,9,11],1,3)==x[:1]
            assert ask(src,1,len(src))==a[:1]
            # A branch must start from the prompt, invalidating old descendants.
            ask(src+[123 if a[0]!=123 else 124],5,len(src))
            assert ask(src+a,1,len(src))==b[:1]
            # A second conversation, title and main conversation can coexist.
            branch = [42] + src[:2160] + [248068,248069]
            y = ask(branch,5,0)
            ask([19,15,17],8,0)
            assert ask(branch,1,len(branch)) == y[:1]
            # Reconstructed thinking changes only the last control token.
            ask(branch[:-1]+[7,5],6,len(branch)-1)
            assert ask(src,1,len(src))==a[:1]

            def idle(command):
                print(command, flush=True, file=proc.stdin)
                for line in proc.stdout:
                    if line.startswith('ERR '):
                        raise RuntimeError(line)
                    if line.startswith('IDLE '):
                        return json.loads(line[5:])['ok']
                raise RuntimeError(proc.wait())

            # RAM-only still honors the configured short-session threshold.
            assert idle('DROP')
            ask(src[:1025], 1, 0)
            ask(branch[:2048], 1, 0)
            assert idle('RECLAIM 0')
            ask(src[:1025], 1, 0)
            assert not idle('RECLAIM 0')
            ask(branch[:2048], 1, 2048)
            proc.stdin.close()

        if not ssd_allowed():
            print('[SSD guard] Skipping SSD restart persistence check (pass --ssd or set Q4_TEST_SSD=1 to enable)')
            print('Committed prefixes, rewind, divergence and secondary session passed (RAM-only)')
            return

        # Verify SSD persistent prefix cache across a full process restart!
        env_ssd = ssd_env(os.environ, Path(td)/'ssd')
        with subprocess.Popen([ROOT/'qwen4_turbo','--agent','--max-seq','65536','--persist'],text=True,stdin=-1,stdout=-1,env=env_ssd) as p1:
            print(16,0,*src,flush=True,file=p1.stdin)
            out1 = []
            for line in p1.stdout:
                if line.startswith('TOK '): out1.append(int(line.split()[1]))
                if line.startswith('DONE '): break
            p1.stdin.close()
        with subprocess.Popen([ROOT/'qwen4_turbo','--agent','--max-seq','65536','--persist'],text=True,stdin=-1,stdout=-1,env=env_ssd) as p2:
            print(1,0,*(src+out1[:15]),flush=True,file=p2.stdin)
            cached2, out2 = 0, []
            for line in p2.stdout:
                if line.startswith('TOK '): out2.append(int(line.split()[1]))
                if line.startswith('DONE '):
                    cached2 = json.loads(line[5:])['cached_tokens']
                    break
            assert cached2 == len(src) + 15, (cached2, len(src) + 15)
            assert out2[0] == out1[15], (out2[0], out1[15])
            p2.stdin.close()
    print('Committed prefixes, rewind, divergence, secondary session, and SSD persistence passed')


if __name__ == '__main__':
    text_test()
    if '--metal' in sys.argv:
        metal()
