"""Use a fresh local random value to prove the actual Hermes loop ran."""
import json
import sys
import secrets
import subprocess
import tempfile
import time
from pathlib import Path


def turn(d, prompt, resume=None):
    args = ['hermes-turbo', '--oneshot', '--format', 'stream-json',
            '--max-turns', '5', '-q', prompt]
    if '--default-tools' not in sys.argv:
        args.extend(['-t', 'file'])
    if resume:
        args += ['--resume', resume]
    start = time.monotonic()
    run = subprocess.run(args, cwd=d, text=True, capture_output=True, timeout=240, check=True)
    events = [json.loads(line) for line in run.stdout.splitlines() if line.startswith('{')]
    result = next(event for event in events if event['type']=='result')
    calls = [event for event in events if event['type']=='tool_use']
    print('Hermes', round(time.monotonic()-start,2), 's, tools', [c['name'] for c in calls],
          'usage', result.get('tokens'),flush=True)
    return result, events


def main():
    with tempfile.TemporaryDirectory(prefix='qwen4-test-') as d:
        path = Path(d)/'test.txt'
        session = None
        for n in range(2):
            nonce = 'Q4-'+secrets.token_hex(6)
            path.write_text('本地测试验证码为 '+nonce+'。\n')
            prompt = (f'请用 read_file 读取本地文件 {path}，仅回复文件中的验证码。请勿修改文件。'
                      if not n else f'文件 {path} 已更新，请重新调用 read_file，只回复新的验证码。')
            result, events = turn(d, prompt, session)
            assert any(e['type']=='tool_use' and e['name']=='read_file' for e in events)
            assert any(e['type']=='tool_result' and nonce in str(e.get('output')) for e in events)
            assert nonce in result['text']
            assert path.read_text()=='本地测试验证码为 '+nonce+'。\n'
            session = result['session_id']
        print('Hermes read_file and session resume passed')


if __name__=='__main__':
    main()
