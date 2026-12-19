"""Check a real multi-step read/write task using only new temporary files."""
from hermes_smoke import turn
from pathlib import Path
import secrets
import tempfile

def main():
    with tempfile.TemporaryDirectory(prefix='qwen4-copy-') as d:
        src = Path(d) / 'source.txt'
        dest = Path(d) / 'copy.txt'
        nonce = 'Q4-' + secrets.token_hex(6)
        src.write_text(nonce + '\n')
        prompt = (f'只在临时测试目录 {d} 内操作。请依次调用 read_file 读取 {src}、'
                  f'write_file 将其中的验证码原样写到新文件 {dest}、'
                  f'再用 read_file 读取新文件 {dest} 复核。仅回复复核后的验证码。'
                  '不要使用其他工具，不要修改源文件。')
        result, events = turn(d, prompt)
        calls = [e['name'] for e in events if e['type'] == 'tool_use']
        assert calls == ['read_file', 'write_file', 'read_file'], calls
        assert src.read_text() == nonce + '\n'
        assert dest.is_file() and not dest.is_symlink() and dest.read_text().strip() == nonce
        reads = [e for e in events if e['type']=='tool_result' and nonce in str(e.get('output'))]
        assert len(reads) >= 2 and nonce in result['text']
        print('Hermes temporary read/write/read passed')

if __name__ == '__main__':
    main()
