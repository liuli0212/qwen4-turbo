#!/usr/bin/env python3
"""Interactive / single-prompt streaming CLI for qwen4-turbo (Apple Silicon native Metal engine)."""
import argparse
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BINARY = os.path.join(SCRIPT_DIR, "qwen4_turbo")
HOME = os.path.expanduser("~")

DEFAULT_MODEL = os.getenv("Q4_MODEL_DIR") or os.path.join(
    HOME, ".omlx/models/mlx-community/Qwen4-35B-A3B-oQ6e-mtp"
)
HERETIC_MODEL = os.path.join(
    HOME, ".omlx/models/dsif2012/Qwen4-35B-A3B-Heretic-oQ6e-mtp"
)
DEFAULT_DRAFT = os.getenv("Q4_DRAFT_DIR") or os.path.join(
    HOME, ".omlx/models/RadixArk/Qwen4-35B-A3B-Dflash2"
)


def load_tokenizer(model_dir):
    # Automatically add oMLX's site-packages for the native tokenizer if present
    omlx_sp = "/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages"
    if omlx_sp not in sys.path and os.path.isdir(omlx_sp):
        sys.path.append(omlx_sp)
    from tokenizers import Tokenizer

    for candidate in (
        os.path.join(model_dir, "tokenizer-compat", "tokenizer.json"),
        os.path.join(model_dir, "tokenizer.json"),
        os.path.join(DEFAULT_MODEL, "tokenizer-compat", "tokenizer.json"),
        os.path.join(DEFAULT_MODEL, "tokenizer.json"),
    ):
        if os.path.isfile(candidate):
            return Tokenizer.from_file(candidate)
    raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")


def main():
    ap = argparse.ArgumentParser(description="qwen4-turbo: Ultra-fast local Qwen4-35B-A3B + DFlash2 Metal engine")
    ap.add_argument("prompt", nargs="?", default=None, help="User prompt (reads stdin if omitted)")
    ap.add_argument("-i", "--interactive", action="store_true", help="Keep model loaded for independent one-line prompts")
    ap.add_argument("--heretic", action="store_true", help="Use Qwen4-35B-A3B-Heretic-oQ6e-mtp model")
    ap.add_argument("--model", default=None, help="Custom Qwen4-35B-A3B-oQ6e model directory")
    ap.add_argument("--draft", default=DEFAULT_DRAFT, help="DFlash2 draft model directory")
    ap.add_argument("--no-dflash", action="store_true", help="Disable DFlash2 speculative decoding (pure T=1)")
    ap.add_argument("--budget", type=float, default=None, help="Draft confidence budget (0 disables trimming)")
    ap.add_argument("--draft-vocab", type=int, default=None, help="Draft shortlist base size (248320 for full)")
    ap.add_argument("--think", action="store_true", help="Enable <think> reasoning mode")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max new tokens to generate (default: 512)")
    ap.add_argument("--max-seq", type=int, default=20480, help="Max sequence length (default: 20480)")
    args = ap.parse_args()

    if args.max_tokens < 1 or args.max_tokens >= args.max_seq:
        ap.error("Require 0 < max-tokens < max-seq")
    if args.interactive and args.prompt is not None:
        ap.error("Use stdin for interactive prompts")
    if not args.interactive:
        prompt = args.prompt if args.prompt is not None else sys.stdin.read().strip()
        if not prompt:
            ap.error("Provide a prompt argument or pipe text via stdin.")

    model_dir = args.model or (HERETIC_MODEL if args.heretic else DEFAULT_MODEL)
    tok = load_tokenizer(model_dir)
    from tokenizers.decoders import DecodeStream

    cmd = [BINARY, "--stream-ids", "--model", model_dir, "--draft", args.draft,
           "--max-tokens", str(args.max_tokens), "--max-seq", str(args.max_seq)]
    if args.no_dflash:
        cmd.append("--no-dflash")
    if args.budget is not None:
        cmd.extend(["--budget", str(args.budget)])
    if args.draft_vocab is not None:
        cmd.extend(["--draft-vocab", str(args.draft_vocab)])

    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, bufsize=1) as proc:
        while True:
            if args.interactive:
                try:
                    prompt = input("> " if sys.stdin.isatty() else "")
                except EOFError:
                    break
                if prompt.strip() == "/exit":
                    break
                if not prompt.strip():
                    continue
            formatted = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            if not args.think:
                formatted += "<think>\n</think>\n\n"
            ids = tok.encode(formatted, add_special_tokens=False).ids
            if len(ids) + args.max_tokens > args.max_seq:
                msg = f"{len(ids)} input + {args.max_tokens} output exceeds {args.max_seq}"
                if not args.interactive:
                    ap.error(msg)
                print(msg, file=sys.stderr)
                continue
            stream = DecodeStream(skip_special_tokens=False)
            print(" ".join(map(str, ids)), file=proc.stdin, flush=True)
            for line in proc.stdout:
                if line.strip() == "DONE":
                    break
                if line.startswith("TOK "):
                    tid = int(line[4:])
                    if tid not in (248044, 248046):
                        delta = stream.step(tok, tid)
                        if delta:
                            print(delta, end="", flush=True)
            else:
                raise SystemExit(proc.wait() or 1)
            print(flush=True)
            if not args.interactive:
                break
        proc.stdin.close()
        return proc.wait()


if __name__ == "__main__":
    sys.exit(main())
