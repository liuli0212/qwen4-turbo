"""Drive real session commands from Metal integration tests."""
from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import Sampling
from native_client import NativeClient, AgentRequestError

GREEDY = Sampling(temperature=0, top_p=1, top_k=0)


class Engine(NativeClient):
    def __init__(self, env=None, limit=65536):
        super().__init__()
        env = dict(os.environ, Q4_PERSIST="0") if env is None else env
        self.spawn(limit, env, persist=env.get("Q4_PERSIST") == "1")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stop()

    def generate(self, ids, n=1, sampling=GREEDY, *, eos=False, **options):
        handle = self.open(ids, n, sampling, eos=eos, **options)
        output = []
        try:
            while True:
                ended, block = self.step(handle)
                output.extend(block)
                if ended:
                    break
        except AgentRequestError:
            self.close(handle, False)
            raise
        return output, self.close(handle, True)


def counters(info):
    store = info["store"]
    return [int(store["enabled"]), store["written_bytes"], store["restored_tokens"], store["errors"]]
