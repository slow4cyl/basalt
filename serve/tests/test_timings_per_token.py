"""`timings_per_token`: the chunks of a stream carry the answer's live `timings` — tokens and ms so far, in
llama.cpp's field — so a client shows the speed while the tokens arrive.  The finish chunk keeps the engine's exact
figures.  Without the flag, only the finish chunk carries timings, as before."""
from pathlib import Path
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from serve.api.openai import checked_timings_per_token, openai_chunks
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, Event
from serve.live import LiveRequest
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
SCRIPT = ["Hello", " there", " world", "!"]


class TimingsPerToken(unittest.TestCase):
    def stream(self, req):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, SCRIPT), tok, TEMPLATE, model_name="m")
        live = LiveRequest("r1", None, None)
        ids = tok.encode("Hi")
        chunks = list(openai_chunks(svc, req, ids, False, None, len(SCRIPT) + 2, threading.Event(), live=live))
        return chunks, live

    def test_the_flag_attaches_live_timings_to_the_answer_chunks(self):
        chunks, live = self.stream({"stream": True, "timings_per_token": True})
        with_timings = [c for c in chunks if "timings" in c]
        self.assertGreater(len(with_timings), 1)                     # more than just the finish chunk
        counts = [c["timings"]["predicted_n"] for c in with_timings]
        self.assertEqual(counts, sorted(counts))                     # never goes backwards
        self.assertGreater(counts[-1], 0)
        for c in with_timings:
            self.assertIn("predicted_ms", c["timings"])
            self.assertGreaterEqual(c["timings"]["prompt_n"], 0)
        self.assertEqual(live.decoded, counts[-1])                   # the run counted every token it reported

    def test_rate_counts_intervals_from_first_token_and_preserves_engine_finish(self):
        live = LiveRequest("r", None, None)
        final = {"predicted_n": 3, "predicted_per_second": 450.0}

        def run(*args, **kwargs):
            live.t_decode = 10.0
            for live.decoded in range(1, 4):
                yield "event", Event("content", "x")
            yield "done", {"finish": "stop", "completion_tokens": 3, "timings": final}

        svc = SimpleNamespace(model="m", run=run)
        req = {"stream": True, "timings_per_token": True}
        with patch("serve.api.openai.time") as clock:
            clock.time.return_value = 10.0
            clock.monotonic.side_effect = [10.00005, 10.002, 10.004, 10.006]
            chunks = list(openai_chunks(svc, req, [1], False, None, 3, threading.Event(), live=live))
        rates = [c["timings"]["predicted_per_second"] for c in chunks[:-1] if "timings" in c]
        self.assertEqual(rates, [None, 500.0, 500.0])
        self.assertEqual(chunks[-1]["timings"], final)

    def test_without_the_flag_no_chunk_carries_live_timings(self):
        chunks, _ = self.stream({"stream": True})
        # the mock reports no engine clock, so the finish chunk has no engine figures either; what the flag gates
        # is the live ones on the answer's chunks
        self.assertFalse(any("timings" in c for c in chunks
                             if c["choices"] and c["choices"][0]["finish_reason"] is None))

    def test_a_non_boolean_is_a_400_before_streaming(self):
        with self.assertRaises(ValueError):
            checked_timings_per_token({"timings_per_token": "yes", "stream": True})
        self.assertFalse(checked_timings_per_token({"timings_per_token": True}))       # not a stream: no chunks


if __name__ == "__main__":
    unittest.main()
