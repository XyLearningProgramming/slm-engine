import json
import unittest
from unittest.mock import patch

import httpx

from bench.report import markdown_tables, prompt_waves, rows_main
from bench.scenario import Scenario, summarize
from bench.servers import servers
from bench.workload import chat


def summary(records, waves, key="slm-qwen35-x86"):
    scenario = Scenario(servers("0.36.0")[key], "main", 1024, 1, True, 1)
    return summarize(scenario, records, waves, [], {}, {}, 1, 0, 2)


def record(wave):
    return dict(wave=wave, prompt_tokens=1054, output_tokens=1, ttft_ms=5, e2el_ms=6, itl_ms=[])


class Accounting(unittest.IsolatedAsyncioTestCase):
    async def test_stream_time_and_usage(self):
        with patch("bench.workload.time") as clock:
            clock.time.return_value = 100
            clock.perf_counter.side_effect = [1, 1.5, 2]

            def response(request):
                clock.time.return_value = 101
                usage = dict(prompt_tokens=1054, completion_tokens=1, prompt_tokens_details={"cached_tokens": 1024})
                events = [{"choices": [{"delta": {"content": "yes"}}]}, {"usage": usage}]
                stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
                return httpx.Response(200, text=stream + "data: [DONE]\n\n")

            async with httpx.AsyncClient(transport=httpx.MockTransport(response)) as client:
                req = await chat(client, "http://test", "bench", "slm", "hi", cache_prompt=True, max_tokens=1)
        self.assertEqual(req["t_start"], 100)
        self.assertEqual(req["ttft_ms"], 500)
        self.assertEqual(req["prompt_cached"], 1024)
        result = summary([dict(req, wave=2)], [])
        self.assertEqual(result["prompt_evaluated_total"], 30)
        self.assertEqual(result["reused_tokens"], 1024)

    async def test_model_template_uses_the_same_thinking_setting_across_servers(self):
        def response(request):
            body = json.loads(request.content)
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(body["messages"], [{"role": "user", "content": "hi"}])
            return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n')

        async with httpx.AsyncClient(transport=httpx.MockTransport(response)) as client:
            for framework in ("slm", "llamacpp", "vllm"):
                await chat(client, "http://test", "bench", framework, "hi", cache_prompt=True, max_tokens=1)

    def test_fallback_requires_complete_counters(self):
        records = [dict(record(1), prompt_evaluated=1054), record(2)]
        cold = dict(prompt_tokens=1054, hits=0)
        warm = dict(prompt_tokens=1054, hits=832)
        result = summary(records, [cold, warm])
        self.assertEqual(result["reused_tokens"], 832)
        self.assertEqual(result["prompt_evaluated_total"], 1276)
        for incomplete in [[], [cold], [cold, dict(prompt_tokens=1054)]]:
            result = summary(records, incomplete)
            self.assertIsNone(result["reused_tokens"])
            self.assertIsNone(result["prompt_evaluated_total"])

    def test_llama_timings_already_exclude_reuse(self):
        result = summary([dict(record(2), prompt_evaluated=30)], [], "llamacpp-qwen35")
        self.assertEqual(result["reused_tokens"], 1024)
        self.assertEqual(result["prompt_evaluated_source"], "timings.prompt_n")

    def test_kv_profiles_and_three_distinct_waves(self):
        for profile, dtype in [
            ("slm-qwen35-x86", "f16"),
            ("slm-qwen35-x86-q4", "q4"),
            ("slm-qwen35-x86-default", "q4"),
            ("slm-qwen35-scalar", "q4"),
        ]:
            records = [
                dict(record(i), prompt_cached=hit, prompt_evaluated=1054 - hit, ttft_ms=ms, e2el_ms=ms+10)
                for i, (hit, ms) in enumerate([(0, 17000), (832, 3900), (1024, 500)], 1)
            ]
            scenario = summary(records, [], profile)
            self.assertEqual(scenario["kv"], dtype)
            self.assertEqual(scenario["chat_template_kwargs"], {"enable_thinking": False})
            flags = scenario["flags"]
            self.assertEqual(flags[flags.index("--kv-cache-dtype") + 1], dtype)
            tagged = [dict(r, scenario=scenario["id"]) for r in records]
            row, = rows_main([scenario], tagged)
            self.assertEqual([w["cached_tokens"] for w in row["prompt_waves"]], [0, 832, 1024])
            report = markdown_tables([scenario], tagged)
            self.assertIn("| 2 | 1 | 3.900 | 832.0 |", report)
            self.assertIn("enable_thinking=false", report)
            scenario.pop("chat_template_kwargs")
            self.assertNotIn("enable_thinking=false", markdown_tables([scenario], tagged))
            self.assertIn("| 3 | 1 | 0.500 | 1024.0 |", report)

    def test_wave_counters_cover_all_repetitions_or_stay_unknown(self):
        rs = [record(2), record(2), {"wave": 2, "error": "timeout"}]
        one = {"waves": [dict(wave=2, n=1, hits=832)]}
        two = {"waves": [dict(wave=2, n=1, hits=1024)]}
        result, = prompt_waves([one, two], rs)
        self.assertEqual(result["cached_tokens"], 928)
        result, = prompt_waves([one], rs)
        self.assertIsNone(result["cached_tokens"])
