import unittest
from unittest.mock import patch

from bench.avx2 import cpu_pair, plan
from bench.memory import resident, step_buffers
from bench.plot import comparison_values, reuse_values
from bench.report import rows_main


class Matrix(unittest.TestCase):
    def test_repetition_order_and_concurrency(self):
        scenarios = list(plan("test-engine"))
        self.assertEqual(len({s.id for s in scenarios}), 33)
        self.assertTrue(all(s.cache and s.waves == 3 and s.max_tokens == 64 for s in scenarios))
        for length in (256, 1024, 2048):
            cells = [s for s in scenarios if s.length == length]
            self.assertEqual([s.conc for s in cells], [1] * 7 + [2, 2, 4, 4])
            self.assertEqual(cells[6].server.kv, "f16")
            servers = [s.server.framework for s in cells[:6]]
            self.assertEqual(set(servers[:2]), {"slm", "llamacpp"})
            self.assertEqual(servers[:2], servers[2:4][::-1])
            self.assertEqual(servers[:2], servers[4:])

    def test_cpu_ids_must_be_on_different_physical_cores(self):
        with patch("pathlib.Path.read_text", side_effect=["0", "1", "2-3", "4-5", "2-3", "2-3"]):
            self.assertEqual(cpu_pair("1,0"), "0-1")
            self.assertEqual(cpu_pair("4,2"), "2,4")
            with self.assertRaises(ValueError):
                cpu_pair("2,3")

    def test_medians_by_stream_count_exclude_partial_starts(self):
        def start(name, slots, **kwargs):
            return dict(id=name, kind="main", cache=True, length=1024, conc=slots, server="slm", **kwargs)

        starts = [start("a", 2), start("b", 2, partial=True), start("c", 4, oom_killed=True)]
        requests = [
            dict(scenario="a", wave=wave, ttft_ms=1000 * wave + i * 500, tpot_ms=50, output_tokens=64)
            for wave in (1, 2, 3) for i in range(2)
        ]
        requests += [dict(scenario=s, wave=1, ttft_ms=5, tpot_ms=1, output_tokens=64) for s in ("b", "c")]
        pair, four = rows_main(starts, requests)
        self.assertEqual((pair["n_cold"], pair["n_warm"], pair["failed"]), (2, 4, 1))
        self.assertEqual((four["n_cold"], four["oom"], four["decode_tps"]), (0, 1, None))
        self.assertEqual(comparison_values(starts, requests, "slm"), {(2, 1024): (1.25, 3.25, 20), (4, 1024): None})
        with self.assertRaises(ValueError):
            comparison_values(starts, requests[1:], "slm")

    def test_reuse_uses_wave_counters_only_as_fallback(self):
        wave = {"waves": [dict(wave=2, hits=5, queries=10)]}
        direct = dict(wave=2, prompt_tokens=10, prompt_cached=7)
        data = {("s", 256, 1, "warm"): [(direct, wave), (dict(wave=2), wave)]}
        self.assertEqual(reuse_values("s", 256, data), [0.7, 0.5])


class Memory(unittest.TestCase):
    def test_single_stream_step_budget(self):
        sizes = step_buffers(425, 1)
        self.assertEqual(sum(sizes.values()), 48_049_280)
        self.assertEqual(sizes["Logits"], 993_280)
        self.assertEqual(sum(step_buffers(1, 0).values()), 110_720)
        self.assertEqual(sum(step_buffers(425, 4).values()), 48_049_280 + 3 * 993_280)

    def test_resident_pages_and_ambiguous_mapping(self):
        def mapping(size, rss, name=""):
            return (f"1000-2000 rw-p 00000000 00:00 0 {name}\n"
                    f"Size: {size} kB\nKernelPageSize: 4 kB\nRss: {rss} kB\n")

        pool = mapping(100, 4)
        smaps = mapping(120, 100, "/model.gguf") + mapping(32, 12, "[heap]") + pool + mapping(24, 8)
        result = resident(smaps, 96 * 1024)
        self.assertEqual(result, dict(rss=124 * 1024, pool=4096, gguf=100 * 1024, heap=12 * 1024,
                                      pool_mapping_bytes=100 * 1024, other=8 * 1024))
        with self.assertRaises(ValueError):
            resident(smaps + pool, 96 * 1024)
        with self.assertRaises(ValueError):
            resident(smaps, 80 * 1024)
