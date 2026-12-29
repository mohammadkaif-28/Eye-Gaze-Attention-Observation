import tempfile
import unittest
from pathlib import Path
from gaze.core import Interval
from scripts.benchmark_cpu import file_hash, verify_hash, latency_summary, observation_coverage, memory_snapshot, timed_call


class CPUBenchmarkTests(unittest.TestCase):
    def test_latency_uses_total_time_not_average_reciprocal(self):
        report = latency_summary([10, 30])
        self.assertEqual(report['mean_ms'], 20)
        self.assertEqual(report['serial_calls_per_second'], 50)
        for invalid in ([], [0], [-1], [float('nan')], [float('inf')]):
            with self.assertRaises(ValueError):
                latency_summary(invalid)

    def test_coverage_excludes_calibration_and_preserves_unavailable_time(self):
        intervals = [Interval(0, 5, 'indeterminate', 'not observable', 0, 'calibration'),
                     Interval(5, 8, 'up', 'valid', .7, ''),
                     Interval(8, 9, 'indeterminate', 'not observable', 0, 'closed'),
                     Interval(9, 10, 'left', 'valid', .7, '')]
        result = observation_coverage(intervals, 5, 10)
        self.assertEqual(result['available_seconds'], 4)
        self.assertEqual(result['unavailable_time_rate'], .2)
        with self.assertRaises(ValueError):
            observation_coverage(intervals, 5, 5)

    def test_hash_gate_detects_changed_checkpoint_or_video(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'asset'
            path.write_bytes(b'original')
            original = file_hash(path)
            self.assertEqual(verify_hash(path, original, 'Asset'), original)
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'differs'):
                verify_hash(path, original, 'Asset')

    def test_native_memory_and_timing_wrapper(self):
        snapshot = memory_snapshot()
        self.assertGreater(snapshot['process_lifetime_peak_rss_bytes'], 0)
        timings = []
        wrapped = timed_call(lambda value: value * 2, timings)
        self.assertEqual(wrapped(5), 10)
        self.assertEqual(len(timings), 1)
        self.assertGreater(timings[0], 0)


if __name__ == '__main__':
    unittest.main()
