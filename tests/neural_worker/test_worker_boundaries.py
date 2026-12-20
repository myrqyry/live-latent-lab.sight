"""Run against either Sight worker with its local PyTorch runtime."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from quantized import Int8Linear
from still import main as still_main
from worker import read_frame


class WorkerBoundaryTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_unsupported_cuda_inputs_fall_back_without_changing_cache(self):
        engine = Int8Linear(min_features=16)
        x = torch.zeros((32, 64), device="cuda")
        weight = torch.zeros((32, 64), device="cuda")
        for activations, weights in (
            (torch.tensor(1.0, device="cuda"), weight),
            (x[0], weight),
            (x.int(), weight),
            (x, weight.int()),
            (x[:, :0], weight[:, :0]),
            (x[:0], weight),
        ):
            with self.subTest(shape=tuple(activations.shape), dtype=str(activations.dtype),
                              weight_dtype=str(weights.dtype)):
                self.assertIsNone(engine(activations, weights))
        self.assertEqual(engine.stats()["fallback_calls"], 6)
        self.assertEqual(engine.stats()["cached_weights"], 0)
        self.assertEqual(engine.stats()["quantized_calls"], 0)

    def test_stream_frame_buffers_are_writable_and_independently_owned(self):
        stream = io.BytesIO(b"abcdef")
        first = read_frame(stream, 3)
        second = read_frame(stream, 3)
        first_view = memoryview(first)
        self.assertFalse(first_view.readonly)
        first_view[0] = ord("X")
        self.assertEqual(first, b"Xbc")
        self.assertEqual(second, b"def")
        self.assertIsNone(read_frame(stream, 3))

    def test_invalid_still_args_do_not_create_output_or_touch_gpu(self):
        for flag, value, expected in (
            ("--width", "1", "at least 2"),
            ("--height", "0", "at least 2"),
            ("--intensity", "2", "must be in [0,1]"),
            ("--intensity", "nan", "must be in [0,1]"),
        ):
            with self.subTest(flag=flag, value=value), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "never-created"
                stderr = io.StringIO()
                argv = ["still.py", "--checkpoint", "unused.pt", "--input", "unused.png",
                        "--output-dir", str(output), flag, value]
                with patch("sys.argv", argv), contextlib.redirect_stderr(stderr), \
                     patch("torch.cuda.get_device_capability") as probe:
                    with self.assertRaises(SystemExit) as exc:
                        still_main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(expected, stderr.getvalue())
                probe.assert_not_called()
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
