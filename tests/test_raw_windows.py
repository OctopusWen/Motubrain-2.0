import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
import torch
from PIL import Image

from motubrain2.data.raw import read_observation


class RawWindows(unittest.TestCase):
    def test_indexed_video_matches_image_sequence_including_repeats(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with av.open(str(root / "frames.mkv"), mode="w") as container:
                stream = container.add_stream("ffv1", rate=5)
                stream.width, stream.height, stream.pix_fmt = 16, 16, "bgr0"
                for i in range(3):
                    pixels = np.zeros((16, 16, 3), dtype=np.uint8)
                    pixels[:, :8, :] = (i * 70, 80, 150)
                    Image.fromarray(pixels).save(root / f"{i}.png")
                    frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            indices = [0, 2, 2]
            record = {
                "cameras": {
                    "images": [f"{i}.png" for i in indices],
                    "stream": {"video": "frames.mkv", "indices": indices},
                }
            }
            frames = read_observation(record, root)["cameras"]
            torch.testing.assert_close(frames["images"], frames["stream"])
            record["cameras"]["stream"]["indices"] = [3]
            with self.assertRaisesRegex(ValueError, "beyond"):
                read_observation(record, root)
