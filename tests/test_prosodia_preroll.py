import unittest
from unittest.mock import Mock

import numpy as np

from backend.prosodia.engine import ProsodiaTurnManager


class ProsodiaPrerollTests(unittest.TestCase):
    def test_suppressed_probe_does_not_reappear_in_next_turn(self):
        for avatar_still_speaking in (False, True):
            with self.subTest(avatar_still_speaking=avatar_still_speaking):
                bundle = Mock()
                stream = bundle.pipeline.stream.return_value
                stream.tokens = 0
                bundle.pipeline.predict.return_value = 0.9
                manager = ProsodiaTurnManager(bundle)
                packets = []

                def send_window(speech, avatar_speaking):
                    stream.push.return_value = [float(speech)]
                    events = []
                    for _ in range(8):
                        level = len(packets) + (2000 if speech else 0)
                        pcm = np.full(320, level, dtype="<i2")
                        packet = pcm.tobytes()
                        packets.append(packet)
                        _, emitted = manager.process_chunk_sync(
                            packet, pcm.astype(np.float32) / 32768, avatar_speaking
                        )
                        events.extend(emitted)
                    return events[-1]

                send_window(False, True)
                send_window(True, True)
                rejected = send_window(False, True)
                self.assertEqual(rejected.action, "backchannel_suppressed")
                self.assertEqual(rejected.audio_to_flush, [])

                boundary = len(packets)
                send_window(False, avatar_still_speaking)
                start = send_window(True, avatar_still_speaking)
                if avatar_still_speaking:
                    for _ in range(manager.BARGE_IN_CONFIRM_STEPS - 1):
                        start = send_window(True, True)
                    self.assertEqual(start.action, "barge_in_start")
                else:
                    self.assertEqual(start.action, "activity_start")
                self.assertEqual(len(start.audio_to_flush), len(packets[boundary:]))
                self.assertEqual(start.audio_to_flush, packets[boundary:])
