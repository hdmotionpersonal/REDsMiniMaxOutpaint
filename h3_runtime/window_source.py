"""Bounded RGB storage for long clips using ComfyUI's video conversion."""
from collections import deque
from contextlib import contextmanager

import torch
import comfy.model_management


class WindowReader:
    def __init__(self, iterator, count, height, width):
        self.iterator = iterator
        self.shape = (count, height, width, 3)
        self.buffer = None
        self.start = self.end = 0

    def __len__(self):
        return self.shape[0]

    def read(self, start, length):
        end = min(start + length, len(self))
        if self.buffer is None:
            self.buffer = torch.empty((end-start, *self.shape[1:]), dtype=torch.float32, device="cpu")
        if not self.start <= start <= self.end or end <= self.end:
            raise ValueError("H3 source windows must advance sequentially")
        # Move shared frames in order. A single overlapping copy_ is invalid.
        for dest in range(self.end-start):
            self.buffer[dest].copy_(self.buffer[start-self.start+dest])
        for i in range(self.end, end):
            if i % 17 == 0:
                comfy.model_management.throw_exception_if_processing_interrupted()
            frame = next(self.iterator, None)
            if frame is None or frame.shape[:2] != self.shape[1:3]:
                raise ValueError("Video changed between H3 scan and window decode")
            target = self.buffer[i-start]
            src = torch.from_numpy(frame[..., :3])
            target.copy_(src)
            if src.dtype == torch.uint8:
                target.div_(255)
        self.start, self.end = start, end
        return self.buffer[:end-start]


@contextmanager
def open_source(filename, path, enabled, load_all):
    from comfy_api.latest import InputImpl
    video = InputImpl.VideoFromFile(str(path))
    if not enabled or not hasattr(video, "_decode_frames"):
        yield load_all(filename)
        return
    import av
    import numpy as np
    from comfy_api.latest._input_impl.video_types import last_decodable_audio_stream

    fps = float(video.get_frame_rate())
    if fps != 24:
        raise ValueError(f"H3 ReFrame requires 24 fps, received {fps}.")
    # Use the same trim, rotation, RGB conversion and audio selection as
    # VideoFromFile.get_components. Discard alpha and the first pass RGB.
    with av.open(str(path)) as container:
        stream = video._get_first_video_stream(container)
        stream.thread_type = "AUTO"
        sound = last_decodable_audio_stream(container)
        audio_frames = []
        count = 0
        for frame in video._decode_frames(container, stream, sound, audio_frames, deque(maxlen=0)):
            if count % 17 == 0:
                comfy.model_management.throw_exception_if_processing_interrupted()
            if not count:
                height, width = frame.shape[:2]
            count += 1
        if not count:
            raise ValueError("No video frames decoded")
        del frame
        if audio_frames:
            rate = int(sound.sample_rate)
            pcm = np.concatenate(audio_frames, axis=1)
            _, duration = video.get_active_trim_window()
            if duration:
                pcm = pcm[..., :int(duration * rate)]
            audio = {"waveform": torch.from_numpy(pcm).unsqueeze(0), "sample_rate": rate}
            audio_frames.clear()
        else:
            audio = {"waveform": torch.zeros(1,2,count*2000,device="cpu"), "sample_rate":48000}
    with av.open(str(path)) as container:
        stream = video._get_first_video_stream(container)
        stream.thread_type = "AUTO"
        iterator = video._decode_frames(container, stream, None, [], deque(maxlen=0))
        try:
            yield WindowReader(iterator, count, height, width), audio, fps
        finally:
            iterator.close()
