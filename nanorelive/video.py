"""Decode SDR inputs and preserve their presentation timestamps in an H.264 replay."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from .scene import native_rgb


@dataclass(frozen=True)
class VideoClock:
    rate: Fraction
    base: Fraction
    ticks: list[int]
    end: int

    def __float__(self):
        return float(self.rate)


def read_video(path, *, window=None):
    import av
    from av.video.reformatter import ColorRange, Colorspace, VideoReformatter

    matrices = {1: Colorspace.ITU709, 4: Colorspace.FCC, 5: Colorspace.ITU601,
                6: Colorspace.ITU601, 7: Colorspace.SMPTE240M, 9: Colorspace.BT2020}
    start, stop = window if window is not None else (0, float("inf"))
    frames, ticks = [], []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        base = stream.time_base
        rate = stream.average_rate or stream.guessed_rate
        origin = end = None
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("Video frames need presentation timestamps")
            if origin is None:
                origin = frame.pts
            seconds = float((frame.pts - origin) * base)
            if seconds < start:
                continue
            if seconds >= stop:
                end = frame.pts
                break
            if frame.color_trc in (16, 18) or frame.color_primaries == 9:
                raise ValueError("Convert HDR or wide-gamut inputs to BT.709 SDR first")
            if frame.format.name.startswith(("rgb", "bgr", "gbr")):
                rgb = frame.to_ndarray(format="rgb24")
            else:
                full = frame.color_range == 2 or frame.format.name.startswith("yuvj")
                rgb = VideoReformatter().reformat(
                    frame, format="rgb24", src_colorspace=matrices.get(frame.colorspace, Colorspace.ITU601),
                    dst_colorspace=Colorspace.ITU709, src_color_range=ColorRange.JPEG if full else ColorRange.MPEG,
                    dst_color_range=ColorRange.JPEG, threads=2,
                ).to_ndarray()
            if frame.rotation:
                rgb = np.rot90(rgb, frame.rotation // 90).copy()
            frames.append(torch.from_numpy(rgb).permute(2, 0, 1))
            ticks.append(frame.pts)
        if not ticks or not rate or rate <= 0:
            raise ValueError("Choose a nonempty clip with a valid frame rate")
        if end is None:
            if stream.duration:
                end = (stream.start_time if stream.start_time is not None else origin) + stream.duration
            else:
                end = ticks[-1] + (ticks[-1] - ticks[-2] if len(ticks) > 1 else round(1 / (rate * base)))
    if any(b <= a for a, b in zip(ticks, ticks[1:] + [end], strict=True)):
        raise ValueError("Expected strictly increasing timestamps")
    clock = VideoClock(rate, base, [t - ticks[0] for t in ticks], end - ticks[0])
    return native_rgb(torch.stack(frames)), clock


def save_video(frames, clock, path):
    """Use display timestamps for a video input or a fixed rate for a recorded take."""
    import av
    from av.video.reformatter import ColorRange, Colorspace, VideoReformatter

    if not isinstance(clock, VideoClock):
        rate = Fraction(clock).limit_denominator(1000)
        clock = VideoClock(rate, 1 / rate, list(range(len(frames))), len(frames))
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending.mp4")
    durations = {a: b - a for a, b in zip(clock.ticks, clock.ticks[1:] + [clock.end], strict=True)}
    options = {"movflags": "+faststart+write_colr", "video_track_timescale": str(clock.base.denominator)}
    with av.open(str(temporary), mode="w", options=options) as video:
        stream = video.add_stream("libx264", rate=clock.rate.limit_denominator(1000))
        stream.width, stream.height, stream.pix_fmt = frames.shape[-1], frames.shape[-2], "yuv420p"
        stream.time_base = clock.base
        codec = stream.codec_context
        codec.time_base, codec.max_b_frames, codec.thread_count = clock.base, 0, 2
        codec.colorspace = codec.color_primaries = codec.color_trc = codec.color_range = 1
        codec.options = {"preset": "fast", "crf": "16", "tune": "zerolatency"}

        def write(packets):
            for packet in packets:
                packet.duration = durations[packet.pts]
                video.mux(packet)

        for tick, rgb in zip(clock.ticks, frames.permute(0, 2, 3, 1), strict=True):
            raw = av.VideoFrame.from_ndarray(rgb.contiguous().cpu().numpy(), format="rgb24")
            raw.color_range = 2
            frame = VideoReformatter().reformat(
                raw, format="yuv420p", src_colorspace=Colorspace.ITU709, dst_colorspace=Colorspace.ITU709,
                src_color_range=ColorRange.JPEG, dst_color_range=ColorRange.MPEG, threads=2,
            )
            frame.colorspace = frame.color_primaries = frame.color_trc = frame.color_range = 1
            frame.time_base, frame.pts = clock.base, tick
            write(stream.encode(frame))
        write(stream.encode())
    temporary.replace(path)
