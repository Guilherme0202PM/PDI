from __future__ import annotations

import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    FadeIn,
    FadeTransform,
    GrowFromEdge,
    ImageMobject,
    Line,
    Rectangle,
    Scene,
    Square,
    Text,
    Transform,
    ValueTracker,
    VGroup,
    always_redraw,
    tempconfig,
)
from PIL import Image

from evaluation import ErrorLabel
from pipeline import TraceFrame
from plots import AQUA, BLUE, ERROR_COLORS, ERROR_NAMES, IMPROVED, NEUTRAL, ORANGE, WORSENED, step_visual

BACKGROUND = "#1a1a19"
TEXT_LIGHT, TEXT_MUTED = "#f0efec", "#8f8e88"
HIGHLIGHT = "#3987e5"
MAX_PICTURE_SIDE = 480
PICTURE_HEIGHT = 4.6
STEP_FONT, TITLE_FONT, LABEL_FONT = 17, 30, 20
METER_HEIGHT, METER_WIDTH = 4.2, 0.45
STEP_SECONDS, HOLD_SECONDS = 0.9, 0.5
BAR_WIDTH = 0.7
CHART_WIDTH, CHART_HEIGHT = 11.0, 4.6
QUALITIES = ("low_quality", "medium_quality", "high_quality")


@dataclass(frozen=True)
class AnimationFrame:
    title: str
    picture: np.ndarray
    dice: float | None


def as_rgb(picture: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(picture, cv2.COLOR_GRAY2RGB) if picture.ndim == 2 else picture


def shrink(picture: np.ndarray, max_side: int = MAX_PICTURE_SIDE) -> np.ndarray:
    scale = max_side / max(picture.shape[:2])
    if scale >= 1:
        return picture
    size = (round(picture.shape[1] * scale), round(picture.shape[0] * scale))
    return cv2.resize(picture, size, interpolation=cv2.INTER_AREA)


def animation_frames(frames: Sequence[TraceFrame]) -> list[AnimationFrame]:
    return [
        AnimationFrame(
            frame.name,
            shrink(as_rgb(step_visual(frame))),
            None if frame.evaluation is None else frame.evaluation.metrics.dice,
        )
        for frame in frames
    ]


def picture_mobject(picture: np.ndarray) -> ImageMobject:
    return ImageMobject(picture).set_height(PICTURE_HEIGHT).move_to(RIGHT * 0.4 + DOWN * 0.2)


def step_list(frames: Sequence[AnimationFrame]) -> VGroup:
    items = VGroup(
        *(Text(f"{i}. {frame.title}", font_size=STEP_FONT, color=TEXT_MUTED) for i, frame in enumerate(frames))
    )
    return items.arrange(DOWN, aligned_edge=LEFT, buff=0.16).to_edge(LEFT, buff=0.35)


def error_legend() -> VGroup:
    entries = [
        VGroup(
            Square(0.22, fill_color=ERROR_COLORS[label], fill_opacity=1, stroke_width=0),
            Text(ERROR_NAMES[label], font_size=16, color=TEXT_LIGHT),
        ).arrange(RIGHT, buff=0.12)
        for label in (ErrorLabel.TP, ErrorLabel.FP, ErrorLabel.FN)
    ]
    return VGroup(*entries).arrange(RIGHT, buff=0.45).to_edge(DOWN, buff=0.25)


class PipelineScene(Scene):
    frames: list[AnimationFrame] = []
    image_name: str = ""

    def construct(self) -> None:
        self.camera.background_color = BACKGROUND
        frames = self.frames
        steps = step_list(frames)
        title = Text(frames[0].title, font_size=TITLE_FONT, color=TEXT_LIGHT).to_edge(UP, buff=0.3)
        subtitle = Text(self.image_name, font_size=16, color=TEXT_MUTED).next_to(title, DOWN, buff=0.1)
        picture = picture_mobject(frames[0].picture)
        tracker = ValueTracker(0.0)
        meter = self.dice_meter(tracker)
        self.play(FadeIn(steps), FadeIn(title), FadeIn(subtitle), FadeIn(picture))
        steps[0].set_color(HIGHLIGHT)
        legend_shown = False
        for index, frame in enumerate(frames[1:], start=1):
            new_picture = picture_mobject(frame.picture)
            new_title = Text(frame.title, font_size=TITLE_FONT, color=TEXT_LIGHT).to_edge(UP, buff=0.3)
            animations = [
                FadeTransform(picture, new_picture),
                Transform(title, new_title),
                steps[index].animate.set_color(HIGHLIGHT),
                steps[index - 1].animate.set_color(TEXT_LIGHT),
            ]
            if frame.dice is not None:
                if not legend_shown:
                    self.play(FadeIn(meter), FadeIn(error_legend()), run_time=0.4)
                    legend_shown = True
                animations.append(tracker.animate.set_value(frame.dice))
            self.play(*animations, run_time=STEP_SECONDS)
            picture = new_picture
            self.wait(HOLD_SECONDS)
        self.wait(1.5)

    @staticmethod
    def dice_meter(tracker: ValueTracker) -> VGroup:
        frame = (
            Rectangle(width=METER_WIDTH, height=METER_HEIGHT, stroke_color=TEXT_MUTED, stroke_width=2)
            .to_edge(RIGHT, buff=0.9)
            .shift(DOWN * 0.2)
        )
        bottom = frame.get_bottom()

        def fill() -> Rectangle:
            height = max(1e-3, tracker.get_value() * METER_HEIGHT)
            bar = Rectangle(width=METER_WIDTH, height=height, fill_color=AQUA, fill_opacity=0.9, stroke_width=0)
            return bar.move_to(bottom + UP * height / 2)

        value = always_redraw(
            lambda: Text(f"{tracker.get_value():.3f}", font_size=28, color=TEXT_LIGHT).next_to(frame, UP, buff=0.2)
        )
        label = Text("Dice", font_size=LABEL_FONT, color=TEXT_MUTED).next_to(frame, DOWN, buff=0.15)
        return VGroup(frame, always_redraw(fill), value, label)


GRID_PICTURE_HEIGHT, GRID_PICTURE_WIDTH = 2.35, 3.2
GRID_METER_WIDTH = 0.22
GRID_CENTERS = ((-1.6, 1.3), (3.55, 1.3), (-1.6, -1.85), (3.55, -1.85))
GRID_STEP_FONT, GRID_LABEL_FONT, GRID_VALUE_FONT = 14, 15, 20


def grid_picture(picture: np.ndarray, center: tuple[float, float]) -> ImageMobject:
    mobject = ImageMobject(picture).set_height(GRID_PICTURE_HEIGHT)
    if mobject.width > GRID_PICTURE_WIDTH:
        mobject.set_width(GRID_PICTURE_WIDTH)
    return mobject.move_to(RIGHT * center[0] + UP * center[1])


def grid_meter(tracker: ValueTracker, center: tuple[float, float]) -> VGroup:
    x = center[0] + GRID_PICTURE_WIDTH / 2 + 0.3
    frame = Rectangle(width=GRID_METER_WIDTH, height=GRID_PICTURE_HEIGHT, stroke_color=TEXT_MUTED, stroke_width=1.5)
    frame.move_to(RIGHT * x + UP * center[1])
    bottom = frame.get_bottom()

    def fill() -> Rectangle:
        height = max(1e-3, tracker.get_value() * GRID_PICTURE_HEIGHT)
        bar = Rectangle(width=GRID_METER_WIDTH, height=height, fill_color=AQUA, fill_opacity=0.9, stroke_width=0)
        return bar.move_to(bottom + UP * height / 2)

    value = always_redraw(
        lambda: Text(f"{tracker.get_value():.3f}", font_size=GRID_VALUE_FONT, color=TEXT_LIGHT).next_to(
            frame, RIGHT, buff=0.1, aligned_edge=UP
        )
    )
    return VGroup(frame, always_redraw(fill), value)


class GridPipelineScene(Scene):
    examples: list[tuple[str, list[AnimationFrame]]] = []

    def construct(self) -> None:
        self.camera.background_color = BACKGROUND
        reference = self.examples[0][1]
        steps = VGroup(
            *(
                Text(f"{i}. {frame.title}", font_size=GRID_STEP_FONT, color=TEXT_MUTED)
                for i, frame in enumerate(reference)
            )
        )
        steps.arrange(DOWN, aligned_edge=LEFT, buff=0.14).to_edge(LEFT, buff=0.3).shift(DOWN * 0.2)
        title = Text(reference[0].title, font_size=26, color=TEXT_LIGHT).to_edge(UP, buff=0.2)
        trackers = [ValueTracker(0.0) for _ in self.examples]
        pictures, labels, meters = [], [], []
        for (label, frames), center, tracker in zip(self.examples, GRID_CENTERS, trackers):
            picture = grid_picture(frames[0].picture, center)
            pictures.append(picture)
            labels.append(Text(label, font_size=GRID_LABEL_FONT, color=TEXT_MUTED).next_to(picture, DOWN, buff=0.08))
            meters.append(grid_meter(tracker, center))
        self.play(FadeIn(steps), FadeIn(title), *(FadeIn(p) for p in pictures), *(FadeIn(t) for t in labels))
        steps[0].set_color(HIGHLIGHT)
        meters_shown = False
        for index in range(1, len(reference)):
            animations = [
                Transform(title, Text(reference[index].title, font_size=26, color=TEXT_LIGHT).to_edge(UP, buff=0.2)),
                steps[index].animate.set_color(HIGHLIGHT),
                steps[index - 1].animate.set_color(TEXT_LIGHT),
            ]
            new_pictures = []
            for (_, frames), center, tracker, picture in zip(self.examples, GRID_CENTERS, trackers, pictures):
                new_picture = grid_picture(frames[index].picture, center)
                animations.append(FadeTransform(picture, new_picture))
                new_pictures.append(new_picture)
                if frames[index].dice is not None:
                    animations.append(tracker.animate.set_value(frames[index].dice))
            if not meters_shown and any(frames[index].dice is not None for _, frames in self.examples):
                self.play(*(FadeIn(m) for m in meters), run_time=0.4)
                meters_shown = True
            self.play(*animations, run_time=STEP_SECONDS)
            pictures = new_pictures
            self.wait(HOLD_SECONDS)
        self.wait(2)


class ContributionScene(Scene):
    path: pd.DataFrame = pd.DataFrame()
    method: str = ""

    def construct(self) -> None:
        self.camera.background_color = BACKGROUND
        path = self.path.reset_index(drop=True)
        levels = path["media"].to_numpy()
        final = levels[0] + path["delta"].iloc[1:].sum()
        low = max(0.0, min(levels.min(), final) - 0.05)
        high = min(1.0, max(levels.max(), final) + 0.03)
        scale = CHART_HEIGHT / (high - low)
        origin = DOWN * 2.6 + LEFT * CHART_WIDTH / 2
        step = CHART_WIDTH / (len(path) + 1)

        def y(value: float) -> float:
            return (value - low) * scale

        title = Text(f"Contribuição de cada etapa ({self.method})", font_size=TITLE_FONT, color=TEXT_LIGHT).to_edge(
            UP, buff=0.3
        )
        axis = Line(origin, origin + RIGHT * CHART_WIDTH, color=TEXT_MUTED, stroke_width=2)
        self.play(FadeIn(title), Create(axis))
        level = levels[0]
        bars = []
        for index, row in path.iterrows():
            x = origin + RIGHT * (index + 0.5) * step
            if index == 0:
                bar, edge, color = self.bar(x, low, level, y, NEUTRAL), DOWN, NEUTRAL
                text = f"{level:.3f}"
            else:
                delta = row["delta"]
                color = IMPROVED if delta >= 0 else WORSENED
                bar = self.bar(x, level, level + delta, y, color)
                edge = DOWN if delta >= 0 else UP
                level += delta
                text = f"{delta:+.3f}"
            name = (
                Text(row["etapa"], font_size=14, color=TEXT_LIGHT)
                .rotate(0.6)
                .next_to(origin + RIGHT * (index + 0.5) * step, DOWN, buff=0.35)
            )
            value = Text(text, font_size=15, color=TEXT_LIGHT).next_to(bar, UP, buff=0.08)
            self.play(GrowFromEdge(bar, edge), FadeIn(name), FadeIn(value), run_time=0.7)
            bars.append(bar)
        x = origin + RIGHT * (len(path) + 0.5) * step
        final_bar = self.bar(x, low, level, y, ORANGE if level < levels[0] else BLUE)
        label = Text(f"final {level:.3f}", font_size=16, color=TEXT_LIGHT).next_to(final_bar, UP, buff=0.08)
        self.play(GrowFromEdge(final_bar, DOWN), FadeIn(label), run_time=0.8)
        self.wait(2)

    @staticmethod
    def bar(x: np.ndarray, start: float, end: float, y, color: str) -> Rectangle:
        bottom, top = sorted((y(start), y(end)))
        height = max(top - bottom, 0.02)
        rectangle = Rectangle(width=BAR_WIDTH, height=height, fill_color=color, fill_opacity=0.95, stroke_width=0)
        return rectangle.move_to(x + UP * (bottom + height / 2))


def render(
    scene_class: type[Scene], output_dir: Path | str, name: str, file_format: str = "mp4", quality: str = "low_quality"
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as media:
        options = {
            "media_dir": media,
            "output_file": name,
            "format": file_format,
            "quality": quality,
            "disable_caching": True,
            "verbosity": "WARNING",
            "progress_bar": "none",
        }
        with tempconfig(options):
            scene = scene_class()
            scene.render()
            produced = Path(scene.renderer.file_writer.movie_file_path)
        destination = output_dir / f"{name}{produced.suffix}"
        shutil.move(produced, destination)
    return destination


def render_pipeline_animation(
    frames: Sequence[TraceFrame],
    output_dir: Path | str,
    name: str = "pipeline_steps",
    image_name: str = "",
    file_format: str = "mp4",
    quality: str = "low_quality",
) -> Path:
    scene = type("PipelineSteps", (PipelineScene,), {"frames": animation_frames(frames), "image_name": image_name})
    return render(scene, output_dir, name, file_format, quality)


def render_grid_animation(
    examples: Sequence[tuple[str, Sequence[TraceFrame]]],
    output_dir: Path | str,
    name: str = "pipeline_steps_grid",
    file_format: str = "mp4",
    quality: str = "medium_quality",
) -> Path:
    prepared = [(label, animation_frames(frames)) for label, frames in examples]
    scene = type("GridPipelineSteps", (GridPipelineScene,), {"examples": prepared})
    return render(scene, output_dir, name, file_format, quality)


def render_contribution_animation(
    path: pd.DataFrame,
    method: str,
    output_dir: Path | str,
    name: str = "",
    file_format: str = "mp4",
    quality: str = "low_quality",
) -> Path:
    scene = type("Contributions", (ContributionScene,), {"path": path, "method": method})
    return render(scene, output_dir, name or f"contributions_{method}", file_format, quality)


GIF_WIDTH, GIF_FPS, GIF_COLORS = 480, 8, 128


def video_to_gif(
    video: Path | str, destination: Path | str | None = None, width: int = GIF_WIDTH, fps: int = GIF_FPS
) -> Path:
    video = Path(video)
    destination = Path(destination) if destination else video.with_suffix(".gif")
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        step = max(1, round(float(stream.average_rate) / fps))
        frames = [frame.to_image() for index, frame in enumerate(container.decode(stream)) if index % step == 0]
    height = round(frames[0].height * width / frames[0].width)
    palette_source = (
        frames[len(frames) // 2].resize((width, height), Image.LANCZOS).quantize(GIF_COLORS, dither=Image.Dither.NONE)
    )
    images = [
        frame.resize((width, height), Image.LANCZOS).quantize(palette=palette_source, dither=Image.Dither.NONE)
        for frame in frames
    ]
    images[0].save(
        destination, save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0, optimize=True
    )
    return destination
