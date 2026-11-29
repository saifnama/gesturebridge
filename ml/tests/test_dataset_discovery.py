"""Regression tests for dataset preflight and source layouts."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ml.datasets.extract_include import discover_videos
from ml.datasets.extract_realsign import discover_images

REPO = Path(__file__).resolve().parents[2]


class DatasetDiscoveryTest(unittest.TestCase):
    """Exercise dataset discovery without model files or a camera."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def file(self, name: str) -> Path:
        """Create an empty file at the requested fixture path."""
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def test_realsign_preserves_splits_and_excludes_previews(self) -> None:
        expected = [
            ("test", "A", self.file("Testing/A/a.JPG")),
            ("train", "A", self.file("Training/A/a.jpg")),
            ("val", "B", self.file("Validation/B/b.png")),
        ]
        self.file("Letters/A.jpg")
        self.file("Training/Letters/A.jpg")
        self.file("Training/A/.hidden.jpg")
        self.file("Training/A/notes.txt")
        self.assertEqual(discover_images(self.root), expected)

    def test_flat_realsign_uses_training_split(self) -> None:
        image = self.file("B/image.webp")
        self.file("Letters/B.jpg")
        self.assertEqual(discover_images(self.root), [("train", "B", image)])

    def test_include_normalizes_folder_prefixes_and_filters(self) -> None:
        clip = self.file("Greetings/55. Thank you/clip.MP4")
        self.file("Greetings/55. Thank you/readme.txt")
        self.file("Greetings/56. Hello/clip.mov")
        samples = discover_videos(self.root, {"thank you": "THANK YOU"}, False)
        self.assertEqual(samples, [("THANK YOU", clip)])

    def test_include_keeps_linked_clips_without_revisiting_directories(self) -> None:
        actual = self.file("Signs/1. Hello/hello.mp4")
        self.file("Signs/1. Hello/2. Bye/bye.mp4")
        self.file("Signs/1. Hello/.mp4")
        self.file("root-video.mp4")
        link = self.root / "3. Linked"
        try:
            link.symlink_to(actual.parent, target_is_directory=True)
            (actual.parent / "4. Cycle").symlink_to(self.root, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"Directory links are unavailable: {error}")
        self.assertEqual(
            discover_videos(self.root, {}, True),
            [
                ("Linked", link / "hello.mp4"),
                ("Hello", actual),
                ("Bye", actual.parent / "2. Bye/bye.mp4"),
                ("Cycle", actual.parent / "4. Cycle/root-video.mp4"),
            ],
        )

    def test_list_runs_without_dependencies_and_writes_no_archive(self) -> None:
        self.file("Training/A/letter.jpg")
        self.file("Gestures/1. Hello/clip.mp4")
        output = self.root / "output.npz"
        for tool, count in (
            ("extract_realsign", "train\tA\t1"),
            ("extract_include", "Hello\t1"),
        ):
            with self.subTest(tool=tool):
                command = [
                    sys.executable,
                    "-S",
                    "-m",
                    f"ml.datasets.{tool}",
                    "--root",
                    str(self.root),
                    "--out",
                    str(output),
                    "--list",
                ]
                result = subprocess.run(
                    command,
                    cwd=REPO,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn(count, result.stdout + result.stderr)
                self.assertFalse(output.exists())
