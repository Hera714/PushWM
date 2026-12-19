from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from pushwm import prepare


class PrepareTests(unittest.TestCase):
    def test_release_covers_seeds_and_models(self):
        assets = prepare.ASSETS
        paths = {item["path"] for item in assets.values()}
        for seed in (17, 29, 41):
            for model in ("C", "A", "E", "P", "prior"):
                self.assertIn(f"checkpoints/{seed}/{model}.pt", paths)
        for name, item in assets.items():
            self.assertEqual(Path(name).name, name)
            self.assertEqual(len(bytes.fromhex(item["sha256"])), 32)
            self.assertGreater(item["size"], 0)

    def test_offline_copy_checks_integrity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root/"example.pt"
            dst = root/"target/example.pt"
            src.write_bytes(b"test")
            spec = dict(size=4, sha256=prepare.digest(src))
            src.write_bytes(b"bad!")
            with self.assertRaises(ValueError):
                prepare.fetch(src.name, dst, spec, root)
            self.assertFalse(dst.exists())
            src.write_bytes(b"test")
            prepare.fetch(src.name, dst, spec, root)
            prepare.fetch(src.name, dst, spec, root)
            dst.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                prepare.fetch(src.name, dst, spec, root)
            self.assertEqual(dst.read_bytes(), b"keep")

    def test_unpack_only_declared_split(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle = root/"val.zip"
            spec = dict(category="val", path="repo/data", members=1)
            for name in ("pusht_noise/train/other", "pusht_noise/val/../other", "/file"):
                with ZipFile(bundle, "w") as z:
                    z.writestr(name, b"x")
                with self.assertRaises(ValueError):
                    prepare.extract(bundle, spec, root)
            with ZipFile(bundle, "w") as z:
                z.writestr("pusht_noise/val/example", b"x")
            prepare.extract(bundle, spec, root)
            prepare.extract(bundle, spec, root)
            self.assertEqual((root/"repo/data/pusht_noise/val/example").read_bytes(), b"x")
