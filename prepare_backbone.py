"""Prepare a private local copy of the upstream backbone at the tested revision."""
import argparse
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
REVISION = "f3a1063f6043c769ef828c2ae95edf1029d76c40"


def patch(path, replacements):
    text = path.read_text(encoding="utf-8-sig")
    for old, new in replacements:
        if text.count(old) != 1:
            raise RuntimeError(f"Unexpected upstream source in {path.name}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


def prepare(checkout):
    target = ROOT / "_backbone"
    if target.exists():
        raise FileExistsError("Use a fresh checkout to prepare the backbone again.")
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        root = Path(folder)
        archive = root / "upstream.zip"
        subprocess.run(["git", "-C", str(checkout), "archive", "--format=zip",
                        f"--output={archive}", REVISION, "models", "mmcls"], check=True)
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                if member.endswith((".py", ".cpp", ".cu")) and "__pycache__" not in member:
                    z.extract(member, root / "runtime")
        model = root / "runtime" / "models"
        patch(model / "decoder.py", [
            ("self.CSHF = CSHF(8)", "self.CSHF = CSHF(8)\n        self.CSHF.dropout.p = args.decoder_dropout"),
            ("drop_path_rate=0.2,", "drop_path_rate=args.drop_path_rate,"),
            ("criterion = bce_dice(args)", "criterion = bce_dice(args)\n"
             "    from topology import ExtendedSegmentationLoss\n"
             "    if args.tas:\n        criterion = ExtendedSegmentationLoss(criterion, args)"),
        ])
        # Keep the published kernel and let PyTorch select the local GPU architecture.
        sciu = model / "SCIU.py"
        text = sciu.read_text(encoding="utf-8-sig")
        start = text.index('wkv_cuda = load(')
        stop = text.index('def resize_pos_embed', start)
        text = text[:start] + (
            "wkv_cuda = load(name='bi_wkv', sources=portable_wkv_sources(\n"
            "    os.path.join(this_dir, 'cuda_new')), verbose=True,\n"
            "    extra_cuda_cflags=['-res-usage', '--maxrregcount=60', '--use_fast_math',\n"
            "                       '-O3', '-Xptxas=-O3'])\n\n\n"
        ) + text[stop:]
        sciu.write_text(text, encoding="utf-8")
        patch(sciu, [("from torch.utils.cpp_extension import load",
                      "from wkv_build import prepare_windows_build, portable_wkv_sources\n"
                      "prepare_windows_build()\nfrom torch.utils.cpp_extension import load")])
        cuda = model / "cuda_new" / "bi_wkv_kernel.cu"
        text = cuda.read_text(encoding="utf-8-sig")
        assert text.count("AT_DISPATCH_FLOATING_TYPES(k.type(),") == 2
        cuda.write_text(text.replace("AT_DISPATCH_FLOATING_TYPES(k.type(),",
                                     "AT_DISPATCH_FLOATING_TYPES(k.scalar_type(),"), encoding="utf-8")
        (root / "runtime").rename(target)
    print(f"Prepared SCRWKV {REVISION} under {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Path to a local clone of zhxhzy/SCRWKV")
    prepare(parser.parse_args().checkout.resolve())
