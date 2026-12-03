"""Create a code-only Kaggle archive from Git-tracked source; never includes data or weights."""
import argparse
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",default=str(root/"gaze-training-code.zip"))
    args=p.parse_args();output=Path(args.output).resolve()
    files=subprocess.check_output(["git","ls-files","-z"],cwd=root).decode().split("\0")
    allowed_dirs={"gaze","scripts","configs","notebooks","docs","tests"}
    allowed_root={"README.md","requirements-kaggle.txt","requirements-training.txt","requirements.txt","pyproject.toml","main.py"}
    output.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(output,"w",ZIP_DEFLATED) as z:
        for name in files:
            path=Path(name)
            if not name or path.suffix.lower() not in {".py",".json",".md",".txt",".ipynb",".toml",".csv"}: continue
            if path.parts[0] not in allowed_dirs and name not in allowed_root: continue
            source=root/path
            if source.is_file(): z.write(source,name)
    print(f"Created {output} ({output.stat().st_size:,} bytes). Only tracked source files are packaged.")


if __name__=="__main__": main()
