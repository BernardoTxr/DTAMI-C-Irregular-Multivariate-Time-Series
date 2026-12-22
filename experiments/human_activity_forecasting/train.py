"""Train and test the five current DTAMI-C Human Activity fits with the native runner."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / 'storage/source_snapshots/post_beta_stability_fix_4837de93f47f.tar.gz'
ARCHIVE_HASH = 'd02c75bd94ee8c7e285eaed81370bffdab3004beb9332dd7f3cb423d29ab5cd8'
MODEL_HASH = 'eee1bd242e1728bf2bbdf469e1e327af8714f0088f22e4ff72dcacea845f45a0'
RUN_KIND = 'final_human_activity_current'
DEFAULT_OUTPUT = ROOT / 'storage/human_activity_forecasting'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_references(obj, workspace):
    """Provide the original validation-only selection evidence to the native gate."""
    if isinstance(obj, dict):
        for v in obj.values():
            copy_references(v, workspace)
    elif isinstance(obj, list):
        for v in obj:
            copy_references(v, workspace)
    elif isinstance(obj, str) and obj.startswith('storage/'):
        relative = Path(obj)
        if '..' in relative.parts:
            raise ValueError(f'Unexpected path in frozen evidence: {obj}')
        src, dst = ROOT / relative, workspace / relative
        if src.is_file() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            if dst.suffix == '.json':
                copy_references(json.loads(dst.read_bytes()), workspace)


def train(output):
    if digest(SNAPSHOT) != ARCHIVE_HASH or digest(ROOT / 'models/DTAMI_C.py') != MODEL_HASH:
        raise ValueError('The source archive or current DTAMI-C differs from the USHCN experiment.')
    workspace = output / 'source'
    workspace.mkdir(parents=True, exist_ok=False)
    with tarfile.open(SNAPSHOT) as archive:
        archive.extractall(workspace, filter='data')
    if digest(workspace / 'models/DTAMI_C.py') != MODEL_HASH:
        raise ValueError('Archived model does not match the current paper model.')
    for group in ('data', 'exp', 'layers', 'loss_fns', 'lr_schedulers', 'models', 'utils'):
        for src in (workspace / group).rglob('*.py'):
            if src.read_bytes() != (ROOT / src.relative_to(workspace)).read_bytes():
                raise ValueError(f'Archived forecasting code differs from the working model: {src}')
    for rel in ('main.py', 'requirements.lock', 'asoc/real_data_campaign.json'):
        if (workspace / rel).read_bytes() != (ROOT / rel).read_bytes():
            raise ValueError(f'The benchmark entry point or environment changed: {rel}')
    manifest = Path('storage/asoc_dataset_manifests/HumanActivity.json')
    (workspace / manifest).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / manifest, workspace / manifest)
    dataset = Path('storage/datasets/HumanActivity')
    shutil.copytree(ROOT / dataset, workspace / dataset)
    selection = json.loads((workspace / 'asoc/selection_record.json').read_bytes())
    copy_references(selection, workspace)
    command = [sys.executable, 'asoc/run_real_data.py', '--group', 'proposed',
               '--datasets', 'HumanActivity', '--run-kind', RUN_KIND,
               '--iterations', '5', '--python', sys.executable]
    subprocess.run(command, cwd=workspace, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT,
                        help='New directory for the isolated source, data and native artifacts.')
    train(parser.parse_args().output.resolve())
