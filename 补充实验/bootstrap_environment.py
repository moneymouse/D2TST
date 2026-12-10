"""Install an isolated Python environment; all command observations are CSV."""
import csv
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LOG = ROOT / 'setup_commands.csv'


def run(command):
    with LOG.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow([datetime.now(timezone.utc).isoformat(), 'command', repr(command)])
        stream.flush()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   universal_newlines=True, bufsize=1)
        for line in process.stdout:
            writer.writerow([datetime.now(timezone.utc).isoformat(), 'output', line.rstrip()])
            stream.flush()
        code = process.wait()
        writer.writerow([datetime.now(timezone.utc).isoformat(), 'exit_code', code])
        if code:
            raise SystemExit(code)


if __name__ == '__main__':
    if not LOG.exists():
        with LOG.open('w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow(['time_utc', 'kind', 'message'])
    if shutil.disk_usage(ROOT).free < 4 * 1024 ** 3:
        raise SystemExit('Need at least 4 GiB free for isolated CUDA environment')
    env = ROOT / '.venv'
    run([sys.executable, '-m', 'venv', str(env)])
    python = str(env / 'bin' / 'python')
    run([python, '-m', 'pip', 'install', '--no-cache-dir', 'pip==25.2'])
    run([python, '-m', 'pip', 'install', '--no-cache-dir', 'torch==2.0.1+cu117',
         '--index-url', 'https://download.pytorch.org/whl/cu117'])
    run([python, '-m', 'pip', 'install', '--no-cache-dir', 'numpy==1.26.4',
         'transformers==4.44.2', 'sentencepiece==0.2.0', 'protobuf==4.25.5', 'pandas==2.2.3', 'scipy==1.13.1'])
    run([python, '-c', 'import torch,transformers,numpy; print(torch.__version__,transformers.__version__,numpy.__version__); print(torch.cuda.is_available(),torch.cuda.device_count())'])
