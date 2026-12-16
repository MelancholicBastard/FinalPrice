"""Train the candidate rankers, evaluate them and export predictions."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data'),
                        help='Directory with train.csv, val.csv and test.csv')
    parser.add_argument('--output', type=Path, default=Path('answer.csv'),
                        help='Destination CSV')
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    output = args.output.resolve()
    filenames = ('train.csv', 'val.csv', 'test.csv')
    missing = [name for name in filenames if not (data_dir / name).is_file()]
    if missing:
        parser.error(f'Missing files in {data_dir}: {", ".join(missing)}')
    if output in {(data_dir / name).resolve() for name in filenames}:
        parser.error('The output path must differ from the input paths.')

    scripts = Path(__file__).resolve().parent
    env = dict(os.environ, AVITO_CSV_DIR=str(data_dir))
    env['OPENBLAS_NUM_THREADS'] = '4'
    env['OMP_NUM_THREADS'] = '4'
    with TemporaryDirectory(prefix='avito-price-') as directory:
        for script in ('solve.py', 'specialized.py', 'richer.py', 'deliver.py'):
            subprocess.run([sys.executable, '-u', str(scripts / script)],
                           cwd=directory, env=env, check=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(directory) / 'answer.csv', output)
    print(f'Wrote {output}')


if __name__ == '__main__':
    main()
