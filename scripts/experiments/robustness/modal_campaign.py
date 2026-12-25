"""Run the middle-point WaterBench robustness campaign on Modal (run from the repository root)."""
import modal

app = modal.App('waterdiffusion-robustness')
volume = modal.Volume.from_name('waterdiffusion-robustness-results', create_if_missing=True)
cache = modal.Volume.from_name('waterdiffusion-hf-cache', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.7.1', 'transformers==4.49.0', 'accelerate', 'numpy', 'scipy', 'pandas', 'rapidfuzz', 'nltk', 'matplotlib', 'sentencepiece', 'protobuf', 'sacremoses', 'datasets', 'scikit-learn')
         .run_commands('python -m nltk.downloader -d /usr/local/share/nltk_data wordnet')
         .env({'HF_HOME': '/cache', 'PYTHONPATH': '/project', 'MPLBACKEND': 'Agg'}))
for folder in ('scripts', 'models', 'watermarks', 'configs', 'alternative'):
    image = image.add_local_dir(folder, '/project/' + folder, ignore=['**/.git/**', '**/__pycache__/**'])
for folder in ('quality/dev/T0.5', 'calibration/calibration/T0.5'):
    image = image.add_local_dir('runs/followup/' + folder, '/seed/' + folder)
for filename in ('settings.json', 'splits.json', 'checkpoint.json'):
    image = image.add_local_file('runs/followup/' + filename, '/seed/' + filename)

ROOT = '/results/followup'
REVISION = '08b83a6feb34df1a6011b80c3c00c7563e963b07'


def options(shard=0, count=1):
    return ['--root', ROOT, '--revision', REVISION, '--temperature', '0.5', '--shard', str(shard), '--num-shards', str(count)]


def run(module, stage, extra):
    import subprocess
    subprocess.run(['python', '-u', '-m', 'scripts.experiments.robustness.' + module, stage, *extra], cwd='/project', check=True)


@app.function(image=image, gpu='B200', timeout=86400, volumes={'/results': volume, '/cache': cache}, max_containers=8)
def generate(shard, count):
    import os
    import json
    import sys
    os.chdir('/project')
    sys.path.insert(0, '/project')
    from argparse import ArgumentParser
    from scripts.experiments.common import add_options, settings, splits, Generator, generate_run, directory
    parser = ArgumentParser()
    add_options(parser)
    args = parser.parse_args(options(shard, count))
    settings(args)
    prompts = splits(args)
    lock = json.load(open(ROOT + '/quality/dev/T0.5/lock.json'))
    point = lock['points'][0]
    methods = ['none', point['zurich'], 'dgmark:beam=1', 'dgmark:beam=3', point['joint']]
    generate_run(args, directory(args, 'quality', 'test', 0.5), prompts['test'], methods, 0.5, Generator(args))
    volume.commit()


@app.function(image=image, gpu='B200', timeout=86400, volumes={'/results': volume, '/cache': cache}, max_containers=8)
def attack(module, name, shard, count):
    volume.reload()
    run(module, 'transform', options(shard, count) + ['--attack', name])
    volume.commit()


@app.function(image=image, timeout=86400, volumes={'/results': volume})
def campaign(shards=8):
    import os
    import sys
    import shutil
    import json
    from pathlib import Path
    os.chdir('/project')
    sys.path.insert(0, '/project')
    from scripts.experiments.common import calibrated, load_frame, splits, add_options, save_config
    from scripts.experiments.quality import select_pairs
    from argparse import ArgumentParser
    import pandas as pd
    shutil.copytree('/seed', ROOT, dirs_exist_ok=True)
    parser = ArgumentParser()
    add_options(parser)
    args = parser.parse_args(options())
    prompts = splits(args)
    dev = Path(ROOT) / 'quality/dev/T0.5'
    null = load_frame(Path(ROOT) / 'calibration/calibration/T0.5', prompts['calibration'], ['none'])
    points = select_pairs(pd.read_csv(dev / 'summary.csv'), [0.05, 0.107, 0.172], 0.025)
    middle = points[1]
    if middle['status'] != 'matched':
        raise ValueError('Middle development operating point is unmatched')
    save_config(dev / 'lock.json', {'temperature': 0.5, 'tolerance': 0.025, 'points': [middle], 'thresholds': calibrated(null)})
    volume.commit()
    print('Locked middle point:', middle, flush=True)
    list(generate.starmap([(i, shards) for i in range(shards)]))
    volume.reload()
    tasks = [(module, name, i, shards) for module, names in [('local_edits', ['deletion', 'insertion', 'substitution', 'context_substitution']), ('paraphrasing', ['dipper_60_0', 'dipper_80_20', 'instruction', 'back_translation'])] for name in names for i in range(shards)]
    list(attack.starmap(tasks))
    volume.reload()
    for module in ('local_edits', 'paraphrasing'):
        run(module, 'report', options())
    volume.commit()


@app.local_entrypoint()
def main(shards: int = 8):
    campaign.remote(shards)
