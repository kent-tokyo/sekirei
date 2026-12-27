#!/usr/bin/env python3
"""Generate one gensfen arm in measured CPU-time chunks. Requires zstd.

If the next shard does not fit, the summary reports ``storage_pause`` and
``--resume`` can continue after space becomes available.
The summary's ``positions`` count is the number of training rows before any
train/validation filtering, suitable for estimating the packed dataset size.
"""

import argparse
import fcntl
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from sekirei_tools.artifacts import atomic_write_json, file_sha256
from select_gensfen_restarts import process_cpu
from split_gensfen_by_game import open_input


def settings(args):
    files = {}
    for name in ('generator', 'eval_file', 'restart_pool', 'focus_pool'):
        path = getattr(args, name)
        files[name] = file_sha256(path) if path is not None else None
    upstream = []
    for path in args.charge:
        cpu = json.loads(path.read_text())['cpu_seconds']
        if not isinstance(cpu, (int, float)) or not math.isfinite(cpu) or cpu < 0:
            raise ValueError(f'{path}: expected nonnegative measured CPU seconds')
        upstream.append({'sha256': file_sha256(path), 'cpu_seconds': cpu})
    return {
        **files, 'upstream': upstream, 'cpu_seconds': args.cpu_seconds,
        'chunk_games': args.chunk_games, 'seed': args.seed, 'threads': args.threads,
        'depth': args.depth, 'nodes': args.nodes, 'max_ply': args.max_ply,
        'variable_nodes': args.variable_nodes, 'diagnostics_every': args.diagnostics_every,
    }


def input_snapshot(args):
    snapshots = []
    for path in (args.generator, args.eval_file, args.restart_pool, args.focus_pool):
        if path is not None:
            stat = path.stat()
            snapshots.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return snapshots


def count_game_records(path, seed):
    games = 0
    positions = 0
    with open_input(path) as records:
        for line in records:
            record = json.loads(line)
            game_id = f'{seed:016x}-{games:016x}'
            if not line.endswith(b'\n') or record['source_game_id'] != game_id:
                raise ValueError(f'{path}: invalid game record at index {games}')
            budgets = record.get('budgets')
            if budgets is None:
                positions = None  # Older generators did not include retained-position counts.
            elif positions is not None:
                retained = [budget['retained'] for budget in budgets.values()]
                if not retained or any(type(value) is not int or value < 0 for value in retained):
                    raise ValueError(f'{path}: invalid retained-position counts in game {game_id}')
                positions += sum(retained)
            games += 1
    return games, positions


def count_training_rows(path):
    with open_input(path) as source:
        return sum(block.count(b'\n') for block in iter(lambda: source.read(1024 * 1024), b''))


def load_chunk(folder):
    path = folder / 'receipt.json'
    if not path.is_file():
        raise ValueError(f'{folder}: incomplete chunk; its output was preserved')
    receipt = json.loads(path.read_text())
    for name in ('rows.tsv.zst', 'games.jsonl.zst', 'rows.args'):
        if file_sha256(folder / name) != receipt['sha256'][name]:
            raise ValueError(f'{folder / name}: contents changed after generation')
    if 'positions' not in receipt:
        games, positions = count_game_records(folder / 'games.jsonl.zst', receipt['seed'])
        if games != receipt['games']:
            raise ValueError(f'{folder}: recorded game count does not match its receipt')
        receipt['positions'] = positions if positions is not None else count_training_rows(folder / 'rows.tsv.zst')
    return receipt


def finished_chunks(output):
    records = []
    for number, folder in enumerate(sorted(output.glob('chunk-*'))):
        if folder.name != f'chunk-{number:06d}':
            raise ValueError(f'{folder}: unexpected chunk directory; its output was preserved')
        records.append(load_chunk(folder))
    return records


def failed_attempts(output, seed, chunks):
    cpu = []
    for attempt, folder in enumerate(sorted(output.glob('failed-*'))):
        failure = json.loads((folder / 'failure.json').read_text())
        number, spent = failure['chunk'], failure['cpu_seconds']
        if (folder.name != f'failed-{attempt:06d}' or not 0 <= number <= chunks
                or failure['seed'] != seed + number or not math.isfinite(spent) or spent < 0):
            raise ValueError(f'{folder}: invalid failure receipt')
        cpu.append(spent)
    return cpu


def recover_pending(output, seed, receipts):
    pending = output / 'pending-chunk'
    number = len(receipts)
    failed_cpu = failed_attempts(output, seed, number)
    if not pending.exists():
        return failed_cpu
    failure_path = pending / 'failure.json'
    if (pending / 'receipt.json').is_file() and not failure_path.exists():
        receipt = load_chunk(pending)
        if receipt['seed'] != seed + number:
            raise ValueError(f'{pending}: unexpected seed in completed receipt')
        pending.rename(output / f'chunk-{number:06d}')
        receipts.append(receipt)
    elif failure_path.is_file() and not (pending / 'receipt.json').exists():
        failure = json.loads(failure_path.read_text())
        spent = failure['cpu_seconds']
        if failure['chunk'] != number or failure['seed'] != seed + number or not math.isfinite(spent) or spent < 0:
            raise ValueError(f'{pending}: invalid failure receipt')
        pending.rename(output / f'failed-{len(failed_cpu):06d}')
        failed_cpu.append(spent)
    else:
        raise ValueError(f'{pending}: interrupted with no complete CPU measurement; output was preserved')
    return failed_cpu


def choose_chunk(remaining, receipts, maximum):
    games = sum(receipt['games'] for receipt in receipts)
    if games == 0:
        return 1
    seconds_per_game = sum(receipt['cpu_seconds'] for receipt in receipts) / games
    return min(maximum, max(1, math.floor(remaining / seconds_per_game)))


def storage_pause_for(args, output, games):
    """Estimate peak space for the next shard before starting any games."""
    plies = args.max_ply + 8  # Allow the randomized opening in the move history.
    samples = 0
    if period := args.diagnostics_every:
        samples = (plies + period - 1) // period
    sidecar = games * (2048 + 8 * plies + samples * (512 + 128 * args.depth))
    rows = games * plies * 512
    # Account for possible expansion of the two zstd streams as well as the
    # uncompressed sidecar, which stays in the temporary directory until commit.
    compressed = rows + sidecar + (rows + sidecar) // 16 + 65_536
    scratch = Path(tempfile.gettempdir())
    destinations = [(output, compressed), (scratch, sidecar)]
    if output.stat().st_dev == scratch.stat().st_dev:
        destinations = [(output, compressed + sidecar)]
    for path, payload in destinations:
        required = payload + 16 * os.statvfs(path).f_frsize
        available = shutil.disk_usage(path).free
        if available < required:
            return {'path': str(path), 'estimated_required_bytes': required, 'available_bytes': available}
    return None


def run_chunk(args, folder, number, games, original_inputs, started):
    seed = args.seed + number
    if seed >= 2**64:
        raise ValueError('chunk seed exceeds the gensfen seed range')
    scratch = Path(tempfile.mkdtemp(prefix='gensfen-chunk-'))
    fifo = scratch / 'rows.tsv'
    os.mkfifo(fifo)
    command = [args.generator, '--out', fifo, '--games', str(games), '--seed', str(seed),
               '--eval', args.eval_file, '--fv-scale', '24', '--hash-mb', '16',
               '--random-plies', '8', '--threads', str(args.threads), '--record-games',
               '--depth', str(args.depth), '--nodes', str(args.nodes), '--max-ply', str(args.max_ply)]
    for flag, value in [('--restart-pool', args.restart_pool), ('--focus-pool', args.focus_pool),
                        ('--diagnostics-every', args.diagnostics_every), ('--stop-file', args.stop_file)]:
        if value is not None:
            command.extend((flag, str(value)))
    if args.variable_nodes:
        command.append('--variable-nodes')
    with (folder / 'generator.log').open('wb') as log, (folder / 'rows.tsv.zst.partial').open('wb') as rows:
        log.write(f'scratch directory: {scratch}\n'.encode())
        log.flush()
        # Open the pipe in the compressor process so an early generator
        # failure cannot block the controller on opening a FIFO.
        encoder = subprocess.Popen(['/bin/sh', '-c', 'exec zstd -q -c < "$1"', 'zstd', fifo],
                                   stdout=rows, stderr=log)
        try:
            subprocess.run(command, stdout=log, stderr=log, check=True,
                           env=dict(os.environ, RAYON_NUM_THREADS='1'))
            encoder_status = encoder.wait(timeout=30)
            if encoder_status != 0:
                raise subprocess.CalledProcessError(encoder_status, 'training-row zstd')
        finally:
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()
    sidecar = Path(f'{fifo}.diagnostics.jsonl')
    actual, positions = count_game_records(sidecar, seed)
    if actual != games and not (actual < games and args.stop_file and args.stop_file.exists()):
        raise RuntimeError(f'{folder}: generated {actual} of {games} requested games')
    with (folder / 'games.jsonl.zst.partial').open('wb') as sink:
        subprocess.run(['zstd', '-q', '-c', '--', sidecar], stdout=sink, check=True)
    shutil.copyfile(Path(f'{fifo}.args'), folder / 'rows.args')
    files = ('rows.tsv.zst', 'games.jsonl.zst', 'rows.args')
    for name in files[:2]:
        (folder / f'{name}.partial').rename(folder / name)
    if positions is None:
        positions = count_training_rows(folder / 'rows.tsv.zst')
    spent = process_cpu() - started
    if spent <= 0:
        raise RuntimeError(f'{folder}: no CPU time recorded')
    if input_snapshot(args) != original_inputs:
        raise ValueError(f'{folder}: generation inputs changed during the chunk')
    receipt = {'seed': seed, 'games': actual, 'positions': positions, 'cpu_seconds': spent,
               'sha256': {name: file_sha256(folder / name) for name in files}}
    atomic_write_json(folder / 'receipt.json', receipt)
    shutil.rmtree(scratch, ignore_errors=True)
    return receipt


def append_chunk(args, output, number, games, original_inputs):
    folder = output / 'pending-chunk'
    folder.mkdir()
    started = process_cpu()
    try:
        receipt = run_chunk(args, folder, number, games, original_inputs, started)
    except (OSError, subprocess.SubprocessError) as error:
        if not (folder / 'receipt.json').exists():
            atomic_write_json(folder / 'failure.json', {'chunk': number, 'seed': args.seed + number,
                              'cpu_seconds': process_cpu() - started, 'error': str(error)})
        raise
    folder.rename(output / f'chunk-{number:06d}')
    return receipt


def run(args):
    output = args.output.resolve()
    original_inputs = input_snapshot(args)
    config = settings(args)
    if input_snapshot(args) != original_inputs:
        raise ValueError('generation inputs changed during setup')
    charged = sum(item['cpu_seconds'] for item in config['upstream'])
    if charged >= args.cpu_seconds:
        raise ValueError('upstream work used all of the requested CPU time')
    if not args.resume:
        output.mkdir()
    with (output / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recipe = output / 'settings.json'
        if args.resume:
            if json.loads(recipe.read_text()) != config:
                raise ValueError('resume settings differ from the original run')
            receipts = finished_chunks(output)
            failed_cpu = recover_pending(output, args.seed, receipts)
        else:
            atomic_write_json(recipe, config)
            receipts = []
            failed_cpu = []
        failed_seconds = sum(failed_cpu)
        generation = sum(item['cpu_seconds'] for item in receipts) + failed_seconds
        storage_pause = None
        while charged + generation < args.cpu_seconds:
            if args.stop_file is not None and args.stop_file.exists():
                break
            if input_snapshot(args) != original_inputs:
                raise ValueError('generation inputs changed during the run')
            games = choose_chunk(args.cpu_seconds - charged - generation, receipts, args.chunk_games)
            storage_pause = storage_pause_for(args, output, games)
            if storage_pause is not None:
                break
            receipt = append_chunk(args, output, len(receipts), games, original_inputs)
            receipts.append(receipt)
            generation += receipt['cpu_seconds']
        result = {'games': sum(item['games'] for item in receipts),
                  'positions': sum(item['positions'] for item in receipts), 'chunks': len(receipts),
                  'target_cpu_seconds': args.cpu_seconds, 'generation_cpu_seconds': generation,
                  'upstream_cpu_seconds': charged, 'total_cpu_seconds': charged + generation,
                  'budget_reached': charged + generation >= args.cpu_seconds}
        if storage_pause is not None:
            result['storage_pause'] = storage_pause
        if failed_cpu:
            result['failed_attempts'] = len(failed_cpu)
            result['failed_generation_cpu_seconds'] = failed_seconds
        atomic_write_json(output / 'summary.json', result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generator', type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument('--eval-file', type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu-seconds', type=float, required=True)
    parser.add_argument('--charge', type=Path, action='append', default=[], help='Include CPU time from an upstream JSON measurement')
    parser.add_argument('--chunk-games', type=int, default=200)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--threads', type=int, default=3)
    parser.add_argument('--depth', type=int, default=8)
    parser.add_argument('--nodes', type=int, default=12_000)
    parser.add_argument('--max-ply', type=int, default=256)
    parser.add_argument('--restart-pool', type=Path)
    parser.add_argument('--focus-pool', type=Path)
    parser.add_argument('--variable-nodes', action='store_true')
    parser.add_argument('--diagnostics-every', type=int)
    parser.add_argument('--stop-file', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if (not math.isfinite(args.cpu_seconds) or args.cpu_seconds <= 0
            or min(args.chunk_games, args.threads, args.depth, args.nodes, args.max_ply) < 1
            or not 0 <= args.seed < 2**64 or (args.focus_pool and not args.restart_pool)
            or (args.diagnostics_every is not None and args.diagnostics_every < 1)):
        parser.error('invalid CPU budget or generation settings')
    try:
        print(json.dumps(run(args), indent=2))
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f'gensfen CPU budget: {error}\n')


if __name__ == '__main__':
    main()
