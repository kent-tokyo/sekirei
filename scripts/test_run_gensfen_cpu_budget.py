import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_gensfen_cpu_budget as budget


@unittest.skipUnless(shutil.which('zstd'), 'requires the zstd executable')
class CPUGenerationTest(unittest.TestCase):
    def test_one_chunk_is_verified_and_resumes_without_repeating_games(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generator = root / 'stub'
            generator.write_text('''#!/usr/bin/env python3
import json, sys
from pathlib import Path
args = sys.argv[1:]
path = Path(args[args.index('--out') + 1])
seed = int(args[args.index('--seed') + 1])
with path.open('w') as rows:
    rows.write('position\\t0\\t0\\t9\\t7g7f\\tgame\\n')
Path(f'{path}.diagnostics.jsonl').write_text(json.dumps({
    'source_game_id': f'{seed:016x}-0000000000000000', 'budgets': {'fixed': {'retained': 1}},
}) + '\\n')
Path(f'{path}.args').write_text('test generation settings\\n')
''')
            generator.chmod(0o755)
            weights = root / 'weights.bin'
            weights.write_bytes(b'stub')
            output = root / 'data'
            script = Path(__file__).with_name('run_gensfen_cpu_budget.py')
            cmd = [sys.executable, script, '--generator', generator, '--eval-file', weights,
                   '--output', output, '--cpu-seconds', '0.001', '--seed', '123']

            buffer = io.StringIO()
            args = [str(arg) for arg in cmd[1:]]
            with patch.object(sys, 'argv', args), redirect_stdout(buffer), \
                    patch.object(shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
                budget.main()
            paused = json.loads(buffer.getvalue())
            self.assertEqual(paused['games'], 0)
            self.assertEqual(paused['positions'], 0)
            self.assertFalse(paused['budget_reached'])
            self.assertEqual(paused['storage_pause']['available_bytes'], 0)
            self.assertGreater(paused['storage_pause']['estimated_required_bytes'], 0)
            self.assertFalse(list(output.glob('chunk-*')))

            result = json.loads(subprocess.check_output([*cmd, '--resume'], timeout=10, text=True))
            self.assertEqual(result['games'], 1)
            self.assertEqual(result['positions'], 1)
            self.assertTrue(result['budget_reached'])
            rows = output / 'chunk-000000' / 'rows.tsv.zst'
            self.assertEqual(subprocess.check_output(['zstd', '-dc', rows]), b'position\t0\t0\t9\t7g7f\tgame\n')
            resumed = json.loads(subprocess.check_output([*cmd, '--resume'], timeout=10, text=True))
            self.assertEqual(resumed, result)

            rows.parent.rename(output / 'pending-chunk')
            resumed = json.loads(subprocess.check_output([*cmd, '--resume'], timeout=10, text=True))
            self.assertEqual(resumed, result)
            self.assertTrue(rows.is_file())
            self.assertFalse((output / 'pending-chunk').exists())

            receipt_path = rows.with_name('receipt.json')
            old_receipt = json.loads(receipt_path.read_text())
            del old_receipt['positions']
            receipt_path.write_text(json.dumps(old_receipt))
            resumed = json.loads(subprocess.check_output([*cmd, '--resume'], timeout=10, text=True))
            self.assertEqual(resumed, result)
            self.assertNotIn('positions', json.loads(receipt_path.read_text()))

            games = rows.with_name('games.jsonl.zst')
            game = json.loads(subprocess.check_output(['zstd', '-dc', games]))
            del game['budgets']
            games.write_bytes(subprocess.check_output(['zstd', '-c'], input=(json.dumps(game) + '\n').encode()))
            old_receipt['sha256'][games.name] = budget.file_sha256(games)
            receipt_path.write_text(json.dumps(old_receipt))
            self.assertEqual(json.loads(subprocess.check_output([*cmd, '--resume'], timeout=10, text=True)), result)

            rows.write_bytes(b'modified after generation')
            failed = subprocess.run([*cmd, '--resume'], capture_output=True, text=True, timeout=10)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn('contents changed', failed.stderr)

    def test_measured_failed_chunk_is_preserved_and_charged_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generator, marker = root / 'stub', root / 'fail-once'
            marker.touch()
            generator.write_text('''#!/usr/bin/env python3
import json, sys
from pathlib import Path
args = sys.argv[1:]
path = Path(args[args.index('--out') + 1])
seed = int(args[args.index('--seed') + 1])
marker = Path(__file__).with_name('fail-once')
if marker.exists():
    marker.unlink()
    print('interrupted generation')
    sys.exit(11)
with path.open('w') as rows:
    rows.write('position\\t0\\t0\\t9\\t7g7f\\tgame\\n')
Path(f'{path}.diagnostics.jsonl').write_text(json.dumps({
    'source_game_id': f'{seed:016x}-0000000000000000', 'budgets': {'fixed': {'retained': 1}},
}) + '\\n')
Path(f'{path}.args').write_text('test generation settings\\n')
''')
            generator.chmod(0o755)
            weights, output = root / 'weights.bin', root / 'data'
            weights.write_bytes(b'stub')
            args = [str(Path(budget.__file__)), '--generator', str(generator), '--eval-file', str(weights),
                    '--output', str(output), '--cpu-seconds', '0.50', '--seed', '123']
            errors = io.StringIO()
            with patch.object(sys, 'argv', args), patch.object(tempfile, 'tempdir', directory), \
                    patch.object(budget, 'process_cpu', side_effect=[0, 0.125]), redirect_stderr(errors):
                with self.assertRaises(SystemExit) as failed:
                    budget.main()
            self.assertEqual(failed.exception.code, 1)
            self.assertIn('exit status 11', errors.getvalue())
            pending = output / 'pending-chunk'
            failure = json.loads((pending / 'failure.json').read_text())
            self.assertEqual((failure['chunk'], failure['seed'], failure['cpu_seconds']), (0, 123, 0.125))
            self.assertFalse(list(output.glob('chunk-*')))

            buffer = io.StringIO()
            with patch.object(sys, 'argv', [*args, '--resume']), redirect_stdout(buffer), \
                    patch.object(budget, 'process_cpu', side_effect=[1, 1.375]):
                budget.main()
            report = json.loads(buffer.getvalue())
            self.assertEqual((report['games'], report['positions'], report['chunks']), (1, 1, 1))
            self.assertEqual(report['failed_attempts'], 1)
            self.assertEqual(report['failed_generation_cpu_seconds'], 0.125)
            self.assertEqual(report['total_cpu_seconds'], 0.50)
            self.assertTrue(report['budget_reached'])
            self.assertIn('interrupted generation', (output / 'failed-000000' / 'generator.log').read_text())

            pending.mkdir()
            (pending / 'generator.log').write_text('unmeasured process exit')
            errors = io.StringIO()
            with patch.object(sys, 'argv', [*args, '--resume']), redirect_stderr(errors):
                with self.assertRaises(SystemExit) as failed:
                    budget.main()
            self.assertEqual(failed.exception.code, 1)
            self.assertIn('interrupted with no complete CPU measurement', errors.getvalue())
            self.assertEqual((pending / 'generator.log').read_text(), 'unmeasured process exit')


if __name__ == '__main__':
    unittest.main()
