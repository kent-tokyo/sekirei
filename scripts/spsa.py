#!/usr/bin/env python3
r"""SPSA and BSPSA tuning of Sekirei search constants by self-play.

usage:
  spsa.py --engine target/release/sekirei --match target/release/sekirei-match \
          --baseline nnue --eval-file /abs/sekirei-halfkp-r6-v0.5.0.bin \
          --params spsa_params.txt --openings openings.sfen \
          --games 30000 --workers 3 --byoyomi 100 --state spsa_state.json

The engine must be a build with the `tune` and `opening-book` features
(``--features tune,opening-book``; the latter for ``UseBook=false``): it exposes each tunable
constant as a USI spin option `T_<NAME>` with its range. The params file
lists what to tune, one per line (`#` starts a comment):

  NAME  start  c_end  [r_end  [prior_sd  sigma]]

c_end is the final perturbation size in the parameter's own units (about a
tenth to a twentieth of its useful range); r_end (default 0.002) the final
learning rate. The schedule follows fishtest's SPSA: c_k = c / k^0.101,
a_k = a / (A + k)^0.602 with A = N / 10, where N = games / 2 and c, a are
chosen so that c_N = c_end and a_N / c_N^2 = r_end.

Each iteration plays one colour-swapped game pair on a random opening:
theta + c_k * delta against theta - c_k * delta, delta in {-1, +1}^n.
With R = wins - losses of the plus side (-2..2), every parameter moves by
a_k * R * delta_i / c_k. Workers run pairs in parallel and apply their
results as they finish (asynchronous SPSA, as fishtest does).

With ``--method bspsa``, use the full covariance update from
https://arxiv.org/abs/2205.15602, equations (14)–(16). The optional columns
set the prior standard deviation and the curvature scale in parameter units.
By default the prior SD is four final perturbations and the quadratic model
assumes a five-Elo loss one prior SD from the optimum. ``--bspsa-tau`` is the
standard deviation of the paired result (wins minus losses).

The state file saves the proposed pair before play and its update after play.
Resume with the same command; unfinished pairs keep their original settings
and opening. Create the file named by --stop-file (default res/STOP) to stop
after in-flight pairs finish.

``--baseline`` is mandatory so a tuning run cannot silently inherit an
evaluator from an old default. ``nnue`` sends the same ``--eval-file`` and
``--fv-scale`` to both arms (the project rule is to tune with r6);
``material`` sends neither. The state file records the evaluator, including
the weight's SHA-256, and refuses to resume under a different one.
"""
import argparse
import fcntl
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sekirei_tools.artifacts import file_sha256  # noqa: E402

GAMMA, ALPHA = 0.101, 0.602
DEFAULT_TAU = 0.9
FIXED_OPTIONS = ("Threads=1", "SpecTopN=0", "UseBook=false", "Hash=64")


def evaluator_contract(args):
    """What decides the meaning of a game result, stored with the state."""
    contract = {"evaluator": args.baseline, "fixed_options": list(FIXED_OPTIONS)}
    if args.baseline == "nnue":
        contract["eval_sha256"] = file_sha256(Path(args.eval_file))
        contract["fv_scale"] = args.fv_scale
    return contract


def base_options(args):
    options = list(FIXED_OPTIONS)
    if args.baseline == "nnue":
        options += [f"EvalFile={args.eval_file}", f"FV_SCALE={args.fv_scale}"]
    return options


def engine_ranges(engine):
    out = subprocess.run([engine], input="usi\nquit\n", capture_output=True,
                         text=True, timeout=60).stdout
    ranges = {}
    for m in re.finditer(r"option name T_(\w+) type spin default (-?\d+) min (-?\d+) max (-?\d+)", out):
        ranges[m.group(1)] = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
    return ranges


def read_params(path, ranges):
    params = []
    with open(path, encoding="utf-8") as params_file:
        for line in params_file:
            line = line.split("#", 1)[0].split()
            if not line:
                continue
            name, start, c_end = line[0], float(line[1]), float(line[2])
            r_end = float(line[3]) if len(line) > 3 else 0.002
            if len(line) not in (3, 4, 6):
                sys.exit(f"{name}: expected start, c_end, optional r_end and prior_sd sigma")
            if any(p["name"] == name for p in params):
                sys.exit(f"{name}: duplicate parameter")
            if name not in ranges:
                sys.exit(f"{name}: not a T_ option of this engine (tune build?)")
            _, lo, hi = ranges[name]
            if not lo <= start <= hi or not all(
                math.isfinite(value) and value > 0 for value in (c_end, r_end)
            ):
                sys.exit(f"{name}: invalid start, perturbation or learning rate")
            param = {"name": name, "start": start, "c_end": c_end, "r_end": r_end,
                     "min": lo, "max": hi}
            if len(line) == 6:
                prior_sd, sigma = map(float, line[4:])
                if not all(math.isfinite(value) and value > 0 for value in (prior_sd, sigma)):
                    sys.exit(f"{name}: invalid BSPSA prior SD or sigma")
                param.update(prior_sd=prior_sd, sigma=sigma)
            params.append(param)
    if not params:
        sys.exit("no tuning parameters")
    return params


def bspsa_prior(params, tau):
    sd = [p.get("prior_sd", 4 * p["c_end"]) for p in params]
    # A one-SD displacement costs five Elo in the default quadratic model.
    scale = math.sqrt(2 * math.log(10) * 5 / 400)
    return {"sd": sd, "sigma": [p.get("sigma", s / scale) for p, s in zip(params, sd)],
            "tau": tau}


def bayesian_update(mean, covariance, plus, minus, sigma, tau, result):
    """Apply equations (14)–(16) in covariance form via a rank-one update.

    The midpoint of the actual engine options can differ from the nominal
    centre after rounding or clipping. It also stays fixed if this pair
    finishes after other workers have already moved the posterior mean.
    """
    coefficients = [(p - m) / s**2 for p, m, s in zip(plus, minus, sigma)]
    predicted = sum(a * (x - (p + m) / 2)
                    for a, x, p, m in zip(coefficients, mean, plus, minus))
    projected = [sum(a * v for a, v in zip(coefficients, row)) for row in covariance]
    variance = tau**2 + sum(a * v for a, v in zip(coefficients, projected))
    residual = result - predicted
    return (
        [x + v * residual / variance for x, v in zip(mean, projected)],
        [[value - projected[i] * projected[j] / variance
          for j, value in enumerate(row)] for i, row in enumerate(covariance)],
    )


class Spsa:
    def __init__(self, args, params):
        self.args = args
        self.params = params
        self.n_iter = args.games // 2
        self.big_a = 0.1 * self.n_iter
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.failed = False
        self.method = getattr(args, "method", "spsa")
        self.prior = (bspsa_prior(params, args.bspsa_tau) if self.method == "bspsa" else None)
        evaluator = evaluator_contract(args)
        contract = {
            **evaluator,
            "method": self.method,
            "prior": self.prior,
            "params": params,
            "byoyomi": args.byoyomi,
            "workers": getattr(args, "workers", None),
            "openings_sha256": file_sha256(Path(args.openings)),
        }
        for role in ("engine", "match"):
            binary = Path(getattr(args, role))
            contract[role] = file_sha256(binary) if binary.is_file() else str(binary)

        seed = getattr(args, "seed", None)
        self.state = {
            "iter": 0, "done": 0, "theta": {p["name"]: p["start"] for p in params},
            "wins": 0, "losses": 0, "draws": 0, "history": [],
            "contract": contract, "seed": random.getrandbits(64) if seed is None else seed,
            "pending": {}, "n_iter": self.n_iter,
        }
        if self.prior:
            self.state["covariance"] = [
                [sigma**2 if i == j else 0.0 for j in range(len(params))]
                for i, sigma in enumerate(self.prior["sd"])
            ]
        if os.path.exists(args.state):
            with open(args.state, encoding="utf-8") as state_file:
                saved = json.load(state_file)
            same_run = (
                saved.get("n_iter") == self.n_iter
                and set(saved["theta"]) == set(self.state["theta"])
            )
            if (same_run and saved.get("contract") == contract
                    and (seed is None or saved.get("seed") == seed)):
                self.state.update(saved)
            elif same_run and self.method == "spsa" and saved.get("contract") == evaluator:
                self.state.update(saved, contract=contract, iter=saved["done"])
            else:
                sys.exit(
                    f"{args.state} belongs to a different run or evaluator contract; "
                    "use a different --state file"
                )
            print(f"resuming at pair {self.state['done']}", flush=True)
        self.pending_on_resume = iter(sorted(self.state["pending"], key=int))
        with open(args.openings, encoding="utf-8") as openings_file:
            self.openings = [l.strip() for l in openings_file
                             if l.strip() and not l.lstrip().startswith("#")]
        if not self.openings:
            sys.exit("no tuning openings")

    def save(self):
        tmp = self.args.state + ".tmp"
        with open(tmp, "w", encoding="utf-8") as state_file:
            json.dump(self.state, state_file, indent=1, allow_nan=False)
        os.replace(tmp, self.args.state)

    def schedule(self, p, k):
        c = p["c_end"] * self.n_iter ** GAMMA
        a = p["r_end"] * p["c_end"] ** 2 * (self.big_a + self.n_iter) ** ALPHA
        return c / k ** GAMMA, a / (self.big_a + k) ** ALPHA

    def clamp(self, p, v):
        return min(max(v, p["min"]), p["max"])

    def next_job(self):
        with self.lock:
            if self.stop.is_set():
                return None
            pending_key = next(self.pending_on_resume, None)
            if pending_key is not None:
                return self.state["pending"][pending_key]
            if self.state["iter"] >= self.n_iter:
                return None
            self.state["iter"] += 1
            k = self.state["iter"]
            rng = random.Random(f"{self.state['seed']}:{k}")
            job = {"k": k, "plus": {}, "minus": {}, "delta": {}, "ck": {}, "ak": {}}
            job["opening"] = rng.choice(self.openings)
            for p in self.params:
                ck, ak = self.schedule(p, k)
                d = rng.choice((-1, 1))
                th = self.clamp(p, self.state["theta"][p["name"]])
                job["delta"][p["name"]] = d
                job["ck"][p["name"]] = ck
                job["ak"][p["name"]] = ak
                job["plus"][p["name"]] = round(self.clamp(p, th + ck * d))
                job["minus"][p["name"]] = round(self.clamp(p, th - ck * d))
            self.state["pending"][str(k)] = job
            self.save()
            return job

    def play(self, job):
        a = self.args
        base = base_options(a)
        cmd = [a.match, "--engine1", a.engine, "--engine2", a.engine,
               "--games-per-position", "2", "--byoyomi", str(a.byoyomi)]
        for side, values in ((1, job["plus"]), (2, job["minus"])):
            for o in base + [f"T_{n}={v}" for n, v in values.items()]:
                cmd += [f"--engine-option{side}", o]
        with tempfile.NamedTemporaryFile("w", suffix=".sfen", delete=False) as f:
            f.write(job["opening"] + "\n")
            pos = f.name
        try:
            completed = subprocess.run(
                cmd + ["--positions", pos], capture_output=True, text=True,
                env=dict(os.environ, RAYON_NUM_THREADS="1"),
            )
        finally:
            os.unlink(pos)
        out = completed.stdout
        if completed.returncode != 0:
            raise RuntimeError("match failed:\n" + (out + completed.stderr)[-2000:])
        outcomes = re.findall(r"^Game +\d+: .* → (Engine[12] Win|Draw)(.*)$", out, re.M)
        if len(outcomes) != 2 or "=== Results after 2 games ===" not in out or any(
            re.match(r" \((?:invalid declaration|illegal|engine error|time forfeit)\)", reason)
            for _, reason in outcomes
        ):
            raise RuntimeError("invalid match pair:\n" + out[-2000:])
        labels = [label for label, _ in outcomes]
        return labels.count("Engine1 Win"), labels.count("Engine2 Win"), labels.count("Draw")

    def apply(self, job, w, l, d):
        with self.lock:
            st = self.state
            if self.prior:
                names = list(st["theta"])
                mean, st["covariance"] = bayesian_update(
                    [st["theta"][n] for n in names], st["covariance"],
                    [job["plus"][n] for n in names], [job["minus"][n] for n in names],
                    self.prior["sigma"], self.prior["tau"], w - l,
                )
                st["theta"] = dict(zip(names, mean))
            else:
                for p in self.params:
                    n = p["name"]
                    step = job["ak"][n] * (w - l) * job["delta"][n] / job["ck"][n]
                    st["theta"][n] = self.clamp(p, st["theta"][n] + step)
            if "k" in job:
                del st["pending"][str(job["k"])]
            st["done"] += 1
            st["wins"] += w; st["losses"] += l; st["draws"] += d
            if st["done"] % 50 == 0 or st["done"] == self.n_iter:
                st["history"].append({"pair": st["done"], "time": time.strftime("%F %T"),
                                      "theta": dict(st["theta"])})
                shown = " ".join(f"{n}={v:.1f}" for n, v in st["theta"].items())
                print(f"{time.strftime('%F %T')} pair {st['done']}/{self.n_iter} {shown}", flush=True)
            self.save()

    def worker(self):
        try:
            while not self.stop.is_set() and not os.path.exists(self.args.stop_file):
                job = self.next_job()
                if job is None:
                    return
                self.apply(job, *self.play(job))
        except Exception as exc:
            self.failed = True
            self.stop.set()
            print(f"worker stopped: {exc}", file=sys.stderr, flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--method", choices=("spsa", "bspsa"), default="spsa")
    ap.add_argument("--bspsa-tau", type=float, default=DEFAULT_TAU)
    ap.add_argument("--params", required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--byoyomi", type=int, default=100)
    ap.add_argument("--openings", required=True)
    ap.add_argument(
        "--baseline",
        required=True,
        choices=("material", "nnue"),
        help="explicit evaluator for both arms",
    )
    ap.add_argument("--eval-file", help="NNUE weight for --baseline nnue")
    ap.add_argument("--fv-scale", type=int, help="FV_SCALE for --baseline nnue (default 24)")
    ap.add_argument("--match", default="target/release/sekirei-match")
    ap.add_argument("--state", default="spsa_state.json")
    ap.add_argument("--stop-file", default="res/STOP")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)
    if args.baseline == "nnue":
        if not args.eval_file:
            ap.error("--baseline nnue needs --eval-file")
        if not os.path.isfile(args.eval_file):
            ap.error(f"--eval-file not found: {args.eval_file}")
        args.eval_file = os.path.abspath(args.eval_file)
        if args.fv_scale is None:
            args.fv_scale = 24
    elif args.eval_file or args.fv_scale is not None:
        ap.error("--eval-file and --fv-scale only apply to --baseline nnue")
    if args.games <= 0 or args.games % 2:
        ap.error("--games must be a positive even number (one color-swapped pair per iteration)")
    if args.workers <= 0:
        ap.error("--workers must be positive")
    if args.byoyomi <= 0:
        ap.error("--byoyomi must be positive")
    if not math.isfinite(args.bspsa_tau) or args.bspsa_tau <= 0:
        ap.error("--bspsa-tau must be finite and positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    # Lock a stable path because the JSON state is replaced atomically.
    with open(args.state + ".lock", "a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"another tuner owns {args.state}")
        return run(args)


def run(args):
    params = read_params(args.params, engine_ranges(args.engine))
    spsa = Spsa(args, params)
    print(f"{time.strftime('%F %T')} {spsa.method.upper()} {len(params)} params, {spsa.n_iter} pairs, "
          f"{args.workers} workers, byoyomi {args.byoyomi} ms", flush=True)
    threads = [threading.Thread(target=spsa.worker, daemon=True) for _ in range(args.workers)]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(timeout=0.2)
    except KeyboardInterrupt:
        spsa.stop.set()
        print("interrupted; waiting for workers to finish", flush=True)
        for t in threads:
            t.join()
    st = spsa.state
    print(f"{time.strftime('%F %T')} done {st['done']} pairs (plus side {st['wins']}-{st['losses']}-{st['draws']})")
    for p in params:
        name = p["name"]
        value = spsa.clamp(p, st["theta"][name])
        print(f"  {name} = {round(value)} (estimate {value:.1f}, start {p['start']})")
    return 1 if spsa.failed else 0


if __name__ == "__main__":
    sys.exit(main())
