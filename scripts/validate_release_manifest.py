#!/usr/bin/env python3
"""Validate the small, release-facing Sekirei manifest contract."""
import json
import re
import sys
from pathlib import Path

RELEASE = re.compile(r"^v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
PACKAGES = {"sekirei", "sekirei-core", "sekirei-bench", "sekirei-csa", "sekirei-match-runner", "sekirei-train"}
# Crates first published in v0.5.7.
PACKAGES_SINCE_0_5_7 = PACKAGES | {"sekirei-stats", "sekirei-data", "sekirei-book"}

# Crates first published after v0.5.7.
PACKAGES_AFTER_0_5_7 = PACKAGES_SINCE_0_5_7 | {"sekirei-types", "sekirei-nnue"}

def expected_packages(release_tuple):
    """Crates a manifest of this version must list."""
    if release_tuple is not None and release_tuple > (0, 5, 7):
        return PACKAGES_AFTER_0_5_7
    if release_tuple == (0, 5, 7):
        return PACKAGES_SINCE_0_5_7
    return PACKAGES

def validate(doc, *, allow_planned_publish=False):
    errors = []
    if doc.get("schema") != "sekirei.release-manifest.v1": errors.append("schema")
    release = doc.get("release", "")
    match = RELEASE.fullmatch(release)
    if not match: errors.append("release")
    version = release[1:] if match else None
    release_tuple = tuple(int(value) for value in match.groups()) if match else None
    expected = expected_packages(release_tuple)
    if not HEX40.fullmatch(doc.get("commit", "")): errors.append("commit")
    packages = doc.get("packages")
    if not isinstance(packages, dict) or set(packages) != expected or any(v != version for v in packages.values()): errors.append("packages")
    dependencies = doc.get("dependencies")
    # Manifests up to v0.5.6 pin lineprior; later releases no longer use it.
    if not isinstance(dependencies, dict) or not all(re.fullmatch(r"\d+\.\d+\.\d+", str(version)) for version in dependencies.values()): errors.append("dependencies")
    binary = doc.get("binary", {})
    if not isinstance(binary.get("path"), str) or not HEX64.fullmatch(binary.get("sha256", "")): errors.append("binary")
    publish = doc.get("publish", {})
    publish_common = (
        publish.get("registry") == "crates.io"
        and set(publish.get("crates", [])) == expected
    )
    verified_publish = (
        publish_common
        and publish.get("status") == "verified"
        and str(publish.get("workflow_run", "")).isdigit()
        and int(publish["workflow_run"]) > 0
    )
    planned_publish = (
        allow_planned_publish
        and publish_common
        and publish.get("status") == "planned"
        and publish.get("workflow_run") is None
    )
    if not (verified_publish or planned_publish): errors.append("publish")
    webassembly = doc.get("webassembly")
    if webassembly is not None or (release_tuple is not None and release_tuple >= (0, 4, 0)):
        webassembly = webassembly if isinstance(webassembly, dict) else {}
        expected_asset = f"sekirei-wasm-{version}.tgz" if version else None
        expected_url = (
            f"https://github.com/kent-tokyo/sekirei/releases/download/{release}/{expected_asset}"
            if version
            else None
        )
        if webassembly.get("package") != "sekirei-wasm": errors.append("webassembly.package")
        if webassembly.get("version") != version: errors.append("webassembly.version")
        if webassembly.get("registry") != "github-release": errors.append("webassembly.registry")
        if webassembly.get("asset") != expected_asset: errors.append("webassembly.asset")
        if webassembly.get("url") != expected_url: errors.append("webassembly.url")
        wasm_state = webassembly.get("status")
        if release_tuple is not None and release_tuple >= (0, 5, 1):
            if wasm_state not in {"planned", "verified"}:
                errors.append("webassembly.status")
        elif wasm_state not in {None, "verified"}:
            errors.append("webassembly.status")
        if wasm_state == "planned":
            if not allow_planned_publish:
                errors.append("webassembly.status")
            if "sha256" in webassembly:
                errors.append("webassembly.sha256")
            if "size" in webassembly:
                errors.append("webassembly.size")
        else:
            wasm_sha = webassembly.get("sha256")
            if not isinstance(wasm_sha, str) or not HEX64.fullmatch(wasm_sha): errors.append("webassembly.sha256")
            if not isinstance(webassembly.get("size"), int) or webassembly.get("size", 0) < 1: errors.append("webassembly.size")
        npm_status = webassembly.get("npm_registry_status")
        if npm_status not in {"not_published", "published", "unverified"}:
            errors.append("webassembly.npm_registry_status")
        if npm_status == "published":
            if wasm_state == "planned":
                errors.append("webassembly.npm_before_release_verification")
            if webassembly.get("npm_registry_version") != version:
                errors.append("webassembly.npm_registry_version")
            npm_integrity = webassembly.get("npm_registry_integrity")
            if not isinstance(npm_integrity, str) or not re.fullmatch(r"sha512-[A-Za-z0-9+/]+={0,2}", npm_integrity):
                errors.append("webassembly.npm_registry_integrity")
        attempt = webassembly.get("npm_publish_attempt")
        if attempt is not None:
            if not isinstance(attempt, dict) or attempt.get("result") not in {"verified", "failed", "unverified"}:
                errors.append("webassembly.npm_publish_attempt.result")
            elif not str(attempt.get("workflow_run", "")).isdigit() or int(attempt["workflow_run"]) < 1:
                errors.append("webassembly.npm_publish_attempt.workflow_run")
            elif npm_status == "published" and attempt["result"] != "verified":
                errors.append("webassembly.npm_publish_attempt.status_mismatch")
        elif npm_status == "unverified":
            errors.append("webassembly.npm_publish_attempt")
    measurement = doc.get("internal_measurement", {})
    if not isinstance(measurement.get("spec_top_n"), int) or measurement["spec_top_n"] < 0 or not isinstance(measurement.get("threads"), int) or measurement["threads"] < 1 or not isinstance(measurement.get("parallel"), int) or measurement["parallel"] < 1 or not isinstance(measurement.get("strength_claim"), bool): errors.append("internal_measurement")
    external = doc.get("external_opponents", {})
    if not isinstance(external.get("status"), str) or not isinstance(external.get("configuration"), str): errors.append("external_opponents")
    resume = doc.get("resume_verification")
    if resume is not None:
        if resume.get("schema") != "sekirei.resume-manifest.v1": errors.append("resume_verification.schema")
        if resume.get("status") != "verified": errors.append("resume_verification.status")
        for key in ("checkpoint_path", "log_path", "config_fingerprint"):
            if not isinstance(resume.get(key), str) or not resume[key]: errors.append(f"resume_verification.{key}")
        for key in ("checkpoint_sha256", "log_sha256"):
            if not HEX64.fullmatch(resume.get(key, "")): errors.append(f"resume_verification.{key}")
        for key in ("epoch_completed", "next_game_index", "optimizer_step", "teacher_cache_entries"):
            if not isinstance(resume.get(key), int) or resume[key] < 0: errors.append(f"resume_verification.{key}")
        artifacts = resume.get("artifacts")
        if not isinstance(artifacts, list) or {a.get("kind") for a in artifacts if isinstance(a, dict)} != {"resume_checkpoint", "execution_log"} or len(artifacts) != 2:
            errors.append("resume_verification.artifacts")
        else:
            for artifact in artifacts:
                if not isinstance(artifact.get("path"), str) or not artifact["path"]:
                    errors.append("resume_verification.artifacts.path")
                if not HEX64.fullmatch(artifact.get("sha256", "")):
                    errors.append("resume_verification.artifacts.sha256")
            by_kind = {artifact.get("kind"): artifact for artifact in artifacts}
            checkpoint_artifact = by_kind.get("resume_checkpoint", {})
            log_artifact = by_kind.get("execution_log", {})
            if checkpoint_artifact.get("path") != resume.get("checkpoint_path"):
                errors.append("resume_verification.artifacts.checkpoint_path_mismatch")
            if checkpoint_artifact.get("sha256") != resume.get("checkpoint_sha256"):
                errors.append("resume_verification.artifacts.checkpoint_sha256_mismatch")
            if log_artifact.get("path") != resume.get("log_path"):
                errors.append("resume_verification.artifacts.log_path_mismatch")
            if log_artifact.get("sha256") != resume.get("log_sha256"):
                errors.append("resume_verification.artifacts.log_sha256_mismatch")
    diagnostic = doc.get("evaluator_diagnostic")
    if diagnostic is not None:
        if diagnostic.get("schema") != "sekirei.evaluator-diagnostic.v1": errors.append("evaluator_diagnostic.schema")
        if diagnostic.get("classification") not in {"model_quality", "training_recipe_or_data", "inference_scale_or_quantization", "search_cost_budget", "undetermined"}: errors.append("evaluator_diagnostic.classification")
        if diagnostic.get("confidence") not in {"low", "medium", "high"}: errors.append("evaluator_diagnostic.confidence")
        if not isinstance(diagnostic.get("reasons"), list) or not all(isinstance(x, str) for x in diagnostic["reasons"]): errors.append("evaluator_diagnostic.reasons")
        if not isinstance(diagnostic.get("evidence"), dict): errors.append("evaluator_diagnostic.evidence")
    mcts = doc.get("mcts_diagnostic")
    if mcts is not None:
        if mcts.get("schema") != "sekirei.mcts-diagnostic.v1": errors.append("mcts_diagnostic.schema")
        if mcts.get("mode") not in {"TreeMcts", "SharedMcts"}: errors.append("mcts_diagnostic.mode")
        for key in ("simulations", "arena_nodes", "transposition_hits"):
            if not isinstance(mcts.get(key), int) or mcts[key] < 0: errors.append(f"mcts_diagnostic.{key}")
        if not isinstance(mcts.get("strength_claim"), bool) or mcts.get("strength_claim"):
            errors.append("mcts_diagnostic.strength_claim")
    search = doc.get("search_diagnostic")
    if search is not None:
        if search.get("schema") != "sekirei.search-diagnostic.v1": errors.append("search_diagnostic.schema")
        if not isinstance(search.get("budget"), str) or not search["budget"]: errors.append("search_diagnostic.budget")
        for key in ("depth", "nodes", "tt_probes", "tt_hits", "order_tt", "order_killer", "order_countermove", "order_history"):
            if not isinstance(search.get(key), int) or search[key] < 0:
                errors.append(f"search_diagnostic.{key}")
        if not isinstance(search.get("strength_claim"), bool) or search.get("strength_claim"):
            errors.append("search_diagnostic.strength_claim")
    diagnostic_artifacts = doc.get("diagnostic_artifacts")
    if diagnostic_artifacts is not None:
        if diagnostic_artifacts.get("diagnostic_only") is not True:
            errors.append("diagnostic_artifacts.diagnostic_only")
        if diagnostic_artifacts.get("strength_claim") != "not_permitted":
            errors.append("diagnostic_artifacts.strength_claim")
        artifacts = diagnostic_artifacts.get("artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            errors.append("diagnostic_artifacts.artifacts")
        else:
            for index, artifact in enumerate(artifacts):
                prefix = f"diagnostic_artifacts.artifacts[{index}]"
                if not isinstance(artifact, dict):
                    errors.append(prefix)
                    continue
                if not isinstance(artifact.get("path"), str) or not artifact["path"]:
                    errors.append(prefix + ".path")
                if not HEX64.fullmatch(artifact.get("sha256", "")):
                    errors.append(prefix + ".sha256")
                if not isinstance(artifact.get("schema"), str) or not artifact["schema"]:
                    errors.append(prefix + ".schema")
    comparison = doc.get("mcts_comparison")
    if comparison is not None:
        if comparison.get("schema") != "sekirei.mcts-comparison.v1": errors.append("mcts_comparison.schema")
        for key in ("simulations", "max_depth", "repeats"):
            if not isinstance(comparison.get(key), int) or comparison[key] < 1: errors.append(f"mcts_comparison.{key}")
        if not isinstance(comparison.get("strength_claim"), bool) or comparison.get("strength_claim"):
            errors.append("mcts_comparison.strength_claim")
        positions = comparison.get("positions")
        if not isinstance(positions, list) or not positions:
            errors.append("mcts_comparison.positions")
        else:
            for index, position in enumerate(positions):
                prefix = f"mcts_comparison.positions[{index}]"
                if not isinstance(position, dict) or not isinstance(position.get("name"), str) or not position["name"]:
                    errors.append(prefix + ".name")
                    continue
                for mode in ("tree", "shared"):
                    result = position.get(mode)
                    if not isinstance(result, dict):
                        errors.append(f"{prefix}.{mode}")
                        continue
                    for key in ("nodes", "transposition_hits"):
                        if not isinstance(result.get(key), int) or result[key] < 0:
                            errors.append(f"{prefix}.{mode}.{key}")
                    if not isinstance(result.get("score"), int):
                        errors.append(f"{prefix}.{mode}.score")
                    if not isinstance(result.get("best_move"), str) or not result["best_move"]:
                        errors.append(f"{prefix}.{mode}.best_move")
    readiness = doc.get("candidate_readiness")
    if readiness is not None:
        if readiness.get("schema") != "sekirei.candidate-readiness.v1": errors.append("candidate_readiness.schema")
        if not isinstance(readiness.get("candidate"), str) or not readiness["candidate"]: errors.append("candidate_readiness.candidate")
        if not HEX64.fullmatch(readiness.get("candidate_sha256", "")): errors.append("candidate_readiness.candidate_sha256")
        if not isinstance(readiness.get("candidate_hash_matches"), bool): errors.append("candidate_readiness.candidate_hash_matches")
        if not isinstance(readiness.get("calibration_pinned"), bool): errors.append("candidate_readiness.calibration_pinned")
        probe = readiness.get("strict_probe")
        if not isinstance(probe, dict):
            errors.append("candidate_readiness.strict_probe")
        else:
            if not isinstance(probe.get("passed"), bool): errors.append("candidate_readiness.strict_probe.passed")
            if probe.get("passed") is True:
                for key in ("strict_pass", "reload_deterministic"):
                    if probe.get(key) is not True:
                        errors.append(f"candidate_readiness.strict_probe.{key}")
                for key in ("l2_distinct_values", "out_distinct_values"):
                    if not isinstance(probe.get(key), int) or probe[key] < 2:
                        errors.append(f"candidate_readiness.strict_probe.{key}")
        if not isinstance(readiness.get("ready_for_strength_gate"), bool): errors.append("candidate_readiness.ready_for_strength_gate")
        if readiness.get("strength_claim") is not False: errors.append("candidate_readiness.strength_claim")
        if readiness.get("ready_for_strength_gate") is True:
            if readiness.get("candidate_hash_matches") is not True:
                errors.append("candidate_readiness.ready_requires_candidate_hash")
            if readiness.get("calibration_pinned") is not True:
                errors.append("candidate_readiness.ready_requires_calibration")
            if not isinstance(probe, dict) or probe.get("passed") is not True:
                errors.append("candidate_readiness.ready_requires_strict_probe")
    return errors

def main(argv=None):
    path = Path((argv or sys.argv[1:])[0])
    try: doc = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"invalid manifest: {exc}", file=sys.stderr); return 2
    errors = validate(doc)
    if errors:
        print("invalid release manifest: " + ", ".join(errors), file=sys.stderr); return 1
    print(f"valid release manifest: {path}"); return 0

if __name__ == "__main__": sys.exit(main())
