import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import { openReviewStateDb, SECRET_ADDITION_RE } from '../src/pr-reviewer.js';
import {
    recordReviewTelemetry,
    recordFixerTelemetry,
    exportLocalTrainingDatasets,
} from '../src/pr-telemetry.js';
import { assertNoPrivateLocalFilesInPublicDir } from '../scripts/build_public_sft_release.js';
import { formatDemonstrationToChatMl } from '../src/verified-exercise-miner.js';

const PROJECT_ROOT = path.resolve(import.meta.dirname, '..');

test('assertNoPrivateLocalFilesInPublicDir allows clean public splits and rejects *_local.jsonl or pr_review_* files', (t) => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-public-guard-'));
    t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

    fs.writeFileSync(path.join(tmpDir, 'referee_calibration_dpo.jsonl'), '{}\n');
    fs.writeFileSync(path.join(tmpDir, 'lego_and_referee_calibration_sft.jsonl'), '{}\n');
    assert.deepEqual(assertNoPrivateLocalFilesInPublicDir(tmpDir).sort(), [
        'lego_and_referee_calibration_sft.jsonl',
        'referee_calibration_dpo.jsonl',
    ]);

    fs.writeFileSync(path.join(tmpDir, 'pr_review_dpo_local.jsonl'), '{}\n');
    assert.throws(() => assertNoPrivateLocalFilesInPublicDir(tmpDir), /forbidden in public release/i);

    fs.rmSync(path.join(tmpDir, 'pr_review_dpo_local.jsonl'));
    fs.writeFileSync(path.join(tmpDir, 'antigravity_traces_sft_local.jsonl'), '{}\n');
    assert.throws(() => assertNoPrivateLocalFilesInPublicDir(tmpDir), /forbidden in public release/i);

    fs.rmSync(path.join(tmpDir, 'antigravity_traces_sft_local.jsonl'));
    fs.writeFileSync(path.join(tmpDir, 'verified_exercises_train_local.jsonl'), '{}\n');
    assert.throws(() => assertNoPrivateLocalFilesInPublicDir(tmpDir), /forbidden in public release/i);
});

test('Colab QLoRA shell runners pass bash -n and default INCLUDE_LOCAL_PR_DATASETS=0', () => {
    for (const rel of ['scripts/run_qwen3_30b_qlora_g4.sh', 'scripts/run_gemma4_31b_qlora_g4.sh']) {
        const abs = path.join(PROJECT_ROOT, rel);
        execFileSync('bash', ['-n', abs], { encoding: 'utf8' });
        const src = fs.readFileSync(abs, 'utf8');
        assert.match(src, /INCLUDE_LOCAL_PR_DATASETS="\$\{INCLUDE_LOCAL_PR_DATASETS:-0\}"/);
        assert.match(src, /INCLUDE_LOCAL_VERIFIED_EXERCISES="\$\{INCLUDE_LOCAL_VERIFIED_EXERCISES:-0\}"/);
    }
});

test('Qwen 30B & Gemma 4 31B Python trainers resolve optional PR splits and load exported SFT/DPO JSONL cleanly', (t) => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jean-trainer-pr-'));
    t.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

    const stateDb = openReviewStateDb(':memory:');
    let exported;
    try {
        recordReviewTelemetry({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 95,
            headSha: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            primaryPrompt: 'Review carefully.',
            candidates: [
                {
                    kind: 'primary_dismissed',
                    file: 'src/ok.js',
                    line: 10,
                    rule: 'FALSE-ALARM',
                    additionText: 'return a + b;',
                    windowPrompt: 'File src/ok.js\n+10 return a + b;',
                    finding: { severity: 'WARNING', file: 'src/ok.js', line: 10, rule: 'FALSE-ALARM', description: 'False bug' },
                    refereeVerdict: 'dismissed',
                    probs: { confirmed: 0.1, dismissed: 0.85, failure: 0.1, guards: 0.8 },
                },
            ],
            secretRe: SECRET_ADDITION_RE,
        });
        recordFixerTelemetry({
            stateDb,
            repo: 'Acme/Platform',
            prNumber: 95,
            headSha: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            file: 'src/bug.js',
            rule: 'NULL-GUARD',
            systemPrompt: 'Fix safely.',
            userPrompt: 'Fix src/bug.js',
            verifiedOutput: '{"canFix":true,"edits":[{"file":"src/bug.js","search":"x.y","replace":"x?.y"}]}',
            secretRe: SECRET_ADDITION_RE,
        });
        exported = exportLocalTrainingDatasets(stateDb, {
            repo: 'Acme/Platform',
            outDir: tmpDir,
            secretRe: SECRET_ADDITION_RE,
        });
    } finally {
        stateDb.close();
    }

    assert.equal(exported.sftCount, 1);
    assert.equal(exported.dpoCount, 1);

    const sampleVerifiedEx = formatDemonstrationToChatMl(
        {
            exerciseId: 'jsts:math.js::add#whole',
            parentId: 'jsts:math.js::add',
            domain: 'jsts',
            format: 'whole',
            privacyScope: 'portable',
            promptPayload: 'Implement `add`.',
            referenceAnswer: '  return a + b;',
        },
        { ok: true, verifier: 'jsts-syntax', axioms: [] }
    );
    const verifiedExPath = path.join(tmpDir, 'verified_exercises_train_local.jsonl');
    fs.writeFileSync(verifiedExPath, JSON.stringify(sampleVerifiedEx) + '\n');

    const pyCheck = `
import argparse
import sys
from pathlib import Path

sys.path.insert(0, ${JSON.stringify(path.join(PROJECT_ROOT, 'scripts'))})
import train_qwen3_30b_qlora_g4 as qwen_tr
import train_gemma4_31b_qlora_g4 as gemma_tr

class StubTokenizer:
    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\\n{m.get('content', '')}<|im_end|>\\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\\n")
        return "".join(parts)

class StubDataset:
    def __init__(self, rows):
        self._rows = list(rows)
    @classmethod
    def from_list(cls, rows):
        return cls(rows)
    def shuffle(self, seed=42):
        return self
    def to_list(self):
        return list(self._rows)
    def __len__(self):
        return len(self._rows)

tok = StubTokenizer()
sft_path = ${JSON.stringify(exported.sftPath)}
dpo_path = ${JSON.stringify(exported.dpoPath)}
empty_path = str(Path(${JSON.stringify(tmpDir)}) / "empty.jsonl")
Path(empty_path).write_text("", encoding="utf-8")
missing_path = str(Path(${JSON.stringify(tmpDir)}) / "missing.jsonl")

for mod in (qwen_tr, gemma_tr):
    mod.Dataset = StubDataset
    ns_none = argparse.Namespace(
        pr_review_dataset=missing_path,
        pr_review_oversample=2,
        pr_review_dpo_dataset=empty_path,
        pr_review_dpo_oversample=2,
    )
    assert mod.resolve_optional_pr_review_paths(ns_none) == ([], [])

    ns_zero = argparse.Namespace(
        pr_review_dataset=sft_path,
        pr_review_oversample=0,
        pr_review_dpo_dataset=dpo_path,
        pr_review_dpo_oversample=0,
    )
    assert mod.resolve_optional_pr_review_paths(ns_zero) == ([], [])

    ns_real = argparse.Namespace(
        pr_review_dataset=sft_path,
        pr_review_oversample=3,
        pr_review_dpo_dataset=dpo_path,
        pr_review_dpo_oversample=2,
    )
    sfts, dpos = mod.resolve_optional_pr_review_paths(ns_real)
    assert len(sfts) == 3 and sfts[0] == sft_path
    assert len(dpos) == 2 and dpos[0] == Path(dpo_path)

    rendered_sft = mod._read_rendered_sft_records(sfts, tokenizer=tok, max_chars=36000)
    assert len(rendered_sft) == 3, f"expected 3 SFT records, got {len(rendered_sft)}"
    dpo_ds = mod.load_dpo_dataset(dpos, tokenizer=tok, max_chars=36000)
    assert len(dpo_ds) == 2, f"expected 2 DPO pairs, got {len(dpo_ds)}"

    # Verified exercises optional resolver + rendering check
    vex_path = ${JSON.stringify(verifiedExPath)}
    assert mod.resolve_optional_verified_exercise_paths(argparse.Namespace(verified_exercises_dataset=missing_path, verified_exercises_oversample=2)) == []
    assert mod.resolve_optional_verified_exercise_paths(argparse.Namespace(verified_exercises_dataset=empty_path, verified_exercises_oversample=2)) == []
    assert mod.resolve_optional_verified_exercise_paths(argparse.Namespace(verified_exercises_dataset=vex_path, verified_exercises_oversample=0)) == []
    vex_resolved = mod.resolve_optional_verified_exercise_paths(argparse.Namespace(verified_exercises_dataset=vex_path, verified_exercises_oversample=2))
    assert len(vex_resolved) == 2 and vex_resolved[0] == vex_path
    rendered_vex = mod._read_rendered_sft_records(vex_resolved, tokenizer=tok, max_chars=36000)
    assert len(rendered_vex) == 2, f"expected 2 verified exercise records, got {len(rendered_vex)}"

print("PYTHON_TRAINERS_OK")
`;

    const out = execFileSync('python3', ['-c', pyCheck], { encoding: 'utf8' });
    assert.match(out, /PYTHON_TRAINERS_OK/);
});
