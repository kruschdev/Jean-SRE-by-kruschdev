#!/usr/bin/env node
/**
 * @module local-ci
 * @description Sovereign Local 21-Gate Clean-Room CI Daemon (`jean-sre/local-ci`).
 * Polls GitHub repositories via ETag from `krusch`, syncs commit objects over SSH to
 * `kruschdev` (`/dev/shm/roughin-local-ci` ECC RAM tmpfs — strict OS drive protection),
 * runs all 21 CI gates inside a clean detached git worktree against an ephemeral database in
 * `pgvector/pgvector:pg17`, and posts native GitHub Commit Status checks (`jean-sre/local-ci`).
 */

import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { StringDecoder } from 'node:string_decoder';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

import { envOr, envInt } from '@krusch/toolkit/config';
import { withSingleInstanceLock, attachDaemonSignals } from '@krusch/toolkit/cli';
import { okEnvelope, errorEnvelope } from '@krusch/toolkit/http';
import {
    safeFetch,
    scrubSensitiveText,
    readJsonWithTimeout,
    readTextWithTimeout,
} from '@krusch/toolkit/security';
import { openSqliteDb } from '@krusch/toolkit/sqlite';

import {
    createGitHubAuthProvider,
    parseLocalRepoMap,
    parseNextLinkHeader,
    parseRepoSlug,
    sliceUtf16Safe,
    resolvePollSeconds,
    unwrapSafeFetch,
} from './pr-reviewer.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..');
const HOMELAB_ROOT = path.resolve(PROJECT_ROOT, '..', '..');

export const LOCAL_CI_STATUS_CONTEXT = 'jean-sre/local-ci';
export const PROFILE_REQUIRED_GATES = Object.freeze({
    full: Object.freeze([
        'install',
        'build-packages',
        'build-frontends',
        'db-migrate',
        'zero-leaks',
        'formal-installer-test',
        'setup-formal-kernel',
        'formal-kernel',
        'build-kernel',
        'foundation',
        'mep-kernel',
        'stairs',
        'structural',
        'blueprints',
        'walls',
        'glazing',
        '4d-ontology',
        'folio',
        'roughin-network',
        'roughin-suite',
        'apps-e2e',
    ]),
});

const GITHUB_API_BASE = 'https://api.github.com';
const GITHUB_API_VERSION = '2022-11-28';
const USER_AGENT = 'jean-sre-local-ci/1.0';
const HEX_SHA_RE = /^[0-9a-f]{40}$/i;
const SSH_HOST_RE = /^[A-Za-z0-9._-]+$/;
const SAFE_DATA_ROOT_RE = /^\/(?:mnt\/(?:data|data2)|dev\/shm)\/[A-Za-z0-9._/-]+$/;
const SAFE_PROFILE_RE = /^[A-Za-z0-9._-]+$/;
const COMPLETED_STATES = new Set(['success', 'failure']);
const MAX_OUTPUT_TAIL_CHARS = 32_768;
const MAX_PULL_PAGES = 10;
const MAX_MARKER_LINE_LENGTH = 4096;
const DEFAULT_INFRA_ERROR_COOLDOWN_MS = 15 * 60_000;
const SSH_DEDICATED_OPTS = [
    '-o',
    'BatchMode=yes',
    '-o',
    'ConnectTimeout=10',
    '-o',
    'ControlMaster=no',
    '-o',
    'ControlPath=none',
    '-o',
    'ServerAliveInterval=15',
    '-o',
    'ServerAliveCountMax=6',
];
const GIT_DEDICATED_SSH_CMD =
    'ssh -o BatchMode=yes -o ConnectTimeout=10 -o ControlMaster=no -o ControlPath=none -o ServerAliveInterval=15 -o ServerAliveCountMax=6';

/**
 * Validate a full 40-character hexadecimal Git commit SHA.
 *
 * @param {string} sha
 * @returns {string}
 */
export function assertValidCommitSha(sha) {
    const trimmed = String(sha || '').trim().toLowerCase();
    if (!HEX_SHA_RE.test(trimmed)) {
        throw new Error(`Invalid commit SHA: "${String(sha ?? '')}"`);
    }
    return trimmed;
}

/**
 * Validate an SSH host alias or hostname strictly against option/shell injection.
 *
 * @param {string} host
 * @returns {string}
 */
export function assertValidSshHost(host) {
    const trimmed = String(host || '').trim();
    if (!trimmed || trimmed.startsWith('-') || !SSH_HOST_RE.test(trimmed)) {
        throw new Error(`Invalid SSH host: "${String(host ?? '')}"`);
    }
    return trimmed;
}

/**
 * Enforce OS Drive Protection on remote worker paths: only `/mnt/data/...`, `/mnt/data2/...`,
 * or `/dev/shm/...` (RAM tmpfs) subdirectories with safe path characters and no `..` traversal
 * are permitted.
 *
 * @param {string} remotePath
 * @returns {string}
 */
export function assertSafeRemoteDataPath(remotePath) {
    const raw = String(remotePath || '').trim();
    if (!raw || raw.includes('..') || raw.includes('\0') || /[\s$`\\;|&<>]/.test(raw)) {
        throw new Error(`Unsafe remote data path rejected: "${raw}"`);
    }
    const normalized = path.posix.normalize(raw).replace(/\/+$/, '');
    if (!SAFE_DATA_ROOT_RE.test(normalized)) {
        throw new Error(
            `OS Drive Protection rejected remote path "${raw}" — must reside under /mnt/data/<subdir>, /mnt/data2/<subdir>, or /dev/shm/<subdir>`
        );
    }
    return normalized;
}

function assertValidPgPort(portValue) {
    const port = Number(portValue);
    if (!Number.isInteger(port) || port < 1024 || port > 65535) {
        throw new Error(`Invalid PostgreSQL port: ${String(portValue)}`);
    }
    return port;
}

function assertValidProfile(profile) {
    const trimmed = String(profile || 'full').trim();
    if (!SAFE_PROFILE_RE.test(trimmed)) {
        throw new Error(`Invalid CI profile: "${String(profile ?? '')}"`);
    }
    return trimmed;
}

function buildGitHubHeaders(token = null, extra = {}) {
    return {
        Accept: 'application/vnd.github+json',
        'User-Agent': USER_AGENT,
        'X-GitHub-Api-Version': GITHUB_API_VERSION,
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
        ...extra,
    };
}

/**
 * Compute a canonical deterministic fingerprint for a list of required CI gate IDs.
 *
 * @param {string[]|null|undefined} gates
 * @returns {string}
 */
export function computeRequiredGatesFingerprint(gates) {
    if (!Array.isArray(gates) || gates.length === 0) {
        return '';
    }
    const normalized = [...new Set(gates.map((g) => String(g ?? '').trim()).filter(Boolean))].sort();
    return normalized.length === 0 ? '' : JSON.stringify(normalized);
}

/**
 * Resolve required CI gates for a profile, rejecting explicit empty `requiredGates`.
 *
 * @param {string} profile
 * @param {string[]|undefined} requiredGates
 * @returns {string[]|null}
 */
export function resolveRequiredGates(profile, requiredGates) {
    if (requiredGates !== undefined) {
        if (!Array.isArray(requiredGates)) {
            throw new Error('requiredGates must be a non-empty array of gate IDs');
        }
        const normalized = [...new Set(requiredGates.map((g) => String(g ?? '').trim()).filter(Boolean))];
        if (normalized.length === 0) {
            throw new Error('requiredGates must not be empty');
        }
        return normalized;
    }
    const profileGates = PROFILE_REQUIRED_GATES[profile];
    return Array.isArray(profileGates) && profileGates.length > 0 ? [...profileGates] : null;
}

/**
 * Open and initialize the SQLite WAL state database for Sovereign Local CI.
 *
 * @param {string} [dbPath]
 */
export function openLocalCiStateDb(
    dbPath = envOr('JEAN_LOCAL_CI_DB_PATH', path.join(PROJECT_ROOT, 'data', 'local-ci.sqlite'))
) {
    const handle = openSqliteDb(dbPath, { wal: true, busyTimeout: 5000 });
    handle.exec(`
        CREATE TABLE IF NOT EXISTS http_etags (
            cache_key TEXT PRIMARY KEY,
            etag TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            updated_at INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS ci_runs (
            repo TEXT NOT NULL,
            head_sha TEXT NOT NULL,
            profile TEXT NOT NULL,
            required_gates_fingerprint TEXT NOT NULL DEFAULT '',
            pr_number INTEGER,
            ref_name TEXT,
            status_state TEXT NOT NULL,
            steps_passed INTEGER NOT NULL,
            steps_total INTEGER NOT NULL,
            failed_step TEXT,
            duration_ms INTEGER NOT NULL,
            log_path TEXT,
            summary TEXT NOT NULL,
            completed_at INTEGER NOT NULL,
            PRIMARY KEY (repo, head_sha, profile)
        );
    `);
    const ciRunsCols = handle.query('PRAGMA table_info(ci_runs)');
    if (!ciRunsCols.some((c) => c.name === 'required_gates_fingerprint')) {
        handle.exec("ALTER TABLE ci_runs ADD COLUMN required_gates_fingerprint TEXT NOT NULL DEFAULT ''");
    }
    return handle;
}

/**
 * Create an incremental `::JEAN_CI_STEP_*::` marker parser that avoids retaining unbounded output.
 */
export function createCiStepMarkerParser() {
    let stepsPassed = 0;
    let stepsSkipped = 0;
    let stepsStarted = 0;
    let stepsFailed = 0;
    let failedStep = null;
    const activeStarts = new Map();
    let unmatchedOkCount = 0;
    const stepTimings = {};
    let remainder = '';
    let inOverlongLine = false;

    const processLine = (rawLine) => {
        const line = rawLine.trim();
        let match;
        if ((match = line.match(/^::JEAN_CI_STEP_START::([A-Za-z0-9._-]+)$/))) {
            stepsStarted += 1;
            activeStarts.set(match[1], (activeStarts.get(match[1]) || 0) + 1);
        } else if ((match = line.match(/^::JEAN_CI_STEP_OK::([A-Za-z0-9._-]+)::(\d+)$/))) {
            stepsPassed += 1;
            const count = activeStarts.get(match[1]) || 0;
            if (count > 0) {
                if (count === 1) {
                    activeStarts.delete(match[1]);
                } else {
                    activeStarts.set(match[1], count - 1);
                }
            } else {
                unmatchedOkCount += 1;
            }
            stepTimings[match[1]] = { status: 'ok', durationMs: Number(match[2]) };
        } else if ((match = line.match(/^::JEAN_CI_STEP_FAIL::([A-Za-z0-9._-]+)::(\d+)::(\d+)$/))) {
            stepsFailed += 1;
            failedStep = match[1];
            stepTimings[match[1]] = {
                status: 'fail',
                exitCode: Number(match[2]),
                durationMs: Number(match[3]),
            };
        } else if ((match = line.match(/^::JEAN_CI_STEP_SKIP::([A-Za-z0-9._-]+)$/))) {
            stepsSkipped += 1;
            stepTimings[match[1]] = { status: 'skipped', durationMs: 0 };
        }
    };

    return {
        push(chunk) {
            if (!chunk) return;
            let text = String(chunk);
            if (inOverlongLine) {
                const nlIdx = text.search(/\r|\n/);
                if (nlIdx === -1) return;
                inOverlongLine = false;
                text = text[nlIdx] === '\r' && text[nlIdx + 1] === '\n'
                    ? text.slice(nlIdx + 2)
                    : text.slice(nlIdx + 1);
                if (!text) return;
            }
            const combined = remainder + text;
            const lines = combined.split(/\r\n|[\r\n]/);
            remainder = lines.pop() ?? '';
            for (const line of lines) {
                if (line.length <= MAX_MARKER_LINE_LENGTH) {
                    processLine(line);
                }
            }
            if (remainder.length > MAX_MARKER_LINE_LENGTH) {
                inOverlongLine = true;
                remainder = '';
            }
        },
        finalize() {
            if (!inOverlongLine && remainder && remainder.length <= MAX_MARKER_LINE_LENGTH) {
                processLine(remainder);
            }
            remainder = '';
            inOverlongLine = false;
            const unmatchedMarkers = activeStarts.size > 0 || unmatchedOkCount > 0;
            const stepsTotal = Math.max(stepsStarted + stepsSkipped, stepsPassed + stepsSkipped + (failedStep ? 1 : 0));
            return {
                stepsPassed,
                stepsSkipped,
                stepsStarted,
                stepsFailed,
                stepsTotal,
                failedStep,
                unmatchedMarkers,
                stepTimings,
            };
        },
    };
}

/**
 * Parse structured `::JEAN_CI_STEP_*::` markers emitted by the clean-room remote script.
 *
 * @param {string} outputText
 */
export function parseCiStepMarkers(outputText) {
    const parser = createCiStepMarkerParser();
    parser.push(String(outputText ?? ''));
    return parser.finalize();
}

/**
 * Fetch GitHub JSON with ETag caching inside `http_etags`.
 */
async function githubGetJsonWithEtag({ url, cacheKey, stateDb, token, fetchImpl = safeFetch }) {
    const cached = stateDb.queryOne('SELECT etag, payload_json FROM http_etags WHERE cache_key = ?', [cacheKey]);

    const headers = buildGitHubHeaders(token, cached?.etag ? { 'If-None-Match': cached.etag } : {});
    const res = await unwrapSafeFetch(fetchImpl, url, { method: 'GET', headers });

    if (res.status === 304 && cached?.payload_json) {
        return { notModified: true, data: JSON.parse(cached.payload_json), headers: res.headers };
    }
    if (!res.ok) {
        const errBody = await readTextWithTimeout(res, 5_000);
        throw new Error(`GitHub GET ${cacheKey} failed (${res.status}): ${errBody}`);
    }

    const data = await readJsonWithTimeout(res, 15_000);
    const etag = res.headers?.get?.('etag');
    if (etag) {
        stateDb.run(
            `
                INSERT INTO http_etags (cache_key, etag, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    etag = excluded.etag,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
            `,
            [cacheKey, etag, JSON.stringify(data), Date.now()]
        );
    }
    return { notModified: false, data, headers: res.headers };
}

/**
 * Post a native GitHub Commit Status update for `jean-sre/local-ci`.
 */
export async function postLocalCiCommitStatus({
    owner,
    repo,
    sha,
    state,
    description,
    targetUrl,
    token,
    fetchImpl = safeFetch,
}) {
    const cleanSha = assertValidCommitSha(sha);
    const body = {
        state,
        context: LOCAL_CI_STATUS_CONTEXT,
        description: sliceUtf16Safe(scrubSensitiveText(description || ''), 135),
        ...(targetUrl ? { target_url: targetUrl } : {}),
    };
    const url = `${GITHUB_API_BASE}/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/statuses/${cleanSha}`;
    const res = await unwrapSafeFetch(fetchImpl, url, {
        method: 'POST',
        headers: buildGitHubHeaders(token, { 'Content-Type': 'application/json' }),
        body: JSON.stringify(body),
    });
    if (!res.ok) {
        const errText = await readTextWithTimeout(res, 5_000);
        throw new Error(`Failed to set ${LOCAL_CI_STATUS_CONTEXT} status (${res.status}): ${errText}`);
    }
}

export function defaultExecRunner(cmd, args, { cwd, timeoutMs = 120_000, input = null, onChunk = null } = {}) {
    return new Promise((resolve, reject) => {
        const child = spawn(cmd, args, {
            cwd,
            stdio: [input !== null ? 'pipe' : 'ignore', 'pipe', 'pipe'],
        });

        const stdoutDecoder = new StringDecoder('utf8');
        const stderrDecoder = new StringDecoder('utf8');
        const markerParser = createCiStepMarkerParser();
        let tail = '';
        let timedOut = false;
        let settled = false;

        const handleText = (chunk, isStdout = false, stream = null) => {
            if (!chunk) return;
            if (isStdout) {
                markerParser.push(chunk);
            }
            tail += chunk;
            if (tail.length > MAX_OUTPUT_TAIL_CHARS) {
                tail = tail.slice(-MAX_OUTPUT_TAIL_CHARS);
            }
            if (typeof onChunk === 'function') {
                onChunk(chunk, stream);
            }
        };

        child.stdout?.on('data', (buf) => handleText(stdoutDecoder.write(buf), true, child.stdout));
        child.stderr?.on('data', (buf) => handleText(stderrDecoder.write(buf), false, child.stderr));

        const timer = timeoutMs > 0
            ? setTimeout(() => {
                timedOut = true;
                try {
                    child.kill('SIGTERM');
                } catch {
                    // ignore
                }
                setTimeout(() => {
                    try {
                        child.kill('SIGKILL');
                    } catch {
                        // ignore
                    }
                }, 3_000).unref?.();
            }, timeoutMs)
            : null;
        timer?.unref?.();

        child.once('error', (err) => {
            if (timer) clearTimeout(timer);
            if (!settled) {
                settled = true;
                reject(err);
            }
        });

        child.once('close', (code, signal) => {
            if (timer) clearTimeout(timer);
            handleText(stdoutDecoder.end(), true, null);
            handleText(stderrDecoder.end(), false, null);
            if (!settled) {
                settled = true;
                resolve({
                    exitCode: code ?? (timedOut ? 124 : 1),
                    signal: signal || null,
                    timedOut,
                    output: tail,
                    parsedMarkers: markerParser.finalize(),
                });
            }
        });

        if (input !== null && child.stdin) {
            child.stdin.end(input);
        }
    });
}

function defaultSyncRunner(cmd, args, opts = {}) {
    return execFileSync(cmd, args, {
        encoding: 'utf8',
        maxBuffer: 10 * 1024 * 1024,
        timeout: 120_000,
        ...opts,
        env: {
            ...process.env,
            ...(opts.env || {}),
            GIT_TERMINAL_PROMPT: '0',
        },
    });
}

const BOOTSTRAP_REMOTE_SCRIPT = `
set -euo pipefail
REMOTE_ROOT="$1"
PG_PORT="$2"

mkdir -p \\
  "\${REMOTE_ROOT}/repo.git" \\
  "\${REMOTE_ROOT}/worktrees" \\
  "\${REMOTE_ROOT}/tools/bun/bin" \\
  "\${REMOTE_ROOT}/bun-cache" \\
  "\${REMOTE_ROOT}/npm-cache" \\
  "\${REMOTE_ROOT}/home/.config" \\
  "\${REMOTE_ROOT}/tmp" \\
  "\${REMOTE_ROOT}/logs" \\
  "\${REMOTE_ROOT}/formal-kernel-cache"
chmod 700 "\${REMOTE_ROOT}/home" "\${REMOTE_ROOT}/tmp" "\${REMOTE_ROOT}/logs"

export HOME="\${REMOTE_ROOT}/home"
export XDG_CONFIG_HOME="\${REMOTE_ROOT}/home/.config"
export TMPDIR="\${REMOTE_ROOT}/tmp"
export GIT_CONFIG_GLOBAL=/dev/null

if [ ! -f "\${REMOTE_ROOT}/repo.git/HEAD" ]; then
  git init --bare "\${REMOTE_ROOT}/repo.git" >/dev/null
fi

ln -sf bun "\${REMOTE_ROOT}/tools/bun/bin/bunx"

if ! docker inspect roughin-local-ci-pg17 >/dev/null 2>&1; then
  docker run -d \\
    --name roughin-local-ci-pg17 \\
    --restart unless-stopped \\
    --shm-size=256m \\
    -p "127.0.0.1:\${PG_PORT}:5432" \\
    -e POSTGRES_DB=roughin \\
    -e POSTGRES_USER=roughin \\
    -e POSTGRES_PASSWORD=roughin_ci_password \\
    pgvector/pgvector:pg17 >/dev/null
else
  docker start roughin-local-ci-pg17 >/dev/null 2>&1 || true
fi

READY=0
for _ in $(seq 1 20); do
  if docker exec roughin-local-ci-pg17 pg_isready -U roughin -d roughin >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done

if [ "\${READY}" -ne 1 ]; then
  echo "roughin-local-ci-pg17 failed readiness check" >&2
  exit 1
fi

echo "BUN_VERSION=$("\${REMOTE_ROOT}/tools/bun/bin/bun" --version)"
`;

/**
 * Bootstrap remote clean-room CI workspace, Bun binary, formal-kernel cache, and pg17 container on `kruschdev`.
 */
export async function bootstrapRemoteCiWorker({
    remoteHost = envOr('JEAN_LOCAL_CI_HOST', 'kruschdev'),
    remoteRoot = envOr('JEAN_LOCAL_CI_REMOTE_ROOT', '/dev/shm/roughin-local-ci'),
    pgPort = envInt('JEAN_LOCAL_CI_PG_PORT', 15435),
    localBunBin = envOr('JEAN_LOCAL_CI_LOCAL_BUN', '/home/krusch/.bun/bin/bun'),
    localFormalDist = envOr(
        'JEAN_LOCAL_CI_FORMAL_DIST',
        path.join(HOMELAB_ROOT, 'projects', 'roughin-platform-stack', 'packages', 'pascal-formal-kernel', 'dist')
    ),
    syncRunner = defaultSyncRunner,
} = {}) {
    const cleanHost = assertValidSshHost(remoteHost);
    const cleanRoot = assertSafeRemoteDataPath(remoteRoot);
    const cleanPort = assertValidPgPort(pgPort);

    if (!fs.existsSync(localBunBin)) {
        throw new Error(`Local bun binary not found at ${localBunBin}`);
    }

    syncRunner('ssh', [...SSH_DEDICATED_OPTS, cleanHost, 'mkdir', '-p', `${cleanRoot}/tools/bun/bin`, `${cleanRoot}/formal-kernel-cache`]);
    syncRunner('scp', ['-q', ...SSH_DEDICATED_OPTS, localBunBin, `${cleanHost}:${cleanRoot}/tools/bun/bin/bun`]);
    syncRunner('ssh', [...SSH_DEDICATED_OPTS, cleanHost, 'chmod', '755', `${cleanRoot}/tools/bun/bin/bun`]);

    const formalArtifacts = ['pascal-formal-kernel', 'kernel-proof-manifest.json', 'axiom-audit.txt']
        .map((name) => path.join(localFormalDist, name))
        .filter((filePath) => fs.existsSync(filePath));
    if (formalArtifacts.length >= 2) {
        syncRunner('scp', ['-q', ...SSH_DEDICATED_OPTS, ...formalArtifacts, `${cleanHost}:${cleanRoot}/formal-kernel-cache/`]);
    }

    const out = syncRunner(
        'ssh',
        [...SSH_DEDICATED_OPTS, cleanHost, 'bash', '--noprofile', '--norc', '-s', '--', cleanRoot, String(cleanPort)],
        { input: BOOTSTRAP_REMOTE_SCRIPT }
    );
    const match = String(out).match(/BUN_VERSION=([^\r\n]+)/);

    return {
        ok: true,
        remoteHost: cleanHost,
        remoteRoot: cleanRoot,
        pgPort: cleanPort,
        bunVersion: match ? match[1].trim() : null,
        formalArtifactsCopied: formalArtifacts.length,
    };
}

const REMOTE_CLEAN_ROOM_SCRIPT = `
set -euo pipefail
REMOTE_ROOT="$1"
SHA="$2"
PG_PORT="$3"
STEP_TIMEOUT_SEC="\${4:-2100}"

mkdir -p "\${REMOTE_ROOT}/home/.config" "\${REMOTE_ROOT}/tmp" "\${REMOTE_ROOT}/worktrees"
export HOME="\${REMOTE_ROOT}/home"
export XDG_CONFIG_HOME="\${REMOTE_ROOT}/home/.config"
export TMPDIR="\${REMOTE_ROOT}/tmp"
export GIT_CONFIG_GLOBAL=/dev/null

# Host-wide lock keyed to the shared CI database so distinct remote roots cannot clobber roughin_ci
LOCK_FILE="/dev/shm/jean-local-ci-db-roughin_ci-\${PG_PORT}.lock"
exec 9>"\${LOCK_FILE}"
flock -E 75 -w 1800 9

RUN_ID="run-\${SHA:0:7}-$$"
WT_DIR="\${REMOTE_ROOT}/worktrees/\${RUN_ID}"
export JEAN_LOCAL_CI_RUN_ID="\${RUN_ID}"

cleanup() {
  local rc=$?
  unset JEAN_LOCAL_CI_RUN_ID || true
  if [ -d "\${WT_DIR}" ]; then
    node -e '
      const fs = require("node:fs");
      const target = "JEAN_LOCAL_CI_RUN_ID=" + process.argv[1];
      const sig = process.argv[2] || "SIGTERM";
      const selfPid = String(process.pid);
      const parentPid = String(process.ppid);
      let found = 0;
      for (const entry of fs.readdirSync("/proc")) {
        if (!/^\\d+$/.test(entry) || entry === selfPid || entry === parentPid) continue;
        try {
          const env = fs.readFileSync("/proc/" + entry + "/environ");
          if (env.includes(target)) {
            found += 1;
            try { process.kill(Number(entry), sig); } catch {}
          }
        } catch {}
      }
      process.stdout.write(String(found));
    ' "\${RUN_ID}" "SIGTERM" >/tmp/jean-ci-kill-"$$".cnt 2>/dev/null || true
    if [ "$(cat /tmp/jean-ci-kill-"$$".cnt 2>/dev/null || echo 0)" -gt 0 ]; then
      sleep 2
      node -e '
        const fs = require("node:fs");
        const target = "JEAN_LOCAL_CI_RUN_ID=" + process.argv[1];
        const selfPid = String(process.pid);
        const parentPid = String(process.ppid);
        for (const entry of fs.readdirSync("/proc")) {
          if (!/^\\d+$/.test(entry) || entry === selfPid || entry === parentPid) continue;
          try {
            const env = fs.readFileSync("/proc/" + entry + "/environ");
            if (env.includes(target)) {
              try { process.kill(Number(entry), "SIGKILL"); } catch {}
            }
          } catch {}
        }
      ' "\${RUN_ID}" >/dev/null 2>&1 || true
    fi
    rm -f /tmp/jean-ci-kill-"$$".cnt >/dev/null 2>&1 || true
    git --git-dir="\${REMOTE_ROOT}/repo.git" worktree remove --force "\${WT_DIR}" >/dev/null 2>&1 || true
    rm -rf "\${WT_DIR}" >/dev/null 2>&1 || true
  fi
  return "\${rc}"
}
trap cleanup EXIT INT TERM

docker start roughin-local-ci-pg17 >/dev/null 2>&1 || true
READY=0
for _ in $(seq 1 20); do
  if docker exec roughin-local-ci-pg17 pg_isready -U roughin -d roughin >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done
if [ "\${READY}" -ne 1 ]; then
  echo "::JEAN_CI_STEP_START::pg-init"
  echo "roughin-local-ci-pg17 unavailable" >&2
  echo "::JEAN_CI_STEP_FAIL::pg-init::1::0"
  exit 1
fi

docker exec roughin-local-ci-pg17 psql -U roughin -d postgres -v ON_ERROR_STOP=1 -c "DROP DATABASE IF EXISTS roughin_ci WITH (FORCE);" >/dev/null
docker exec roughin-local-ci-pg17 psql -U roughin -d postgres -v ON_ERROR_STOP=1 -c "CREATE DATABASE roughin_ci OWNER roughin;" >/dev/null
docker exec roughin-local-ci-pg17 psql -U roughin -d roughin_ci -v ON_ERROR_STOP=1 -c "CREATE EXTENSION IF NOT EXISTS vector;" >/dev/null

git --git-dir="\${REMOTE_ROOT}/repo.git" worktree add --detach "\${WT_DIR}" "\${SHA}" >/dev/null
cd "\${WT_DIR}"

export PATH="\${REMOTE_ROOT}/tools/bun/bin:/usr/local/bin:/usr/bin:/bin"
export HOME="\${REMOTE_ROOT}/home"
export TMPDIR="\${REMOTE_ROOT}/tmp"
export BUN_INSTALL="\${REMOTE_ROOT}/tools/bun"
export BUN_INSTALL_CACHE_DIR="\${REMOTE_ROOT}/bun-cache"
export NPM_CONFIG_CACHE="\${REMOTE_ROOT}/npm-cache"
export CI=true
export DB_HOST=127.0.0.1
export DB_PORT="\${PG_PORT}"
export DB_NAME=roughin_ci
export DB_USER=roughin
export DB_PASSWORD=roughin_ci_password

has_pkg_script() {
  node -e 'const fs=require("node:fs"); const p=JSON.parse(fs.readFileSync("package.json","utf8")); process.exit(p.scripts && Object.prototype.hasOwnProperty.call(p.scripts, process.argv[1]) ? 0 : 1);' "$1"
}

run_step() {
  local id="$1"
  shift
  echo "::JEAN_CI_STEP_START::\${id}"
  local t0 t1 elapsed rc=0
  t0=$(date +%s%3N)
  if timeout -k 10 "\${STEP_TIMEOUT_SEC}" "$@" 9>&-; then
    t1=$(date +%s%3N)
    elapsed=$((t1 - t0))
    echo "::JEAN_CI_STEP_OK::\${id}::\${elapsed}"
  else
    rc=$?
    t1=$(date +%s%3N)
    elapsed=$((t1 - t0))
    echo "::JEAN_CI_STEP_FAIL::\${id}::\${rc}::\${elapsed}"
    exit "\${rc}"
  fi
}

run_pkg_step() {
  local id="$1"
  local script_name="$2"
  if has_pkg_script "\${script_name}"; then
    run_step "\${id}" bun run "\${script_name}"
  else
    echo "::JEAN_CI_STEP_SKIP::\${id}"
  fi
}

run_step install bun install
run_pkg_step build-packages build:packages
run_pkg_step build-frontends build:frontends
run_pkg_step db-migrate db:migrate

if [ -f scripts/verify-zero-leaks.test.mjs ] || [ -f lib/scripts/verify-zero-leaks.js ]; then
  run_step zero-leaks bash --noprofile --norc -c 'set -euo pipefail; if [ -f scripts/verify-zero-leaks.test.mjs ]; then node --test scripts/verify-zero-leaks.test.mjs; fi; if [ -f lib/scripts/verify-zero-leaks.js ]; then node lib/scripts/verify-zero-leaks.js .; fi'
else
  echo "::JEAN_CI_STEP_SKIP::zero-leaks"
fi

if [ -f scripts/setup-formal-kernel.test.mjs ]; then
  run_step formal-installer-test node --test scripts/setup-formal-kernel.test.mjs
else
  echo "::JEAN_CI_STEP_SKIP::formal-installer-test"
fi

if [ -d packages/pascal-formal-kernel ] && [ -f "\${REMOTE_ROOT}/formal-kernel-cache/pascal-formal-kernel" ]; then
  mkdir -p packages/pascal-formal-kernel/dist
  cp -f "\${REMOTE_ROOT}/formal-kernel-cache/pascal-formal-kernel" packages/pascal-formal-kernel/dist/pascal-formal-kernel
  chmod 755 packages/pascal-formal-kernel/dist/pascal-formal-kernel
  if [ -f "\${REMOTE_ROOT}/formal-kernel-cache/kernel-proof-manifest.json" ]; then
    cp -f "\${REMOTE_ROOT}/formal-kernel-cache/kernel-proof-manifest.json" packages/pascal-formal-kernel/dist/kernel-proof-manifest.json
  fi
  if [ -f "\${REMOTE_ROOT}/formal-kernel-cache/axiom-audit.txt" ]; then
    cp -f "\${REMOTE_ROOT}/formal-kernel-cache/axiom-audit.txt" packages/pascal-formal-kernel/dist/axiom-audit.txt
  fi
fi

if has_pkg_script setup:formal-kernel; then
  run_step setup-formal-kernel env ROUGHIN_RELEASE_TAG=v0.1.0-foundation bun run setup:formal-kernel
else
  echo "::JEAN_CI_STEP_SKIP::setup-formal-kernel"
fi

if [ -d packages/pascal-formal-kernel ] && has_pkg_script test:formal; then
  run_step formal-kernel bash --noprofile --norc -c 'set -euo pipefail; bun run --cwd packages/pascal-formal-kernel check:proprietary && bun run --cwd packages/pascal-formal-kernel check:no-sorry && bun run --cwd packages/pascal-formal-kernel check:tables && bun run --cwd packages/pascal-formal-kernel check-types && bun run test:formal'
else
  echo "::JEAN_CI_STEP_SKIP::formal-kernel"
fi

run_pkg_step build-kernel test:build-kernel
run_pkg_step foundation test:foundation
run_pkg_step mep-kernel test:mep-kernel
run_pkg_step stairs test:stairs
run_pkg_step structural test:structural
run_pkg_step blueprints test:blueprints
run_pkg_step walls test:walls
run_pkg_step glazing test:glazing
run_pkg_step 4d-ontology test:4d-ontology
run_pkg_step folio test:folio
run_pkg_step roughin-network test:roughin-network
run_pkg_step roughin-suite test:roughin-suite
run_pkg_step apps-e2e test:apps
`;

function buildDefaultTargetUrl({ owner, repo, sha, prNumber }) {
    if (Number.isInteger(prNumber) && prNumber > 0) {
        return `https://github.com/${owner}/${repo}/pull/${prNumber}`;
    }
    return `https://github.com/${owner}/${repo}/commit/${sha}`;
}

function recordCiRun(stateDb, row) {
    stateDb.run(
        `
            INSERT INTO ci_runs (
                repo, head_sha, profile, required_gates_fingerprint, pr_number, ref_name, status_state,
                steps_passed, steps_total, failed_step, duration_ms, log_path, summary, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(repo, head_sha, profile) DO UPDATE SET
                required_gates_fingerprint = excluded.required_gates_fingerprint,
                pr_number = excluded.pr_number,
                ref_name = excluded.ref_name,
                status_state = excluded.status_state,
                steps_passed = excluded.steps_passed,
                steps_total = excluded.steps_total,
                failed_step = excluded.failed_step,
                duration_ms = excluded.duration_ms,
                log_path = excluded.log_path,
                summary = excluded.summary,
                completed_at = excluded.completed_at
        `,
        [
            row.repo,
            row.head_sha,
            row.profile,
            row.required_gates_fingerprint ?? '',
            row.pr_number ?? null,
            row.ref_name ?? null,
            row.status_state,
            row.steps_passed,
            row.steps_total,
            row.failed_step ?? null,
            row.duration_ms,
            row.log_path ?? null,
            row.summary,
            row.completed_at,
        ]
    );
}

function resolveSourceCheckoutForRepo(fullName, explicitSourceRepo, localRepoMap) {
    if (typeof explicitSourceRepo === 'string' && explicitSourceRepo.trim()) {
        return explicitSourceRepo.trim();
    }
    if (localRepoMap instanceof Map) {
        if (localRepoMap.has(fullName)) {
            return localRepoMap.get(fullName);
        }
        const lower = fullName.toLowerCase();
        for (const [key, val] of localRepoMap.entries()) {
            if (key.toLowerCase() === lower) {
                return val;
            }
        }
    }
    const envSource = envOr('JEAN_LOCAL_CI_SOURCE_REPO', '').trim();
    if (envSource && (!(localRepoMap instanceof Map) || localRepoMap.size === 0)) {
        return envSource;
    }
    if (fullName.toLowerCase() === 'rough-in/platform') {
        return path.join(HOMELAB_ROOT, 'projects', 'roughin-platform-stack');
    }
    throw new Error(`No local source checkout mapped for ${fullName}. Configure JEAN_PR_LOCAL_REPOS or pass sourceRepo.`);
}

/**
 * Push a commit SHA to `kruschdev`, run the 21-gate clean-room CI suite, and post status to GitHub.
 */
export async function runCleanRoomCiForCommit({
    repoSlug,
    sha,
    prNumber = null,
    refName = null,
    profile = 'full',
    requiredGates = undefined,
    force = false,
    postStatus = true,
    stateDb,
    authProvider,
    remoteHost = envOr('JEAN_LOCAL_CI_HOST', 'kruschdev'),
    remoteRoot = envOr('JEAN_LOCAL_CI_REMOTE_ROOT', '/dev/shm/roughin-local-ci'),
    sourceRepo = undefined,
    localRepoMap = parseLocalRepoMap(),
    pgPort = envInt('JEAN_LOCAL_CI_PG_PORT', 15435),
    timeoutMs = envInt('JEAN_LOCAL_CI_TIMEOUT_MS', 35 * 60 * 1000),
    logDir = envOr('JEAN_LOCAL_CI_LOG_DIR', path.join(HOMELAB_ROOT, 'scripts', 'logs', 'jean-local-ci')),
    fetchImpl = safeFetch,
    execRunner = defaultExecRunner,
    syncRunner = defaultSyncRunner,
    bootstrapWorker = bootstrapRemoteCiWorker,
}) {
    const { owner, repo, fullName } = parseRepoSlug(repoSlug);
    const resolvedSourceRepo = resolveSourceCheckoutForRepo(fullName, sourceRepo, localRepoMap);
    const cleanSha = assertValidCommitSha(sha);
    const cleanHost = assertValidSshHost(remoteHost);
    const cleanRoot = assertSafeRemoteDataPath(remoteRoot);
    const cleanPort = assertValidPgPort(pgPort);
    const cleanProfile = assertValidProfile(profile);
    const expectedGates = resolveRequiredGates(cleanProfile, requiredGates);
    const requiredGatesFingerprint = computeRequiredGatesFingerprint(expectedGates);
    const remoteTimeoutSec = Math.max(60, Math.ceil((Number(timeoutMs) || 2_100_000) / 1000));
    const parsedPr = prNumber !== null && prNumber !== undefined ? Number(prNumber) : null;
    if (parsedPr !== null && (!Number.isInteger(parsedPr) || parsedPr <= 0)) {
        throw new Error(`Invalid PR number: ${String(prNumber)}`);
    }

    if (!force && stateDb) {
        const cached = stateDb.queryOne(
            'SELECT * FROM ci_runs WHERE repo = ? AND head_sha = ? AND profile = ? AND required_gates_fingerprint = ?',
            [fullName, cleanSha, cleanProfile, requiredGatesFingerprint]
        );
        if (cached && COMPLETED_STATES.has(cached.status_state)) {
            return {
                ok: cached.status_state === 'success',
                tool: 'jean.local_ci',
                summary: `Cached ${cached.status_state} for ${fullName}@${cleanSha.slice(0, 7)}`,
                skipped: true,
                cached,
            };
        }
    }

    const targetUrl = buildDefaultTargetUrl({ owner, repo, sha: cleanSha, prNumber: parsedPr });
    let token = null;
    if (postStatus) {
        const resolved = await authProvider.resolveForRepo(fullName);
        token = resolved.token;
        await postLocalCiCommitStatus({
            owner,
            repo,
            sha: cleanSha,
            state: 'pending',
            description: `Running clean-room 21-gate CI on ${cleanHost} (40T Xeon)...`,
            targetUrl,
            token,
            fetchImpl,
        });
    }

    const startedAt = Date.now();
    const logPath = path.join(logDir, `${owner}__${repo}-${cleanSha.slice(0, 7)}.log`);

    try {
        fs.mkdirSync(logDir, { recursive: true });
        try {
            syncRunner('git', ['-C', resolvedSourceRepo, 'cat-file', '-e', `${cleanSha}^{commit}`], { stdio: 'ignore' });
        } catch {
            try {
                syncRunner('git', ['-C', resolvedSourceRepo, 'fetch', 'origin', cleanSha], { stdio: 'pipe' });
            } catch (fetchErr) {
                if (parsedPr) {
                    syncRunner('git', ['-C', resolvedSourceRepo, 'fetch', 'origin', `+refs/pull/${parsedPr}/head`], { stdio: 'pipe' });
                } else {
                    throw fetchErr;
                }
            }
        }

        const receivePackCmd = `env HOME=${cleanRoot}/home XDG_CONFIG_HOME=${cleanRoot}/home/.config GIT_CONFIG_GLOBAL=/dev/null git-receive-pack`;
        const pushArgs = [
            '-C',
            resolvedSourceRepo,
            'push',
            `--receive-pack=${receivePackCmd}`,
            '--force',
            `ssh://${cleanHost}${cleanRoot}/repo.git`,
            `${cleanSha}:refs/ci/${cleanSha}`,
        ];
        const pushEnv = { ...process.env, GIT_SSH_COMMAND: GIT_DEDICATED_SSH_CMD };
        try {
            syncRunner('git', pushArgs, { stdio: 'pipe', env: pushEnv });
        } catch (pushErr) {
            let needsBootstrap = false;
            try {
                syncRunner(
                    'ssh',
                    [...SSH_DEDICATED_OPTS, cleanHost, 'test', '-f', `${cleanRoot}/repo.git/HEAD`, '-a', '-x', `${cleanRoot}/tools/bun/bin/bun`],
                    { stdio: 'ignore' }
                );
            } catch {
                needsBootstrap = true;
            }
            if (!needsBootstrap) {
                throw pushErr;
            }
            await bootstrapWorker({
                remoteHost: cleanHost,
                remoteRoot: cleanRoot,
                pgPort: cleanPort,
                syncRunner,
            });
            syncRunner('git', pushArgs, { stdio: 'pipe', env: pushEnv });
        }

        const logStream = fs.createWriteStream(logPath, { flags: 'w', mode: 0o600 });
        let logStreamError = null;
        const pausedStreams = new Set();
        const resumeAllPaused = () => {
            for (const s of pausedStreams) {
                try {
                    if (!s.destroyed) s.resume();
                } catch {
                    // ignore
                }
            }
            pausedStreams.clear();
        };
        const onLogDrain = () => {
            resumeAllPaused();
        };
        const onLogError = (err) => {
            logStreamError = err;
            resumeAllPaused();
        };
        const onLogClose = () => {
            logStream.removeListener('drain', onLogDrain);
            resumeAllPaused();
        };
        logStream.on('drain', onLogDrain);
        logStream.on('error', onLogError);
        logStream.once('close', onLogClose);
        let sshResult;
        try {
            sshResult = await execRunner(
                'ssh',
                [...SSH_DEDICATED_OPTS, cleanHost, 'bash', '--noprofile', '--norc', '-s', '--', cleanRoot, cleanSha, String(cleanPort), String(remoteTimeoutSec)],
                {
                    timeoutMs,
                    input: REMOTE_CLEAN_ROOM_SCRIPT,
                    onChunk: (chunk, stream) => {
                        if (logStreamError || logStream.destroyed) return;
                        const ok = logStream.write(scrubSensitiveText(chunk));
                        if (!ok && stream && typeof stream.pause === 'function' && !stream.destroyed && !stream.readableEnded) {
                            if (!pausedStreams.has(stream)) {
                                pausedStreams.add(stream);
                                stream.pause();
                            }
                        }
                    },
                }
            );
        } finally {
            logStream.removeListener('drain', onLogDrain);
            resumeAllPaused();
            await new Promise((resolve) => {
                if (logStream.destroyed) {
                    resolve();
                    return;
                }
                const onDone = () => {
                    logStream.removeListener('error', onDone);
                    logStream.removeListener('finish', onDone);
                    resolve();
                };
                logStream.once('error', onDone);
                logStream.once('finish', onDone);
                try {
                    logStream.end();
                } catch (endErr) {
                    logStreamError = logStreamError || endErr;
                    onDone();
                }
            });
            logStream.removeListener('close', onLogClose);
            logStream.removeListener('error', onLogError);
        }
        if (logStreamError) {
            throw logStreamError;
        }

        const durationMs = Date.now() - startedAt;
        const parsed = sshResult.parsedMarkers || parseCiStepMarkers(sshResult.output);
        const missingRequiredGates = expectedGates
            ? expectedGates.filter((gateId) => parsed.stepTimings[gateId]?.status !== 'ok')
            : [];

        const isInfraError = Boolean(
            sshResult.timedOut ||
            sshResult.exitCode === 255 ||
            sshResult.exitCode === 75 ||
            ((sshResult.exitCode === 124 || sshResult.exitCode === 137) && !parsed.failedStep) ||
            (parsed.stepsTotal === 0 && !parsed.failedStep)
        );
        const coverageComplete = expectedGates
            ? missingRequiredGates.length === 0
            : (
                parsed.stepsPassed > 0 &&
                parsed.stepsStarted > 0 &&
                parsed.stepsPassed === parsed.stepsStarted &&
                parsed.stepsFailed === 0 &&
                parsed.stepsSkipped === 0 &&
                !parsed.unmatchedMarkers
            );
        const passed = !isInfraError && sshResult.exitCode === 0 && !parsed.failedStep && coverageComplete;
        const statusState = passed ? 'success' : (isInfraError ? 'error' : 'failure');
        const durationSec = (durationMs / 1000).toFixed(1);
        const missingDesc = missingRequiredGates.length > 0
            ? missingRequiredGates.slice(0, 3).join(', ')
            : parsed.stepsSkipped > 0
                ? `${parsed.stepsSkipped} skipped`
                : `${parsed.stepsStarted} started, ${parsed.stepsPassed} passed${parsed.unmatchedMarkers ? ', unmatched markers' : ''}`;
        const description = passed
            ? `Passed ${parsed.stepsPassed}/${parsed.stepsTotal} CI gates on ${cleanHost} in ${durationSec}s.`
            : sshResult.timedOut
                ? `Timed out after ${durationSec}s during clean-room CI on ${cleanHost}.`
                : isInfraError
                    ? `Local CI worker error (exit_${sshResult.exitCode}, ${parsed.stepsPassed}/${parsed.stepsTotal} steps, ${durationSec}s).`
                    : !parsed.failedStep && sshResult.exitCode === 0 && !coverageComplete
                        ? `Incomplete CI coverage: ${parsed.stepsPassed}/${parsed.stepsTotal} passed (missing: ${missingDesc}).`
                        : `Failed at gate "${parsed.failedStep || `exit_${sshResult.exitCode}`}" (${parsed.stepsPassed}/${parsed.stepsTotal} passed, ${durationSec}s).`;

        if (stateDb) {
            recordCiRun(stateDb, {
                repo: fullName,
                head_sha: cleanSha,
                profile: cleanProfile,
                required_gates_fingerprint: requiredGatesFingerprint,
                pr_number: parsedPr,
                ref_name: refName,
                status_state: statusState,
                steps_passed: parsed.stepsPassed,
                steps_total: parsed.stepsTotal,
                failed_step: parsed.failedStep,
                duration_ms: durationMs,
                log_path: logPath,
                summary: description,
                completed_at: Date.now(),
            });
        }

        if (postStatus && token) {
            await postLocalCiCommitStatus({
                owner,
                repo,
                sha: cleanSha,
                state: statusState,
                description,
                targetUrl,
                token,
                fetchImpl,
            });
        }

        const data = {
            repo: fullName,
            sha: cleanSha,
            profile: cleanProfile,
            requiredGatesFingerprint,
            prNumber: parsedPr,
            refName,
            statusState,
            durationMs,
            logPath,
            missingRequiredGates,
            ...parsed,
        };
        return passed
            ? okEnvelope('jean.local_ci', description, data)
            : errorEnvelope(
                  statusState === 'error' ? 'JEAN_LOCAL_CI_ERROR' : 'JEAN_LOCAL_CI_FAILED',
                  description,
                  data,
                  'jean.local_ci'
              );
    } catch (err) {
        const durationMs = Date.now() - startedAt;
        const safeMsg = scrubSensitiveText(err?.message || String(err));
        try {
            fs.appendFileSync(logPath, `\n[jean-local-ci] ERROR: ${safeMsg}\n`, { mode: 0o600 });
        } catch {
            // ignore
        }
        if (stateDb) {
            recordCiRun(stateDb, {
                repo: fullName,
                head_sha: cleanSha,
                profile: cleanProfile,
                required_gates_fingerprint: requiredGatesFingerprint,
                pr_number: parsedPr,
                ref_name: refName,
                status_state: 'error',
                steps_passed: 0,
                steps_total: 0,
                failed_step: 'runner_error',
                duration_ms: durationMs,
                log_path: logPath,
                summary: sliceUtf16Safe(safeMsg, 240),
                completed_at: Date.now(),
            });
        }
        if (postStatus && token) {
            await postLocalCiCommitStatus({
                owner,
                repo,
                sha: cleanSha,
                state: 'error',
                description: `Local CI runner error: ${safeMsg}`,
                targetUrl,
                token,
                fetchImpl,
            }).catch(() => {});
        }
        throw err;
    }
}

/**
 * Poll open candidates (`main` HEAD first, then updated open non-draft PRs) and run up to `maxPerSweep` commits.
 */
export async function sweepRepoLocalCi({
    repoSlug,
    profile = 'full',
    requiredGates = undefined,
    maxPerSweep = envInt('JEAN_LOCAL_CI_MAX_PER_SWEEP', 1),
    infraErrorCooldownMs = envInt('JEAN_LOCAL_CI_INFRA_ERROR_COOLDOWN_MS', DEFAULT_INFRA_ERROR_COOLDOWN_MS),
    force = false,
    postStatus = true,
    stateDb,
    authProvider,
    fetchImpl = safeFetch,
    runCommit = runCleanRoomCiForCommit,
    ...workerOptions
}) {
    const { owner, repo, fullName } = parseRepoSlug(repoSlug);
    const cleanProfile = assertValidProfile(profile);
    const expectedGates = resolveRequiredGates(cleanProfile, requiredGates);
    const requiredGatesFingerprint = computeRequiredGatesFingerprint(expectedGates);
    const { token } = await authProvider.resolveForRepo(fullName);

    const [branchRes, pullsFirstPageRes] = await Promise.all([
        githubGetJsonWithEtag({
            url: `${GITHUB_API_BASE}/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/branches/main`,
            cacheKey: `${fullName}:branch:main`,
            stateDb,
            token,
            fetchImpl,
        }),
        githubGetJsonWithEtag({
            url: `${GITHUB_API_BASE}/repos/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/pulls?state=open&sort=updated&direction=desc&per_page=20`,
            cacheKey: `${fullName}:pulls:open`,
            stateDb,
            token,
            fetchImpl,
        }),
    ]);

    const openPulls = Array.isArray(pullsFirstPageRes.data) ? [...pullsFirstPageRes.data] : [];
    const nextPullsUrl = parseNextLinkHeader(pullsFirstPageRes.headers?.get?.('link'));
    if (nextPullsUrl && stateDb) {
        // Multi-page PR list: drop ETag cache so older pages stay visible when page 1 is unchanged
        stateDb.run('DELETE FROM http_etags WHERE cache_key = ?', [`${fullName}:pulls:open`]);
    }
    let pageUrl = nextPullsUrl;
    let pageCount = 1;
    const limit = Math.max(1, Number(maxPerSweep) || 1);

    const cooldownMs = Math.max(
        0,
        Number.isFinite(Number(infraErrorCooldownMs)) ? Number(infraErrorCooldownMs) : DEFAULT_INFRA_ERROR_COOLDOWN_MS
    );
    const sweepNow = Date.now();
    const isPendingCandidate = (sha) => {
        if (force || !stateDb) return true;
        const existing = stateDb.queryOne(
            'SELECT status_state, completed_at FROM ci_runs WHERE repo = ? AND head_sha = ? AND profile = ? AND required_gates_fingerprint = ?',
            [fullName, sha, cleanProfile, requiredGatesFingerprint]
        );
        if (!existing) return true;
        if (COMPLETED_STATES.has(existing.status_state)) return false;
        if (existing.status_state === 'error' && cooldownMs > 0) {
            const completedAt = Number(existing.completed_at);
            if (Number.isFinite(completedAt) && (sweepNow - completedAt) >= 0 && (sweepNow - completedAt) < cooldownMs) {
                return false;
            }
        }
        return true;
    };

    const collectCandidates = (pullsArray) => {
        const out = [];
        const seen = new Set();
        const mainSha = branchRes.data?.commit?.sha;
        if (typeof mainSha === 'string' && HEX_SHA_RE.test(mainSha)) {
            seen.add(mainSha.toLowerCase());
            out.push({
                sha: mainSha.toLowerCase(),
                prNumber: null,
                refName: 'main',
            });
        }
        for (const pr of pullsArray) {
            if (pr?.draft) continue;
            const sha = pr?.head?.sha;
            if (typeof sha !== 'string' || !HEX_SHA_RE.test(sha)) continue;
            const cleanSha = sha.toLowerCase();
            if (seen.has(cleanSha)) continue;
            seen.add(cleanSha);
            out.push({
                sha: cleanSha,
                prNumber: pr.number,
                refName: pr.head?.ref || `pr-${pr.number}`,
            });
        }
        return out;
    };

    let candidates = collectCandidates(openPulls);
    let pending = candidates.filter((c) => isPendingCandidate(c.sha));

    let paginationError = null;
    while (pageUrl && pageCount < MAX_PULL_PAGES && pending.length < limit) {
        let nextRes;
        try {
            nextRes = await unwrapSafeFetch(fetchImpl, pageUrl, {
                method: 'GET',
                headers: buildGitHubHeaders(token),
            });
        } catch (err) {
            paginationError = `Pagination fetch failed on page ${pageCount + 1}: ${scrubSensitiveText(err?.message || err)}`;
            break;
        }
        if (!nextRes.ok) {
            const errBody = await readTextWithTimeout(nextRes, 5_000).catch(() => '');
            paginationError = `Pagination HTTP ${nextRes.status} on page ${pageCount + 1}${errBody ? `: ${scrubSensitiveText(errBody).slice(0, 200)}` : ''}`;
            break;
        }
        let morePulls;
        try {
            morePulls = await readJsonWithTimeout(nextRes, 10_000);
        } catch (err) {
            paginationError = `Pagination JSON parse failed on page ${pageCount + 1}: ${scrubSensitiveText(err?.message || err)}`;
            break;
        }
        if (!Array.isArray(morePulls)) {
            paginationError = `Pagination malformed payload on page ${pageCount + 1}: expected array`;
            break;
        }
        if (morePulls.length === 0) break;
        openPulls.push(...morePulls);
        candidates = collectCandidates(openPulls);
        pending = candidates.filter((c) => isPendingCandidate(c.sha));
        pageUrl = parseNextLinkHeader(nextRes.headers?.get?.('link'));
        pageCount += 1;
    }

    if (paginationError) {
        const sweepSummary = `Sweep pagination error for ${fullName}: ${paginationError}`;
        const sweepData = {
            repo: fullName,
            candidatesCount: candidates.length,
            pendingCount: pending.length,
            actionsCount: 0,
            failedCount: 1,
            paginationError,
            results: [],
        };
        return errorEnvelope('JEAN_LOCAL_CI_SWEEP_FAILED', sweepSummary, sweepData, 'jean.local_ci_sweep');
    }

    const results = [];
    for (const candidate of pending.slice(0, limit)) {
        const res = await runCommit({
            repoSlug: fullName,
            sha: candidate.sha,
            prNumber: candidate.prNumber,
            refName: candidate.refName,
            profile: cleanProfile,
            ...(requiredGates !== undefined ? { requiredGates } : {}),
            force,
            postStatus,
            stateDb,
            authProvider,
            fetchImpl,
            ...workerOptions,
        });
        results.push(res);
    }

    const failedResults = results.filter((r) => r?.ok !== true);
    const sweepSummary = `Evaluated ${candidates.length} candidate(s), queued ${pending.length}, executed ${results.length} for ${fullName}`;
    const sweepData = {
        repo: fullName,
        candidatesCount: candidates.length,
        pendingCount: pending.length,
        actionsCount: results.length,
        failedCount: failedResults.length,
        results,
    };
    return failedResults.length === 0
        ? okEnvelope('jean.local_ci_sweep', sweepSummary, sweepData)
        : errorEnvelope(
              'JEAN_LOCAL_CI_SWEEP_FAILED',
              `${sweepSummary} (${failedResults.length} failed)`,
              sweepData,
              'jean.local_ci_sweep'
          );
}

export function listRecentLocalCiRuns(stateDb, limit = 20) {
    const safeLimit = Math.min(200, Math.max(1, Math.trunc(Number(limit) || 20)));
    return stateDb.query(
        'SELECT repo, head_sha, profile, pr_number, ref_name, status_state, steps_passed, steps_total, failed_step, duration_ms, log_path, summary, completed_at FROM ci_runs ORDER BY completed_at DESC LIMIT ?',
        [safeLimit]
    );
}

export function parseLocalCiCliArgs(argv = process.argv.slice(2)) {
    const { values } = parseArgs({
        args: argv,
        options: {
            repo: { type: 'string' },
            sha: { type: 'string' },
            pr: { type: 'string' },
            ref: { type: 'string' },
            profile: { type: 'string', default: 'full' },
            'remote-root': { type: 'string' },
            bootstrap: { type: 'boolean', default: false },
            sweep: { type: 'boolean', default: false },
            daemon: { type: 'boolean', default: false },
            status: { type: 'boolean', default: false },
            force: { type: 'boolean', default: false },
            'no-status': { type: 'boolean', default: false },
            interval: { type: 'string' },
        },
        strict: true,
    });
    return values;
}

async function runCli() {
    const values = parseLocalCiCliArgs();

    const remoteRootOverride = typeof values['remote-root'] === 'string' && values['remote-root'].trim()
        ? { remoteRoot: values['remote-root'].trim() }
        : {};

    if (values.bootstrap) {
        const res = await bootstrapRemoteCiWorker(remoteRootOverride);
        console.log(JSON.stringify(okEnvelope('jean.local_ci_bootstrap', `Bootstrapped ${res.remoteHost} (${res.remoteRoot})`, res), null, 2));
        return;
    }

    const stateDb = openLocalCiStateDb();
    try {
        if (values.status) {
            const rows = listRecentLocalCiRuns(stateDb);
            console.log(JSON.stringify(okEnvelope('jean.local_ci_status', `${rows.length} recent CI run(s)`, { runs: rows }), null, 2));
            return;
        }

        const reposRaw = typeof values.repo === 'string' ? values.repo : envOr('JEAN_LOCAL_CI_REPOS', 'Rough-In/Platform');
        const repos = reposRaw.split(',').map((s) => s.trim()).filter(Boolean);
        if (repos.length === 0) {
            console.error('Specify --repo <owner/repo> or set JEAN_LOCAL_CI_REPOS="owner/repo"');
            process.exit(1);
        }

        const authProvider = createGitHubAuthProvider();
        const postStatus = !values['no-status'];
        const force = Boolean(values.force);

        if (values.sha) {
            const out = await runCleanRoomCiForCommit({
                repoSlug: repos[0],
                sha: values.sha,
                prNumber: values.pr !== undefined ? Number(values.pr) : null,
                refName: values.ref || null,
                profile: values.profile,
                force,
                postStatus,
                stateDb,
                authProvider,
                ...remoteRootOverride,
            });
            console.log(JSON.stringify(out, null, 2));
            if (!out.ok) process.exit(1);
            return;
        }

        if (values.sweep || !values.daemon) {
            const sweepResults = [];
            for (const slug of repos) {
                sweepResults.push(
                    await sweepRepoLocalCi({
                        repoSlug: slug,
                        profile: values.profile,
                        force,
                        postStatus,
                        stateDb,
                        authProvider,
                        ...remoteRootOverride,
                    })
                );
            }
            const allOk = sweepResults.every((r) => r?.ok === true);
            const sweepEnvelope = allOk
                ? okEnvelope('jean.local_ci_sweep', `Swept ${repos.length} repo(s)`, { repos: sweepResults })
                : errorEnvelope(
                      'JEAN_LOCAL_CI_SWEEP_FAILED',
                      `Swept ${repos.length} repo(s) with failures`,
                      { repos: sweepResults },
                      'jean.local_ci_sweep'
                  );
            console.log(JSON.stringify(sweepEnvelope, null, 2));
            if (!allOk) process.exitCode = 1;
            return;
        }

        const lockFile = envOr('JEAN_LOCAL_CI_LOCK_FILE', path.join(PROJECT_ROOT, 'data', 'local-ci.lock'));
        const pollSeconds = resolvePollSeconds(values.interval, envInt('JEAN_LOCAL_CI_POLL_SECONDS', 60));

        await withSingleInstanceLock(lockFile, async () => {
            const signals = attachDaemonSignals();
            console.log(
                `[jean-local-ci] Daemon watching ${repos.join(', ')} every ${pollSeconds}s (host=${envOr('JEAN_LOCAL_CI_HOST', 'kruschdev')}, postStatus=${postStatus})`
            );

            while (!signals.signal.aborted) {
                for (const slug of repos) {
                    if (signals.signal.aborted) break;
                    try {
                        const res = await sweepRepoLocalCi({
                            repoSlug: slug,
                            profile: values.profile,
                            force: false,
                            postStatus,
                            stateDb,
                            authProvider,
                            ...remoteRootOverride,
                        });
                        if (res?.ok !== true) {
                            console.error(
                                `[jean-local-ci] Sweep failed for ${slug}: ${scrubSensitiveText(res?.summary || res?.error?.message || 'unknown error')}`
                            );
                        } else if (res.data?.actionsCount > 0) {
                            console.log(`[jean-local-ci] ${res.summary}`);
                        }
                    } catch (err) {
                        console.error(`[jean-local-ci] Sweep error for ${slug}: ${scrubSensitiveText(err?.message || err)}`);
                    }
                }

                await new Promise((resolve) => {
                    if (signals.signal.aborted) {
                        resolve();
                        return;
                    }
                    const onAbort = () => {
                        clearTimeout(timer);
                        resolve();
                    };
                    const timer = setTimeout(() => {
                        signals.signal.removeEventListener('abort', onAbort);
                        resolve();
                    }, pollSeconds * 1000);
                    signals.signal.addEventListener('abort', onAbort, { once: true });
                });
            }
        });
    } finally {
        stateDb.close();
    }
}

if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
    runCli().catch((err) => {
        console.error(`[jean-local-ci] Fatal: ${scrubSensitiveText(err?.message || err)}`);
        process.exit(1);
    });
}
