import path from 'node:path';

const MAX_WINDOW = 28_000;
const MAX_SOURCE = 256_000;
const MAX_READS = 24;
const sourceName = /(?:^\.github\/workflows\/[^/]+\.ya?ml$|(?:^|\/)package\.json$|\.(?:[cm]?[jt]sx?|py|go|rs|lean|java|rb|sh|sql|vue|svelte|html|css)|(?:^|\/)Dockerfile)$/i;
export const declaration = /^(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function|class|def|fn|func|const|let|theorem)\s+([\w$]+)/;

export function findEnclosingSymbol(lines, lineNumber) {
    if (!Array.isArray(lines) || !Number.isInteger(lineNumber) || lineNumber < 1) return null;
    const slice = lines.slice(0, lineNumber).reverse();
    for (const row of slice) {
        const match = row.match(declaration);
        if (match?.[1]) return match[1];
    }
    return null;
}

function allowed(file) {
    return file.length < 400 && sourceName.test(file) && file.replace(/^\.github\/workflows\//, '').split('/').every(
        part => part && !part.startsWith('.') && !/[\\\x00-\x1f]/.test(part)
    );
}

// Annotate additions with the new-side line number. A context line, removal or
// filename mentioned in a comment can never become a blocker location.
function indexFiles(diff, unquote) {
    const files = [];
    for (const block of diff.split(/^(?=diff --git )/m)) {
        const match = block.match(/^\+\+\+ (.+)$/m);
        const file = match ? unquote(match[1]) : '';
        const added = new Map();
        const hunkLines = new Set();
        const hunkRanges = [];
        let line = 0;
        let hunkStart = 0;
        let hunkEnd = 0;
        const flushHunk = () => {
            if (hunkStart > 0 && hunkEnd >= hunkStart) {
                hunkRanges.push({ start: hunkStart, end: hunkEnd });
            }
            hunkStart = 0;
            hunkEnd = 0;
        };
        const rows = block.split(/\r?\n/).map(raw => {
            const hunk = raw.match(/^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@/);
            if (hunk) {
                flushHunk();
                line = Number(hunk[1]);
            } else if (line && raw.startsWith(' ')) {
                if (!hunkStart) hunkStart = line;
                hunkEnd = line;
                hunkLines.add(line);
                line++;
            } else if (line && raw.startsWith('+')) {
                if (!hunkStart) hunkStart = line;
                hunkEnd = line;
                hunkLines.add(line);
                added.set(line, raw.slice(1));
                return '+' + line++ + ' ' + raw.slice(1);
            }
            return raw;
        });
        flushHunk();
        files.push({ file, added, hunkLines, hunkRanges, rows });
    }
    return files;
}

// Keep whole files together when possible. Split large files at a hunk or
// declaration boundary, falling back to a line boundary for very long bodies.
function splitFile({ file, rows }) {
    const header = 'File ' + file + '\n';
    const full = header + rows.join('\n') + '\n';
    if (full.length <= MAX_WINDOW) return [full];
    const parts = [];
    let current = '';
    for (const row of rows) {
        if (current && (current.length + header.length + row.length + 1 > MAX_WINDOW ||
            (current.length > MAX_WINDOW / 2 && (/^@@ /.test(row) || /^\+\d+ (?:export |function |class |def )/.test(row))))) {
            parts.push(header + current);
            current = '';
        }
        current += row + '\n';
    }
    if (current) parts.push(header + current);
    return parts;
}

/** Plan bounded, file-diverse primary passes while retaining an index of the entire diff. */
export function planReview(diff, unquote, maxWindows) {
    const files = indexFiles(diff, unquote);
    const windows = [];
    // Interleave top-level directories so a large package cannot monopolize the budget.
    const rank = new Map();
    const ordered = files.map(entry => {
        const root = entry.file.split('/')[0];
        const order = rank.get(root) || 0;
        rank.set(root, order + 1);
        return { ...entry, parts: splitFile(entry), order };
    });
    // Review build and CI entry points before larger application changes.
    function priority(file) {
        if (!sourceName.test(file)) return 2;
        if (file.startsWith('.github/workflows/') || file.endsWith('.sh')) return 0;
        if (/^(?:Dockerfile|package\.json|(?:build|setup|install|release)[-.].+)$/i.test(path.posix.basename(file))) return 0;
        return 1;
    }
    ordered.sort((a, b) => priority(a.file) - priority(b.file) || a.order - b.order);
    const skipped = new Set();
    let omitted = 0;
    const rounds = ordered.reduce((n, entry) => Math.max(n, entry.parts.length), 0);
    for (let i = 0; i < rounds; i++) {
        for (const { file, parts } of ordered) {
            const text = parts[i];
            if (!text) continue;
            if (text.length > MAX_WINDOW) { omitted++; skipped.add(file); continue; }
            let batch = windows.find(w => w.text.length + text.length <= MAX_WINDOW);
            if (!batch && windows.length < maxWindows) {
                batch = { text: '', files: new Map() };
                windows.push(batch);
            }
            if (!batch) { omitted++; skipped.add(file); continue; }
            batch.files.set(file, (batch.files.get(file) || '') + text);
            batch.text += text;
        }
    }
    return { windows, files, omitted, skipped: [...skipped] };
}

// A direct download-to-shell pipeline merits verification even outside the model
// budget. This is only a candidate. The referee must establish reachability.
export function installerCandidates(plan) {
    const candidates = [];
    for (const { file, added } of plan.files) {
        if (!allowed(file) || !(/\.sh$/i.test(file) || file.startsWith('.github/workflows/'))) continue;
        for (const [line, addition] of added) {
            const command = addition.trim().replace(/^(?:-\s+)?run:\s+/, '');
            if (!/^curl\s+(?:-[a-zA-Z]+\s+)*https?:\/\/[^\s|'"\x60]+\s*\|\s*(?:ba)?sh(?:\s|$)/.test(command)) continue;
            candidates.push({ addition, finding: {
                severity: 'WARNING', file, line, rule: 'UNVERIFIED-INSTALLER',
                trigger: 'Run the changed script or CI step on a host that reaches this pipeline.',
                description: 'Check whether this command executes a remote download without verifying it first.',
            } });
        }
    }
    return candidates;
}

/** Match a candidate only to an addition actually shown in this primary pass. */
export function changedLine(plan, batch, finding) {
    const { file, line } = finding;
    if (!batch.files.has(file) || !Number.isSafeInteger(line) || line < 1 || !allowed(file)) return null;
    const source = plan.files.find(entry => entry.file === file)?.added.get(line);
    if (!source?.trim() || !batch.files.get(file).includes('\n+' + line + ' ' + source + '\n')) return null;
    return source;
}

function imports(file, source) {
    const result = [];
    for (const match of source.matchAll(/(?:from\s*|(?:import|require)\s*\(\s*|import\s+)['"](\.{1,2}\/[^'"\n]+)['"]/g)) {
        const target = path.posix.join(path.posix.dirname(file), match[1]);
        if (allowed(target) && !result.includes(target)) result.push(target);
        if (result.length === 16) break;
    }
    return result;
}

// Prefer a complete enclosing declaration. Never present a clipped function as whole.
function excerpt(lines, index, limit) {
    const full = lines.join('\n');
    if (full.length <= limit) return { start: 0, text: full, partial: false };
    let start = index;
    let end = index + 1;
    while (start && !declaration.test(lines[start])) start--;
    while (end < lines.length && !declaration.test(lines[end])) end++;
    const block = lines.slice(start, end).join('\n');
    if (block.length <= limit && declaration.test(lines[start])) return { start, text: block, partial: false };
    start = index;
    end = index + 1;
    let used = lines[index].length;
    while (start || end < lines.length) {
        used += (lines[start - 1]?.length ?? 0) + (lines[end]?.length ?? 0) + 2;
        if (used > limit) break;
        if (start) start--;
        if (end < lines.length) end++;
    }
    return { start, text: lines.slice(start, end).join('\n'), partial: true };
}

/** Retrieve only source at this PR's head, never a model-supplied URL or workspace path. */
export function createEvidenceReader(plan, readSource) {
    const cache = new Map();
    const metaMap = new Map();
    async function read(file, required = false) {
        if (!allowed(file)) return null;
        if (!cache.has(file)) {
            if (!required && cache.size >= MAX_READS) return null;
            const raw = await readSource(file);
            cache.set(file, typeof raw === 'string' && raw.length <= MAX_SOURCE && !raw.includes('\0')
                ? raw.split(/\r?\n/) : null);
        }
        return cache.get(file);
    }

    async function evidence(finding, addition) {
        const { file, line } = finding;
        const lines = await read(file, true);
        if (lines?.[line - 1] !== addition) return null;
        const target = excerpt(lines, line - 1, 18_000);
        if (target.text.length > 18_000) return null;
        const docker = path.posix.basename(file) === 'Dockerfile';
        const name = docker ? 'staticDir' : findEnclosingSymbol(lines, line);
        const sources = [{ file, ...target }];
        const seen = new Set([file]);
        let remaining = MAX_WINDOW - target.text.length;
        const queue = [];
        // Reverse links from the full diff include callers omitted from primary batches.
        for (const entry of plan.files) {
            if (entry.file === file || !allowed(entry.file)) continue;
            const code = entry.rows.filter(row => !row.startsWith('-')).join('\n');
            const sibling = docker && ['server.js', 'package.json', 'public/index.html'].includes(
                path.posix.relative(path.posix.dirname(file), entry.file)
            );
            if (sibling || imports(entry.file, code).includes(file) || (name && code.includes(name + '('))) {
                queue.push({ file: entry.file, depth: 0 });
            }
        }
        for (const dependency of imports(file, lines.join('\n'))) queue.push({ file: dependency, depth: 1 });
        for (const item of queue) {
            if (remaining < 600 || seen.has(item.file)) continue;
            seen.add(item.file);
            const other = await read(item.file);
            if (!other) continue;
            const index = name ? other.findLastIndex(row => row.includes(name)) : -1;
            if (index < 0 && item.depth > 0) continue;
            const section = excerpt(other, Math.max(0, index), Math.min(remaining, item.file.endsWith('.html') ? 1500 : 9_000));
            if (section.text.length > remaining) continue;
            sources.push({ file: item.file, ...section });
            remaining -= section.text.length;
            if (item.depth < 2 && (index >= 0 || docker)) {
                for (const dep of imports(item.file, other.join('\n'))) queue.push({ file: dep, depth: item.depth + 1 });
            }
        }
        metaMap.set(`${file}:${line}`, {
            symbol: name || null,
            relatedFiles: sources.slice(1).map((s) => s.file),
            enclosingStartLine: target.start + 1,
        });
        return sources.map(({ file: source, start, text, partial }) =>
            'Source ' + source + ' from line ' + (start + 1) + (partial ? ' (partial)' : '') + '\n' + text
        ).join('\n\n');
    }

    evidence.getMeta = (file, line) => metaMap.get(`${file}:${line}`) ?? null;
    evidence.getSourceLines = (file) => cache.get(file) ?? null;
    return evidence;
}
