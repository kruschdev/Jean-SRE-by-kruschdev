// Read only small, contiguous parts of the diff. Never execute expressions
// supplied by the repository or the model. Leave unknown syntax to the reviewer.
function rowAt(added, line) {
    const row = added?.get(line);
    return row?.length <= 512 ? row : undefined;
}

// Recognize a whole assignment, not a clamp embedded in a larger expression.
function numericBound(statement, description) {
    const assignment = statement.match(/^const (\w+) = Math\.(min|max)\((-?\d+(?:\.\d+)?), (.+)\);$/);
    if (!assignment) return;
    const [, name, fn, literal, argument] = assignment;
    if (!/^(?:\w+|Math\.(?:ceil|floor|round)\(\w+\s*\/\s*\w+\))$/.test(argument)) return;
    const bound = Number(literal);
    if (!Number.isFinite(bound)) return;
    const claim = description.match(/^(\w+) (can be negative|can be zero|can exceed (-?\d+(?:\.\d+)?))\.?$/);
    if (claim?.[1] !== name) return;
    if (fn === 'max' && ((claim[2] === 'can be negative' && bound >= 0) ||
        (claim[2] === 'can be zero' && bound > 0))) {
        return `Math.max sets a lower bound of ${literal} on ${name}.`;
    }
    if (fn === 'min' && claim[3] !== undefined && bound <= Number(claim[3])) {
        return `Math.min sets an upper bound of ${literal} on ${name}.`;
    }
}

// Require the enclosing loop to establish a positive span. Stop at a missing
// line or a possible mutation instead of reasoning across an unknown hunk.
function orderedSpan(added, line, start, end, overlap) {
    for (let offset = 2; offset <= 10; offset++) {
        const row = rowAt(added, line - offset)?.trim();
        if (row === undefined) return false;
        if (!row || row.startsWith('//')) continue;
        const loop = row.replace(/\s/g, '').match(/^while\((\w+)<(\w+)(?:-([\d.e+-]+))?\)\{$/);
        if (loop) return loop[1] === start && loop[2] === end && Number(loop[3] ?? 0) >= 0;
        const declaration = row.match(/^(?:const|let) (\w+)\s*=\s*/);
        if (declaration && [start, end, overlap].includes(declaration[1])) return false;
        if (!declaration && !/^\w+\s*[<>]=?/.test(row)) return false;
        const expression = row.slice(declaration?.[0].length ?? 0);
        if (/[{}]|\+\+|--|(?<![<>!=])=(?!=)/.test(expression)) return false;
    }
    return false;
}

// Match the identifiers in the assignment and both guards. An overlap need
// not be positive in general, but 0 < remainder < overlap * k proves it here.
function midpoint(added, line, statement, description) {
    const formula = statement.replace(/\s/g, '').match(
        /^(\w+)=Math\.min\((\w+),\((\w+)\+\2\+(\w+)\)(?:\*0\.5|\/2)\);?$/);
    if (!formula) return;
    const [, next, end, start, overlap] = formula;
    if (new Set([next, end, start, overlap]).size !== 4) return;
    // "below start + overlap" is a different claim. Positive length alone
    // says nothing about whether there is enough overlap.
    const claim = description.match(/\b(?:below|less than|smaller than) (\w+)(?=[,;.]| when |$)/);
    if (claim?.[1] !== start) return;
    const prefix = description.slice(0, claim.index).trimEnd();
    if (!/\bmidpoint (?:is|falls|can be)$/i.test(prefix) &&
        !((prefix.startsWith(next + ' ') || prefix.includes(' ' + next + ' ')) &&
            /\b(?:is|falls|can be)$/.test(prefix) && /\b(?:negative|inverted)\b/i.test(description))) return;
    const guard = rowAt(added, line - 1)?.replace(/\s/g, '').match(
        /^if\((\w+)-(\w+)>([\d.e+-]+)&&\1-\2<(\w+)\*([\d.e+-]+)\)\{$/);
    if (!guard || guard[1] !== end || guard[2] !== next || guard[4] !== overlap ||
        !(Number(guard[3]) >= 0) || !Number.isFinite(Number(guard[5])) || !(Number(guard[5]) > 0)) return;
    if (!orderedSpan(added, line, start, end, overlap)) return;
    return `With d = ${end} - ${start} > 0, the guard requires ${overlap} > 0. ` +
        `The new length is min(d, (d + ${overlap}) / 2), which is positive.`;
}

function claimsMissingPair(description, first, second) {
    const words = description.toLowerCase().replaceAll('-', ' ');
    const later = second.replaceAll('-', ' ');
    const earlier = first.replaceAll('-', ' ');
    const omitted = earlier.replace(/^[^ ]+ /, prefix => later.startsWith(prefix) ? '' : prefix);
    const tail = words.split(`${later} is emitted `)[1];
    const missing = tail?.match(/^(?:with no|without(?: a)?) (.+)/)?.[1];
    return missing && [omitted, earlier].some(role =>
        missing === role || missing.startsWith(role + ' ') || missing.startsWith(role + '.'));
}

// Only accept two consecutive pushes into the same collection. The first must
// be unconditional. A conditional second push may be skipped, never vice versa.
function pairedEmissions(added, line, statement, description) {
    if (!/^if\s*\(\w+\s*<\s*\d+(?:\.\d+)?\)\s*continue;$/.test(statement)) return;
    if (!description.includes(' is emitted ')) return;
    const indent = added.get(line).search(/\S/);
    let receiver;
    const roles = [];
    let inPush = false;
    for (let offset = 1; offset <= 48; offset++) {
        const row = rowAt(added, line + offset);
        if (row === undefined) return;
        const text = row.trim();
        if (!text || text.startsWith('//')) continue;
        if (row.search(/\S/) < indent) return;
        if (inPush) {
            if (text === '});') {
                if (roles.length !== 1) return;
                inPush = false;
                continue;
            }
            const role = text.match(/^role: ['"]([\w-]+)['"],$/)?.[1];
            if (role) roles.push(role);
            if (roles.length === 2) break;
            if (!text.endsWith(',') || text.startsWith('...')) return;
            continue;
        }
        const push = text.match(/^(\w+)\.push\(\{$/);
        if (push) {
            if (receiver ? push[1] !== receiver : row.search(/\S/) !== indent) return;
            receiver = push[1];
            inPush = true;
            continue;
        }
        if (receiver && text.includes(receiver)) return;
        if (/^const \w+ = [^;]+;$/.test(text)) continue;
        if (!receiver || !/^(?:if \(.+\) \{|const \w+ = \w+|\? \w+|: [^;]+;)$/.test(text)) return;
    }
    if (roles.length !== 2 || !claimsMissingPair(description, ...roles)) return;
    return `The threshold skips both ${roles[0]} and ${roles[1]} in this iteration. Check whether skipping both is intended.`;
}

// This bound concerns the solver's effective stock, not the supplier's nominal
// stock size. Require the minimum ratio, the helper and its use in this diff.
function stockRatio(added, line) {
    let ratio;
    let helper = false;
    for (let i = Math.max(1, line - 1024); i < line; i++) {
        const row = rowAt(added, i)?.trim();
        if (row === undefined) return;
        const constant = row.match(/^const MIN_STOCK_TO_LAP_RATIO = (\d+(?:\.\d+)?);$/);
        if (constant) ratio = Number(constant[1]);
        if (row === 'const stockForLap = (lapM: number): number => Math.max(stockLenM, lapM * MIN_STOCK_TO_LAP_RATIO);') {
            helper = true;
        }
        if (row === 'const footingStockM = stockForLap(lapM);' && helper && Number.isFinite(ratio)) return ratio;
    }
}

// A nonnegative stagger can only shorten the first piece. The fallback may
// restore it to stock length. Check these premises before using P <= S.
function initialPieceBounded(setup) {
    const start = setup.lastIndexOf('const usableAdvanceM = ');
    if (start < 0) return false;
    const statements = setup.slice(start).trimEnd().split('; ');
    return statements.length === 8 &&
        /^const usableAdvanceM = Math\.max\(\d+(?:\.\d+)?, footingStockM - lapM\)$/.test(statements[0]) &&
        /^const staggerShiftM = lineIdx % 2 === 1 \? Math\.min\(usableAdvanceM \* [\d.]+, Math\.max\(lapM \* [\d.]+, [\d.]+\)\) : 0$/.test(statements[1]) &&
        statements[2] === 'let cursorStartM = runStartM' && statements[3] === 'let pieceIdx = 0' &&
        statements[4] === 'let firstPieceTargetLen = footingStockM - staggerShiftM' &&
        statements[5] === 'if (firstPieceTargetLen < lapM * 2) { firstPieceTargetLen = footingStockM' &&
        statements[6] === '} while (cursorStartM < runEndM - 1e-4) { const maxPieceLen = pieceIdx === 0 ? firstPieceTargetLen : footingStockM' &&
        statements[7] === 'let cursorEndM = Math.min(runEndM, cursorStartM + maxPieceLen);';
}

// The loop may revisit the same branch. A later write could invalidate
// the first-piece bound on the next iteration. Require the full loop tail.
function stablePieceLimit(added, line) {
    for (let i = line + 5; i <= line + 96; i++) {
        const row = rowAt(added, i)?.trim();
        if (row === undefined || /\bfirstPieceTargetLen\b/.test(row)) return false;
        if (row === 'cursorStartM = cursorEndM - lapM;') {
            const next = rowAt(added, i + 1)?.trim();
            return rowAt(added, i + (next === 'pieceIdx += 1;' ? 2 : 1))?.trim() === '}';
        }
    }
    return false;
}

function stockRedistribution(added, line, statement, description) {
    if (statement !== 'cursorEndM = Math.max(' ||
        !/\b(?:longer than|exceed(?:s)?)\s+`?footingStockM\b/.test(description)) return;
    const ratio = stockRatio(added, line);
    if (!ratio) return;
    const rows = [];
    for (let i = Math.max(1, line - 24); i < line - 1; i++) {
        const row = rowAt(added, i)?.trim();
        if (row === undefined) return;
        if (row && !row.startsWith('//')) rows.push(row);
    }
    if (!initialPieceBounded(rows.join(' ')) || !stablePieceLimit(added, line)) return;
    const guard = rowAt(added, line - 1)?.trim().match(
        /^if \(runEndM - cursorEndM > 1e-4 && runEndM - cursorEndM < lapM \* (\d+(?:\.\d+)?)\) \{$/);
    const first = rowAt(added, line + 1)?.trim().match(/^cursorStartM \+ lapM \* (\d+(?:\.\d+)?),$/);
    if (!guard || !first ||
        rowAt(added, line + 2)?.trim() !== '(cursorStartM + runEndM + lapM) * 0.5,' ||
        rowAt(added, line + 3)?.trim() !== ');' ||
        rowAt(added, line + 4)?.trim() !== 'cursorEndM = Math.min(runEndM, cursorEndM);') return;
    const tailLimit = Number(guard[1]);
    const firstArm = Number(first[1]);
    const midpointFactor = tailLimit + 1;
    if (!(tailLimit > 0 && firstArm > 0 && firstArm <= ratio && midpointFactor <= ratio)) return;
    return `For effective stock S and lap L, S ≥ ${ratio}L. The first arm is ${firstArm}L. ` +
        `The remaining run is below S + ${tailLimit}L, so the midpoint length is below (S + ${midpointFactor}L) / 2. Neither exceeds S.`;
}

/** Return an explanation only when the cited addition contradicts the claimed outcome. */
export function arithmeticContradiction(finding, added) {
    if (!/\.[cm]?[jt]sx?$/.test(finding.file)) return;
    const { line, description } = finding;
    const statement = rowAt(added, line)?.trim();
    if (!statement || typeof description !== 'string' || description.length > 4096) return;
    return numericBound(statement, description) ?? midpoint(added, line, statement, description)
        ?? pairedEmissions(added, line, statement, description)
        ?? stockRedistribution(added, line, statement, description);
}
