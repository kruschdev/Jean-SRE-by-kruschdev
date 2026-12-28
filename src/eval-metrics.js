/**
 * @file eval-metrics.js
 * @description Riemann-8K Section 5.4 & Section 4.2 evaluation telemetry.
 *
 * Decomposes headline pass@1 / pass@k gains into:
 *   - Submission & token-budget truncation rates (`submissionRate`, `truncationRate`)
 *   - Conditional acceptance quality (`conditionalPassRate`)
 *   - Exact k-budget empirical `passAtK` + unrestricted `solvedRate`
 *   - Paired checkpoint attribution computed strictly over unique matched `(problemId, drawIndex)` pairs
 *   - Newly solved problem share (`fromNewlySolvedProblems`, `newlySolvedGainShare`)
 *   - Token efficiency (`avgTokensPerAttempt`, `avgTokensPerPass`, `tokenDeltaPct`)
 */

/**
 * Unbiased Chen et al. pass@k estimator: `1 - C(n - c, k) / C(n, k)`.
 * Returns `null` when counts are non-integer/negative or `k > n` (undersampled).
 *
 * @param {number} n - Total attempts for a problem (integer >= 1)
 * @param {number} c - Accepted attempts for a problem (integer, 0 <= c <= n)
 * @param {number} k - Evaluation budget k (integer >= 1, k <= n)
 * @returns {number|null}
 */
export function estimatePassAtK(n, c, k) {
    if (!Number.isInteger(n) || !Number.isInteger(c) || !Number.isInteger(k)) {
        return null;
    }
    if (n <= 0 || k <= 0 || c < 0 || c > n || k > n) {
        return null;
    }
    if (c === 0) return 0;
    if (c === n || n - c < k) return 1;

    let ratio = 1;
    for (let i = 0; i < k; i++) {
        ratio *= (n - c - i) / (n - i);
    }
    return Math.max(0, Math.min(1, 1 - ratio));
}

function summarizeBucket(attempts, k, tokenBudget) {
    const totalAttempts = attempts.length;
    if (totalAttempts === 0) {
        return {
            totalProblems: 0,
            totalAttempts: 0,
            submittedAttempts: 0,
            acceptedAttempts: 0,
            truncatedAttempts: 0,
            solvedProblems: 0,
            passAt1: 0,
            passAtK: 0,
            solvedRate: 0,
            unbiasedPassAtK: null,
            unbiasedEligibleProblems: 0,
            submissionRate: 0,
            truncationRate: 0,
            conditionalPassRate: null,
            totalOutputTokens: 0,
            avgTokensPerAttempt: 0,
            avgTokensPerPass: null,
        };
    }

    let submittedAttempts = 0;
    let acceptedAttempts = 0;
    let truncatedAttempts = 0;
    let totalOutputTokens = 0;
    const byProblem = new Map();

    for (const att of attempts) {
        const submitted = Boolean(att.submitted);
        const accepted = Boolean(att.accepted);
        const tokens = Number.isFinite(Number(att.outputTokens)) ? Math.max(0, Number(att.outputTokens)) : 0;
        const truncated = att.hitTokenLimit === true || (!submitted && tokens >= tokenBudget);

        if (submitted) submittedAttempts++;
        if (accepted) acceptedAttempts++;
        if (truncated) truncatedAttempts++;
        totalOutputTokens += tokens;

        let list = byProblem.get(att.problemId);
        if (!list) {
            list = [];
            byProblem.set(att.problemId, list);
        }
        list.push(att);
    }

    const totalProblems = byProblem.size;
    let solvedProblems = 0;
    let solvedWithinK = 0;
    let unbiasedSum = 0;
    let unbiasedEligibleProblems = 0;

    for (const rows of byProblem.values()) {
        const ordered = [...rows].sort((a, b) => {
            const da = Number.isFinite(Number(a.drawIndex)) ? Number(a.drawIndex) : 0;
            const db = Number.isFinite(Number(b.drawIndex)) ? Number(b.drawIndex) : 0;
            return da - db;
        });
        const c = ordered.reduce((acc, r) => acc + (r.accepted ? 1 : 0), 0);
        if (c > 0) solvedProblems++;

        const firstK = ordered.slice(0, Math.max(0, Number.isInteger(k) ? k : 0));
        if (firstK.some((r) => r.accepted)) solvedWithinK++;

        const est = estimatePassAtK(ordered.length, c, k);
        if (est !== null) {
            unbiasedSum += est;
            unbiasedEligibleProblems++;
        }
    }

    return {
        totalProblems,
        totalAttempts,
        submittedAttempts,
        acceptedAttempts,
        truncatedAttempts,
        solvedProblems,
        passAt1: acceptedAttempts / totalAttempts,
        passAtK: totalProblems > 0 ? solvedWithinK / totalProblems : 0,
        solvedRate: totalProblems > 0 ? solvedProblems / totalProblems : 0,
        unbiasedPassAtK: unbiasedEligibleProblems > 0 ? unbiasedSum / unbiasedEligibleProblems : null,
        unbiasedEligibleProblems,
        submissionRate: submittedAttempts / totalAttempts,
        truncationRate: truncatedAttempts / totalAttempts,
        conditionalPassRate: submittedAttempts > 0 ? acceptedAttempts / submittedAttempts : null,
        totalOutputTokens,
        avgTokensPerAttempt: totalOutputTokens / totalAttempts,
        avgTokensPerPass: acceptedAttempts > 0 ? totalOutputTokens / acceptedAttempts : null,
    };
}

/**
 * Evaluate prover attempt records with Section 5.4 submission/truncation decomposition.
 *
 * @param {Array<{ problemId: string, drawIndex: number, category?: string, submitted: boolean, accepted: boolean, outputTokens: number, hitTokenLimit?: boolean }>} attempts
 * @param {{ k?: number, tokenBudget?: number }} [options]
 * @returns {object}
 */
export function evaluateProverAttempts(attempts = [], { k = 4, tokenBudget = 32_768 } = {}) {
    const list = Array.isArray(attempts) ? attempts : [];
    indexUniqueAttempts(list, 'attempts');
    const summary = summarizeBucket(list, k, tokenBudget);

    const byCategory = new Map();
    for (const att of list) {
        const cat = att.category || 'default';
        if (!byCategory.has(cat)) byCategory.set(cat, []);
        byCategory.get(cat).push(att);
    }

    const perCategory = {};
    for (const [cat, rows] of [...byCategory.entries()].sort(([a], [b]) => a.localeCompare(b))) {
        perCategory[cat] = summarizeBucket(rows, k, tokenBudget);
    }

    return {
        ...summary,
        k,
        tokenBudget,
        perCategory,
    };
}

function indexUniqueAttempts(attempts, label) {
    const map = new Map();
    for (const att of attempts || []) {
        const key = `${att.problemId}::${att.drawIndex}`;
        if (map.has(key)) {
            throw new Error(`Duplicate attempt key "${key}" in ${label}`);
        }
        map.set(key, att);
    }
    return map;
}

/**
 * Compare base vs. fine-tuned checkpoints paired strictly by unique `(problemId, drawIndex)`
 * following Riemann-8K Sections 4.2 and 5.4. All attribution and token deltas are computed
 * over the exact same matched pair universe.
 *
 * @param {Array<object>} baseAttempts
 * @param {Array<object>} tunedAttempts
 * @param {{ k?: number, tokenBudget?: number }} [options]
 * @returns {object}
 */
export function compareCheckpointsPaired(baseAttempts = [], tunedAttempts = [], {
    k = 4,
    tokenBudget = 32_768,
} = {}) {
    const baseByKey = indexUniqueAttempts(baseAttempts, 'baseAttempts');
    const tunedByKey = indexUniqueAttempts(tunedAttempts, 'tunedAttempts');

    const base = evaluateProverAttempts(baseAttempts, { k, tokenBudget });
    const tuned = evaluateProverAttempts(tunedAttempts, { k, tokenBudget });

    let pairedCount = 0;
    let baseAcceptedInPairs = 0;
    let tunedAcceptedInPairs = 0;
    let fromSubmissionGain = 0;
    let fromConditionalQualityGain = 0;
    let bothSubmittedPairs = 0;
    let baseBothAccepted = 0;
    let tunedBothAccepted = 0;
    let onlyTunedSubmittedPairs = 0;
    let onlyBaseSubmittedPairs = 0;
    let neitherSubmittedPairs = 0;
    let basePairedTokens = 0;
    let tunedPairedTokens = 0;

    const baseSolvedInPairs = new Map();
    const tunedSolvedInPairs = new Map();

    for (const [key, tAtt] of tunedByKey.entries()) {
        const bAtt = baseByKey.get(key);
        if (!bAtt) continue;
        pairedCount++;

        const bSub = Boolean(bAtt.submitted);
        const tSub = Boolean(tAtt.submitted);
        const bAcc = Boolean(bAtt.accepted);
        const tAcc = Boolean(tAtt.accepted);
        const bTok = Number.isFinite(Number(bAtt.outputTokens)) ? Math.max(0, Number(bAtt.outputTokens)) : 0;
        const tTok = Number.isFinite(Number(tAtt.outputTokens)) ? Math.max(0, Number(tAtt.outputTokens)) : 0;

        basePairedTokens += bTok;
        tunedPairedTokens += tTok;

        if (bAcc) baseAcceptedInPairs++;
        if (tAcc) tunedAcceptedInPairs++;

        baseSolvedInPairs.set(tAtt.problemId, (baseSolvedInPairs.get(tAtt.problemId) || 0) + (bAcc ? 1 : 0));
        tunedSolvedInPairs.set(tAtt.problemId, (tunedSolvedInPairs.get(tAtt.problemId) || 0) + (tAcc ? 1 : 0));

        if (bSub && tSub) {
            bothSubmittedPairs++;
            if (bAcc) baseBothAccepted++;
            if (tAcc) tunedBothAccepted++;
            fromConditionalQualityGain += (tAcc ? 1 : 0) - (bAcc ? 1 : 0);
        } else if (tSub && !bSub) {
            onlyTunedSubmittedPairs++;
            if (tAcc) fromSubmissionGain += 1;
        } else if (bSub && !tSub) {
            onlyBaseSubmittedPairs++;
            if (bAcc) fromSubmissionGain -= 1;
        } else {
            neitherSubmittedPairs++;
        }
    }

    const netAcceptedDelta = tunedAcceptedInPairs - baseAcceptedInPairs;

    // Section 4.2: newly solved problems strictly over matched paired observations.
    let fromNewlySolvedProblems = 0;
    let newlySolvedAttemptGain = 0;
    for (const [problemId, tunedAccepted] of tunedSolvedInPairs.entries()) {
        const baseAccepted = baseSolvedInPairs.get(problemId) || 0;
        if (baseAccepted === 0 && tunedAccepted > 0) {
            fromNewlySolvedProblems++;
            newlySolvedAttemptGain += tunedAccepted;
        }
    }

    const newlySolvedGainShare = netAcceptedDelta > 0
        ? newlySolvedAttemptGain / netAcceptedDelta
        : 0;

    const baseAvgTokPaired = pairedCount > 0 ? basePairedTokens / pairedCount : 0;
    const tunedAvgTokPaired = pairedCount > 0 ? tunedPairedTokens / pairedCount : 0;
    const tokenDeltaPct = baseAvgTokPaired > 0
        ? ((tunedAvgTokPaired - baseAvgTokPaired) / baseAvgTokPaired) * 100
        : null;

    const baseTokPerPass = baseAcceptedInPairs > 0 ? basePairedTokens / baseAcceptedInPairs : null;
    const tunedTokPerPass = tunedAcceptedInPairs > 0 ? tunedPairedTokens / tunedAcceptedInPairs : null;
    const tokensPerPassDeltaPct = (baseTokPerPass !== null && baseTokPerPass > 0 && tunedTokPerPass !== null)
        ? ((tunedTokPerPass - baseTokPerPass) / baseTokPerPass) * 100
        : null;

    let diagnosis = 'NO_CHANGE';
    if (netAcceptedDelta < 0) {
        diagnosis = 'REGRESSION';
    } else if (netAcceptedDelta > 0) {
        if (fromSubmissionGain / netAcceptedDelta >= 0.65) {
            diagnosis = 'BUDGET_CALIBRATION_DOMINANT';
        } else if (fromConditionalQualityGain / netAcceptedDelta >= 0.65) {
            diagnosis = 'SKILL_DOMINANT';
        } else {
            diagnosis = 'BALANCED_GAIN';
        }
    }

    return {
        base,
        tuned,
        pairedCount,
        baseAcceptedInPairs,
        tunedAcceptedInPairs,
        netAcceptedDelta,
        fromSubmissionGain,
        fromConditionalQualityGain,
        bothSubmittedPairs,
        baseBothAccepted,
        tunedBothAccepted,
        baseBothAcc: bothSubmittedPairs > 0 ? baseBothAccepted / bothSubmittedPairs : null,
        tunedBothAcc: bothSubmittedPairs > 0 ? tunedBothAccepted / bothSubmittedPairs : null,
        onlyTunedSubmittedPairs,
        onlyBaseSubmittedPairs,
        neitherSubmittedPairs,
        fromNewlySolvedProblems,
        newlySolvedAttemptGain,
        newlySolvedGainShare,
        tokenDeltaPct,
        tokensPerPassDeltaPct,
        diagnosis,
    };
}
