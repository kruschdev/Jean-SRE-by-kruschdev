/**
 * @file eval-metrics.js
 * @description Riemann-8K Section 5.4 & Section 4.2 evaluation telemetry.
 *
 * Decomposes headline pass@1 / pass@k gains into:
 *   - Submission & token-budget truncation rates (`submissionRate`, `truncationRate`)
 *   - Conditional acceptance quality (`conditionalPassRate`)
 *   - Paired checkpoint attribution (`fromSubmissionGain` vs `fromConditionalQualityGain`)
 *   - Newly solved problem share (`fromNewlySolvedProblems`, `newlySolvedGainShare`)
 *   - Token efficiency (`avgTokensPerAttempt`, `avgTokensPerPass`, `tokenDeltaPct`)
 */

/**
 * Unbiased Chen et al. pass@k estimator: `1 - C(n - c, k) / C(n, k)`.
 *
 * @param {number} n - Total attempts for a problem
 * @param {number} c - Accepted attempts for a problem
 * @param {number} k - Evaluation budget k
 * @returns {number}
 */
export function estimatePassAtK(n, c, k) {
    if (!Number.isFinite(n) || !Number.isFinite(c) || !Number.isFinite(k) || n <= 0 || k <= 0) {
        return 0;
    }
    if (c <= 0) return 0;
    if (c >= n) return 1;
    if (k > n) return c > 0 ? 1 : 0;
    if (n - c < k) return 1;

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
            unbiasedPassAtK: 0,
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

        let stats = byProblem.get(att.problemId);
        if (!stats) {
            stats = { n: 0, c: 0 };
            byProblem.set(att.problemId, stats);
        }
        stats.n++;
        if (accepted) stats.c++;
    }

    const totalProblems = byProblem.size;
    let solvedProblems = 0;
    let unbiasedSum = 0;
    for (const stats of byProblem.values()) {
        if (stats.c > 0) solvedProblems++;
        unbiasedSum += estimatePassAtK(stats.n, stats.c, k);
    }

    return {
        totalProblems,
        totalAttempts,
        submittedAttempts,
        acceptedAttempts,
        truncatedAttempts,
        solvedProblems,
        passAt1: acceptedAttempts / totalAttempts,
        passAtK: totalProblems > 0 ? solvedProblems / totalProblems : 0,
        unbiasedPassAtK: totalProblems > 0 ? unbiasedSum / totalProblems : 0,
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

/**
 * Compare base vs. fine-tuned checkpoints paired strictly by `(problemId, drawIndex)`
 * following Riemann-8K Sections 4.2 and 5.4.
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
    const base = evaluateProverAttempts(baseAttempts, { k, tokenBudget });
    const tuned = evaluateProverAttempts(tunedAttempts, { k, tokenBudget });

    const pairKey = (a) => `${a.problemId}::${a.drawIndex}`;
    const baseByKey = new Map();
    for (const att of baseAttempts || []) baseByKey.set(pairKey(att), att);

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

    const baseSolvedByProblem = new Map();
    for (const att of baseAttempts || []) {
        const prev = baseSolvedByProblem.get(att.problemId) || 0;
        baseSolvedByProblem.set(att.problemId, prev + (att.accepted ? 1 : 0));
    }
    const tunedSolvedByProblem = new Map();
    for (const att of tunedAttempts || []) {
        const prev = tunedSolvedByProblem.get(att.problemId) || 0;
        tunedSolvedByProblem.set(att.problemId, prev + (att.accepted ? 1 : 0));
    }

    for (const tAtt of tunedAttempts || []) {
        const bAtt = baseByKey.get(pairKey(tAtt));
        if (!bAtt) continue;
        pairedCount++;

        const bSub = Boolean(bAtt.submitted);
        const tSub = Boolean(tAtt.submitted);
        const bAcc = Boolean(bAtt.accepted);
        const tAcc = Boolean(tAtt.accepted);

        if (bAcc) baseAcceptedInPairs++;
        if (tAcc) tunedAcceptedInPairs++;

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

    // Section 4.2: newly solved problems (0/N in base, >=1 in tuned)
    let fromNewlySolvedProblems = 0;
    let newlySolvedAttemptGain = 0;
    for (const [problemId, tunedAccepted] of tunedSolvedByProblem.entries()) {
        const baseAccepted = baseSolvedByProblem.get(problemId) || 0;
        if (baseAccepted === 0 && tunedAccepted > 0) {
            fromNewlySolvedProblems++;
            newlySolvedAttemptGain += tunedAccepted;
        }
    }

    const newlySolvedGainShare = netAcceptedDelta > 0
        ? newlySolvedAttemptGain / netAcceptedDelta
        : 0;

    const tokenDeltaPct = base.avgTokensPerAttempt > 0
        ? ((tuned.avgTokensPerAttempt - base.avgTokensPerAttempt) / base.avgTokensPerAttempt) * 100
        : null;

    const tokensPerPassDeltaPct = (base.avgTokensPerPass !== null && base.avgTokensPerPass > 0 && tuned.avgTokensPerPass !== null)
        ? ((tuned.avgTokensPerPass - base.avgTokensPerPass) / base.avgTokensPerPass) * 100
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
