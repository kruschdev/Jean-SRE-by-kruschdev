// Phase 3B candidates only. Callers own the feature gates and coverage checks.
const DOC_PATH = /^(?:README\.md|docs\/[A-Za-z0-9][A-Za-z0-9_-]*\.md)$/;

function isVerified(item) {
    return item?.riskClass === 'L2' && item.status === 'completed'
        && item.error == null && item.ok !== false && item.success !== false && item.verified !== false
        && typeof item.command === 'string' && item.command.trim().length > 0
        && typeof item.output === 'string' && item.output.trim().length > 0
        // Missing files can be reported as completed with a fallback listing.
        && !item.output.startsWith('[read_file] ');
}

/** Replace repeated results from one successful inline batch with first-occurrence references. */
export function compactEvidence(dispatched) {
    const unchanged = { items: dispatched, savedChars: 0 };
    if (!Array.isArray(dispatched) || dispatched.length < 2) return unchanged;
    // Mirror buildImplementerPrompt's per-output clipping, never compare clipped results.
    const budget = Math.min(2400, Math.floor(6400 / dispatched.length));
    if (budget < 128) return unchanged;

    const firstByCommand = new Map();
    let savedChars = 0;
    const items = [];
    for (const [index, item] of dispatched.entries()) {
        if (!isVerified(item)) return unchanged;
        const { command, output } = item;
        const seen = firstByCommand.get(command) ?? new Map();
        const first = seen.get(output);
        if (first !== undefined && output.length >= 128) {
            const reference = `[Identical output to job #${first + 1} above]`;
            savedChars += Math.min(output.length, budget) - reference.length;
            items.push({ ...item, output: reference });
        } else {
            seen.set(output, index);
            firstByCommand.set(command, seen);
            items.push(item);
        }
    }
    return savedChars ? { items, savedChars } : unchanged;
}

/** Remove a duplicate title from the body slot of a small docs-only review. */
export function compactReview(input) {
    const { title, body, files } = input ?? {};
    const unchanged = { body, savedChars: 0 };
    if (typeof title !== 'string' || body !== title || !title.trim() || title.length > 256
        || /[\r\n]/.test(title) || !Array.isArray(files) || files.length < 1 || files.length > 3) {
        return unchanged;
    }
    for (const path of files) {
        if (typeof path !== 'string' || !DOC_PATH.test(path)) return unchanged;
    }
    return { body: '', savedChars: body.length };
}
