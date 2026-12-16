import assert from 'node:assert/strict';
import test from 'node:test';
import { compactEvidence, compactReview } from '../src/phase3-compact.js';
import { buildImplementerPrompt } from '../src/prompts.js';

const job = Object.freeze({
    job_id: 'first', command: 'read src/main.js', task: 'inspect', status: 'completed',
    riskClass: 'L2', output: 'line\n'.repeat(900),
});

test('only exact repeats refer to the first result, savings reflect prompt clipping', () => {
    const unique = { ...job, job_id: 'other', output: `${job.output}1` };
    const batch = Object.freeze([job, unique, Object.freeze({ ...job, job_id: 'next' }), job]);
    const { items, savedChars } = compactEvidence(batch);
    assert.equal(items[0], job);
    assert.equal(items[1], unique);
    assert.match(items[2].output, /job #1/);
    assert.equal(items[3].output, items[2].output);
    assert.deepEqual(items.map(({ output: _output, ...rest }) => rest), batch.map(({ output: _output, ...rest }) => rest));
    const prompt = entries => buildImplementerPrompt('analysis', entries, '');
    assert.equal(savedChars, 2 * (1600 - items[2].output.length));
    assert.equal(savedChars, prompt(batch).length - prompt(items).length);
    assert.equal(compactEvidence([unique, job]).savedChars, 0);
    assert.equal(compactEvidence([job, { ...job, command: 'other' }]).savedChars, 0);
});

test('invalid or mixed batches, warnings, unsafe jobs and short outputs keep the original', () => {
    const short = { ...job, output: 'ok' };
    const invalid = [
        { status: 'completed_with_warning' }, { status: 'pending_review' }, { status: 'queued' },
        { status: undefined }, { verified: false }, { riskClass: 'L1' }, { error: 'failed' },
        { output: null }, { output: {} }, { command: '' }, { command: 1 }, { output: '[read_file] missing' },
    ];
    for (const batch of [null, {}, [], [short, short], [job, job].concat(Array(1), job),
        ...invalid.map(fields => [job, job, { ...job, ...fields }])]) {
        const result = compactEvidence(batch);
        assert.equal(result.items, batch);
        assert.equal(result.savedChars, 0);
    }
});

test('only an exact title duplicate in a small docs-only manifest is removable', () => {
    const title = 'Document setup 🛠';
    const review = Object.freeze({ title, body: title, files: Object.freeze(['README.md', 'docs/how-to.md']) });
    assert.deepEqual(compactReview(review), { body: '', savedChars: title.length });
    for (const files of [[], undefined, {}, ['docs/a.md', 'src/a.js'], ['docs/../a.md'], ['docs/a.md\n'],
        ['README.md'].concat(Array(1), 'docs/a.md'), ['docs/.md'], ['Docs/a.md'], ['docs/a/b.md'], [null],
        ['docs/a.md', 'docs/b.md', 'docs/c.md', 'README.md']]) {
        assert.deepEqual(compactReview({ ...review, files }), { body: title, savedChars: 0 });
    }
    for (const body of [null, 1, '', title.trimEnd() + ' ', `${title}\nmore`]) {
        assert.deepEqual(compactReview({ ...review, body }), { body, savedChars: 0 });
    }
    for (const body of [' ', 'a\nb', 'a'.repeat(257)]) {
        assert.deepEqual(compactReview({ ...review, title: body, body }), { body, savedChars: 0 });
    }
});
