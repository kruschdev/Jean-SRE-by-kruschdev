import test from 'node:test';
import assert from 'node:assert/strict';
import { filterTools } from '../src/harness.js';

const MOCK_TOOLS = [
    { type: 'function', function: { name: 'sentinel-get-system-stats', description: 'Get live CPU, RAM, and GPU stats from fleet nodes.' } },
    { type: 'function', function: { name: 'sentinel-get-docker-containers', description: 'List running Docker containers and health status.' } },
    { type: 'function', function: { name: 'sentinel-get-disk-usage', description: 'Inspect disk usage across mounted drives.' } },
    { type: 'function', function: { name: 'krusch-infra-get-fleet-status', description: 'Check fleet node connectivity and status.' } },
    { type: 'function', function: { name: 'krusch-context-retrieve', description: 'Retrieve invariants and decisions from Tier 1 working memory.' } },
    { type: 'function', function: { name: 'krusch-git-search-symbols', description: 'Search AST symbols across indexed repositories.' } },
    { type: 'function', function: { name: 'krusch-fs-search', description: 'Search OS files and fleet page memory.' } },
    { type: 'function', function: { name: 'krusch-frontend-list-canonical-templates', description: 'List canonical HTML/CSS templates.' } },
    { type: 'function', function: { name: 'krusch-ngan-ngan-query', description: 'Query provenance-grounded knowledge packs (SRE runbooks, fleet port registry, @krusch/toolkit Lego bricks, operational policies, invariants, thermal thresholds, 3-Chair topology, ubatch-size specs, rollback and backup rules) through the unified NGAN runtime (Planes A/B/C) with separated diagnostics and zero-token D3 navigation.' } },
    { type: 'function', function: { name: 'krusch-ngan-ngan-list-packs', description: 'List installed versioned knowledge packs (SRE runbooks, software standards, and operational policies) with capabilities, coverage, and SHA-256 manifests.' } },
];

test('filterTools surfaces krusch-ngan-ngan-query for SRE runbook, threshold, ubatch, and policy queries', () => {
    const queries = [
        'What are our CPU and GPU thermal emergency thresholds?',
        'What is the current 1st-Chair model and required ubatch-size?',
        'What is our rollback and backup staging policy?',
        'Which host port does HydraScope HydraDB OpenCypher use?',
        'Which @krusch/toolkit Lego brick replaces raw multer for multipart uploads?',
    ];
    for (const q of queries) {
        const picked = filterTools(q, MOCK_TOOLS, 8).map((t) => t.function.name);
        assert.ok(picked.includes('krusch-ngan-ngan-query'), `Expected krusch-ngan-ngan-query for "${q}", got ${JSON.stringify(picked)}`);
        assert.ok(picked.length <= 8);
    }
});

test('filterTools fallback defaults include krusch-ngan-ngan-query within maxTools', () => {
    const picked = filterTools('zzz qqq xxx', MOCK_TOOLS, 8).map((t) => t.function.name);
    assert.ok(picked.includes('krusch-ngan-ngan-query'));
    assert.ok(picked.length <= 8);
});
