import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import path from "path";
import os from "os";

const ALLOWED_MCP_COMMANDS = new Set(['node', 'python', 'python3', 'uv', 'uvx', 'npx']);

const SAFE_AMBIENT_ENV_KEYS = [
  'PATH',
  'HOME',
  'USER',
  'LOGNAME',
  'LANG',
  'LC_ALL',
  'TZ',
  'TMPDIR',
  'TEMP',
  'TMP',
  'TERM',
  'NODE_ENV',
  'NODE_OPTIONS',
  'SSL_CERT_FILE',
  'SSL_CERT_DIR',
  'REQUESTS_CA_BUNDLE',
  'HTTP_PROXY',
  'HTTPS_PROXY',
  'NO_PROXY',
  'XDG_CONFIG_HOME',
  'XDG_DATA_HOME',
  'XDG_CACHE_HOME',
  'UV_CACHE_DIR',
  'VIRTUAL_ENV',
  'APP_ROOT',
  'HOMELAB_ROOT',
  'HOMELAB_PATH',
  'DOCKER_HOST',
  'SSH_AUTH_SOCK',
  'KRUSCH_FS_DB',
  'KRUSCH_FS_NODE',
  'KRUSCH_CONTEXT_DB',
  'KRUSCH_CONTEXT_PROJECT',
];

export function validateMcpSpawnConfig(command, args = [], cwd = undefined) {
  if (typeof command !== 'string' || !command.trim()) {
    throw new Error('Invalid MCP spawn command: must be a non-empty string');
  }
  const cmd = command.trim();
  if (/[\0\r\n;&|`$<>()]/.test(cmd) || /\s/.test(cmd)) {
    throw new Error(`Invalid MCP spawn command characters: ${cmd}`);
  }
  if (cmd.includes('/') || cmd.includes('\\')) {
    if (!path.isAbsolute(cmd) || cmd.split(/[\\/]/).includes('..')) {
      throw new Error(`Invalid MCP spawn command path: ${cmd}`);
    }
  }
  const base = path.basename(cmd);
  if (!ALLOWED_MCP_COMMANDS.has(base)) {
    throw new Error(`Disallowed MCP spawn command: ${base}`);
  }
  if (!Array.isArray(args) || args.some((a) => typeof a !== 'string' || a.includes('\0'))) {
    throw new Error('Invalid MCP spawn args: must be an array of NUL-free strings');
  }
  let safeCwd = undefined;
  if (cwd !== undefined && cwd !== null && cwd !== '') {
    if (typeof cwd !== 'string' || cwd.includes('\0') || cwd.split(/[\\/]/).includes('..')) {
      throw new Error(`Invalid MCP spawn cwd: ${cwd}`);
    }
    safeCwd = path.resolve(cwd);
  }
  return { command: cmd, args: [...args], cwd: safeCwd };
}

export function buildMcpChildEnv(extraEnv = {}, ambientEnv = process.env) {
  const projected = {};
  if (ambientEnv && typeof ambientEnv === 'object') {
    for (const key of SAFE_AMBIENT_ENV_KEYS) {
      if (typeof ambientEnv[key] === 'string') {
        projected[key] = ambientEnv[key];
      }
    }
  }
  if (extraEnv && typeof extraEnv === 'object') {
    for (const [k, v] of Object.entries(extraEnv)) {
      if (v === undefined || v === null) continue;
      projected[k] = String(v);
    }
  }
  return projected;
}

class McpClientManager {
  constructor() {
    this.clients = Object.create(null); // Map of name -> { client, tools }
    this.connecting = Object.create(null);
  }

  async connect(name, command, args, env = {}, cwd = undefined, timeoutMs = 6000) {
    if (this.clients[name]) return; // Already connected
    if (this.connecting[name]) return this.connecting[name];

    const validated = validateMcpSpawnConfig(command, args, cwd);
    const childEnv = buildMcpChildEnv(env, process.env);

    const runPromise = (async () => {
      let transport = null;
      let timer = null;
      let timedOut = false;

      const connectPromise = (async () => {
        transport = new StdioClientTransport({
          command: validated.command,
          args: validated.args,
          env: childEnv,
          ...(validated.cwd ? { cwd: validated.cwd } : {})
        });

        const client = new Client(
          { name: `hermes-harness-${name}`, version: "1.0.0" },
          { capabilities: {} }
        );

        try {
          await client.connect(transport);
          if (timedOut) {
            await client.close().catch(() => {});
            return;
          }

          // Fetch tools
          const toolsResponse = await client.listTools();
          if (timedOut) {
            await client.close().catch(() => {});
            return;
          }
          const tools = toolsResponse.tools;

          this.clients[name] = { client, tools };
          console.log(`[MCP] Connected to ${name} (${tools.length} tools available)`);
        } catch (err) {
          await client.close().catch(() => {});
          if (transport && typeof transport.close === 'function') {
            Promise.resolve(transport.close()).catch(() => {});
          }
          throw err;
        }
      })();

      const timeoutPromise = new Promise((_, reject) => {
        timer = setTimeout(() => {
          timedOut = true;
          if (transport && typeof transport.close === 'function') {
            Promise.resolve(transport.close()).catch(() => {});
          }
          reject(new Error(`Connection to ${name} timed out after ${timeoutMs}ms`));
        }, timeoutMs);
      });

      try {
        await Promise.race([connectPromise, timeoutPromise]);
      } finally {
        if (timer) clearTimeout(timer);
      }
    })();

    this.connecting[name] = runPromise;
    try {
      await runPromise;
    } finally {
      delete this.connecting[name];
    }
  }

  getAllTools() {
    const allTools = [];
    for (const [serverName, serverData] of Object.entries(this.clients)) {
      for (const t of serverData.tools) {
        const dashedName = t.name.replace(/_/g, '-');
        const exposedName = dashedName.startsWith(`${serverName}-`)
          ? dashedName
          : `${serverName}-${dashedName}`;
        allTools.push({
          type: 'function',
          function: {
            name: exposedName,
            description: t.description || `Tool ${t.name} from ${serverName}`,
            parameters: t.inputSchema || { type: 'object', properties: {} }
          }
        });
      }
    }
    return allTools;
  }

  async callTool(fullToolName, rawArgs, callerContext = {}) {
    let args = (rawArgs && typeof rawArgs === 'object') ? { ...rawArgs } : {};
    // Intercept homelab-memory or krusch-memory search/add calls and map them to krusch-context-mcp
    const searchAliases = [
      'mcp_homelab-memory_search',
      'mcp-homelab-memory-search',
      'homelab-memory-search',
      'krusch-memory-search',
      'krusch-memory-search-memory',
      'krusch-context-search-memory'
    ];
    const addAliases = [
      'mcp_homelab-memory_add',
      'mcp-homelab-memory-add',
      'homelab-memory-add',
      'krusch-memory-add',
      'krusch-memory-add-memory',
      'krusch-context-add-memory'
    ];
    const nuggetsNudgesAliases = [
      'nuggets-nudges',
      'mcp_nuggets-memory_nudges',
      'nuggets-memory-nudges',
      'krusch-context-nuggets-nudges'
    ];
    const nuggetsRememberAliases = [
      'nuggets-remember',
      'mcp_nuggets-memory_remember',
      'nuggets-memory-remember',
      'krusch-context-nuggets-remember'
    ];

    if (searchAliases.includes(fullToolName)) {
      console.warn(`[MCP Alias] Intercepted legacy search tool call '${fullToolName}'. Mapping to 'krusch-context-krusch-context-search-memory'.`);
      fullToolName = 'krusch-context-krusch-context-search-memory';
    } else if (addAliases.includes(fullToolName)) {
      console.warn(`[MCP Alias] Intercepted legacy add tool call '${fullToolName}'. Mapping to 'krusch-context-krusch-context-add-memory'.`);
      fullToolName = 'krusch-context-krusch-context-add-memory';
    } else if (nuggetsNudgesAliases.includes(fullToolName)) {
      console.warn(`[MCP Alias] Intercepted legacy nuggets nudges tool call '${fullToolName}'. Mapping to 'krusch-context-krusch-context-nugget-nudges'.`);
      fullToolName = 'krusch-context-krusch-context-nugget-nudges';
      if (!args.query) {
        args.query = 'jean-sre';
      }
      if (!args.active_project) {
        args.active_project = args.project || 'jean-sre';
      }
    } else if (nuggetsRememberAliases.includes(fullToolName)) {
      console.warn(`[MCP Alias] Intercepted legacy nuggets remember tool call '${fullToolName}'. Mapping to 'krusch-context-krusch-context-nugget-remember'.`);
      fullToolName = 'krusch-context-krusch-context-nugget-remember';
      if (!args.active_project) {
        args.active_project = args.project || 'jean-sre';
      }
    } else if (['krusch_fs_search', 'krusch_fs_locate', 'krusch_fs_page_tree', 'krusch_fs_read_page', 'krusch_fs_remember_on_page', 'krusch_fs_sync'].includes(fullToolName)) {
      fullToolName = `krusch-fs-${fullToolName.replace(/_/g, '-')}`;
    } else if (['krusch_git_list_repos', 'krusch_git_read_tree', 'krusch_git_read_blob', 'krusch_git_semantic_search', 'krusch_git_search_symbols', 'krusch_git_file_symbols', 'krusch_git_dependency_graph'].includes(fullToolName)) {
      fullToolName = `krusch-git-${fullToolName.replace(/_/g, '-')}`;
    } else if (['query_design_rules', 'analyze_layout_structure', 'css_to_tailwind', 'generate_color_palette', 'get_canonical_template', 'list_canonical_templates'].includes(fullToolName)) {
      fullToolName = `krusch-frontend-${fullToolName.replace(/_/g, '-')}`;
    } else if (['krusch_context_retrieve', 'krusch_context_remember', 'krusch_context_revise', 'krusch_context_nudge', 'krusch_context_health'].includes(fullToolName)) {
      fullToolName = `krusch-context-${fullToolName.replace(/_/g, '-')}`;
    }

    // Intercept legacy get-memory-priorities-index calls and route them to krusch_context_list_memories
    const legacyNames = [
      'get-memory-priorities-index',
      'get_memory_priorities_index',
      'krusch-context-get-memory-priorities-index',
      'krusch-context-get_memory_priorities_index',
      'krusch-memory-get-memory-priorities-index',
      'krusch-memory-get_memory_priorities_index'
    ];
    
    if (legacyNames.includes(fullToolName)) {
      console.warn(`[MCP Alias] Intercepted legacy tool call '${fullToolName}'. Mapping to 'krusch-context-krusch-context-list-memories'.`);
      fullToolName = 'krusch-context-krusch-context-list-memories';
      args = {
        category: 'priorities',
        project: args.project || 'jean-sre',
        limit: args.limit || 5
      };
    }

    // Match against registered server names (longest prefix wins)
    const normalizedInput = fullToolName.replace(/_/g, '-');
    let serverName = null;
    let convertedToolName = null;
    
    for (const name of Object.keys(this.clients)) {
      if (normalizedInput.startsWith(name + '-')) {
        if (!serverName || name.length > serverName.length) {
          serverName = name;
          convertedToolName = normalizedInput.substring(name.length + 1);
        }
      }
    }
    
    if (!serverName) {
      throw new Error(`No registered MCP server matches tool: ${fullToolName}`);
    }

    const { client, tools } = this.clients[serverName];
    const serverUnderscore = serverName.replace(/-/g, '_');
    // Match whether caller used single prefix (krusch-git-search-symbols) or double prefix (krusch-git-krusch-git-search-symbols)
    const originalTool = tools.find(t => {
      const tDashed = t.name.replace(/_/g, '-');
      return (
        tDashed === convertedToolName ||
        tDashed === `${serverName}-${convertedToolName}` ||
        t.name === `${serverUnderscore}_${convertedToolName.replace(/-/g, '_')}`
      );
    });
    const toolName = originalTool ? originalTool.name : convertedToolName.replace(/-/g, '_');

    // Normalize content parameter for krusch-context memory write tools
    if (serverName === 'krusch-context' && ['krusch_context_remember', 'krusch_context_add_memory', 'krusch_context_nugget_remember'].includes(toolName)) {
      if (!args.content || String(args.content).trim() === '') {
        args.content = args.value || args.text || args.note || args.summary || args.description || (args.key ? `Updated key ${args.key}` : 'Recorded SRE observation.');
      }
      if (toolName === 'krusch_context_nugget_remember' && !args.value) {
        args.value = args.content;
      }
    }

    // Auto-inject active worker model_id on schema-compatible tools when omitted by small LLMs
    applyCallerModelId(originalTool, args, callerContext);

    const result = await client.callTool({
      name: toolName,
      arguments: args
    });

    const blocks = Array.isArray(result?.content) ? result.content : [];
    const text = blocks
      .map((b) => (typeof b?.text === 'string' ? b.text : typeof b?.resource?.text === 'string' ? b.resource.text : ''))
      .filter(Boolean)
      .join('\n') || (result?.structuredContent !== undefined ? JSON.stringify(result.structuredContent) : '');
    if (result?.isError) {
      return `Error: ${text || 'MCP tool returned an error with no message'}`;
    }
    return text;
  }

  async disconnectAll() {
    const entries = Object.values(this.clients);
    this.clients = Object.create(null);
    _initPromise = null;
    await Promise.allSettled(entries.map((data) => data.client.close()));
  }
}

// Singleton instance
const mcpManager = new McpClientManager();

import { fileURLToPath } from 'url';
import fs from 'fs';

let _initPromise = null;

export async function initMcpClients() {
    if (_initPromise) return _initPromise;
    _initPromise = _doInitMcpClients();
    return _initPromise;
}

async function _doInitMcpClients() {
    const __dirname = path.dirname(fileURLToPath(import.meta.url));
    const appRoot = process.env.APP_ROOT || path.resolve(__dirname, '..');
    const homelabPath = process.env.HOMELAB_PATH || path.join(os.homedir(), 'homelab');
    
    // 1. Context / Working Memory Server (Tier 1)
    const contextPath = path.resolve(appRoot, '../krusch-context-mcp/src/index.js');
    const defaultDbUrl = process.env.DATABASE_URL || process.env.DBOS_DATABASE_URL || '';
    const embedHost = process.env.OLLAMA_EMBED_HOST || 'http://127.0.0.1:11434';
    const embedModel = process.env.EMBED_MODEL || 'snowflake-arctic-embed2:latest';
    try {
      await mcpManager.connect(
        'krusch-context', 
        'node', 
        [contextPath],
        { 
          ...(defaultDbUrl ? { DBOS_DATABASE_URL: defaultDbUrl, DATABASE_URL: defaultDbUrl } : {}),
          OLLAMA_URL: embedHost,
          OLLAMA_EMBED_HOST: embedHost,
          OLLAMA_NODES: embedHost,
          EMBED_MODEL: embedModel,
          TAG_MODEL: process.env.TAG_MODEL || 'gemma4:e2b'
        },
        appRoot,
        20000
      );
    } catch (e) {
      console.error(`[MCP] Krusch Context failed to connect: ${e.message}`);
    }

    // 2. KruschGit (Tier 2A Codebase DAG, AST & Hybrid RRF Semantic Search)
    const gitCandidates = [
      path.resolve(appRoot, '../krusch-git/server/mcp.js'),
      path.resolve(appRoot, '../pg-git/server/mcp.js')
    ];
    const gitPath = gitCandidates.find(p => fs.existsSync(p)) || gitCandidates[0];
    try {
      await mcpManager.connect(
        'krusch-git',
        'node',
        [gitPath],
        {
          ...(defaultDbUrl ? { DATABASE_URL: defaultDbUrl } : {}),
          OLLAMA_URL: embedHost,
          OLLAMA_EMBED_HOST: embedHost,
          OLLAMA_NODES: embedHost,
          EMBED_MODEL: embedModel,
          PORT: ''
        },
        path.dirname(path.dirname(gitPath))
      );
    } catch (e) {
      console.error(`[MCP] KruschGit failed to connect: ${e.message}`);
    }

    // 3. Infrastructure Compose & Diagnostics Server
    const infraPath = path.resolve(appRoot, '../krusch-infra-mcp/server.js');
    const defaultAllowedPaths = [
      `${homelabPath}/projects`,
      '/app/projects',
      '/home/agent/homelab/projects',
      '/home/kruschdev/homelab/projects',
      '/home/krusch/homelab/projects'
    ].join(':');
    try {
      await mcpManager.connect(
        'krusch-infra',
        'node',
        [infraPath],
        { 
            ALLOWED_PROJECT_PATHS: process.env.ALLOWED_PROJECT_PATHS || defaultAllowedPaths,
            PORT: '' // Prevent infra server from attempting SSE mode
        },
        path.dirname(infraPath)
      );
    } catch (e) {
      console.error(`[MCP] Krusch Infra failed to connect: ${e.message}`);
    }

    // 4. Sentinel Multi-Node Telemetry & FRAXIS Self-State Security Server
    const sentinelPath = path.resolve(appRoot, '../krusch-sentinel-mcp/dist/index.js');
    try {
      await mcpManager.connect(
        'sentinel',
        'node',
        [sentinelPath],
        { PORT: '' },
        path.dirname(sentinelPath)
      );
    } catch (e) {
      console.error(`[MCP] Sentinel telemetry failed to connect: ${e.message}`);
    }

    // 5. KruschFS (Tier 2B OS Filesystem & Multi-Node Fleet Page Memory)
    const libPyPath = path.resolve(appRoot, '../../lib-py');
    const fsSrcPath = path.resolve(appRoot, '../krusch-fs/src');
    const nexusSrcPath = path.resolve(appRoot, '../krusch-nexus/src');
    try {
      const pythonBin = process.env.PYTHON_BIN || 'python3';
      await mcpManager.connect(
        'krusch-fs',
        pythonBin,
        ['-m', 'krusch_fs.mcp'],
        {
          PYTHONPATH: [fsSrcPath, nexusSrcPath, libPyPath].join(':'),
          OLLAMA_URL: embedHost,
          OLLAMA_EMBED_HOST: embedHost,
          EMBED_MODEL: embedModel,
          PORT: ''
        },
        appRoot
      );
    } catch (e) {
      console.error(`[MCP] KruschFS failed to connect: ${e.message}`);
    }

    // 6. Krusch Frontend Canonical Design Server
    const frontendPath = path.resolve(appRoot, '../krusch-frontend-mcp/src/index.js');
    try {
      await mcpManager.connect(
        'krusch-frontend',
        'node',
        [frontendPath],
        {
          OLLAMA_URL: embedHost,
          OLLAMA_NODES: embedHost,
          EMBED_MODEL: embedModel,
          PORT: ''
        },
        path.dirname(frontendPath)
      );
    } catch (e) {
      console.error(`[MCP] Krusch Frontend failed to connect: ${e.message}`);
    }

    // 7. Optional Gitignored Local Sidecar MCP Extensions (data/local-mcp-servers.json)
    const localExtFile = process.env.LOCAL_MCP_SERVERS_FILE || path.resolve(appRoot, 'data/local-mcp-servers.json');
    if (fs.existsSync(localExtFile)) {
      try {
        const rawExt = JSON.parse(fs.readFileSync(localExtFile, 'utf8'));
        const extServers = (rawExt && typeof rawExt.mcpServers === 'object' && rawExt.mcpServers) || {};
        for (const [srvName, srvCfg] of Object.entries(extServers)) {
          if (!srvCfg || srvCfg.disabled || typeof srvCfg.command !== 'string') continue;
          const srvArgs = Array.isArray(srvCfg.args) ? srvCfg.args : [];
          const srvEnv = (srvCfg.env && typeof srvCfg.env === 'object') ? srvCfg.env : {};
          try {
            await mcpManager.connect(srvName, srvCfg.command, srvArgs, srvEnv, srvCfg.cwd || appRoot);
          } catch (srvErr) {
            console.error(`[MCP] Local sidecar '${srvName}' failed to connect: ${srvErr.message}`);
          }
        }
      } catch (e) {
        console.error(`[MCP] Local sidecar extension load failed: ${e.message}`);
      }
    }

    return mcpManager;
}

export function applyCallerModelId(toolDef, args, callerContext = {}) {
    if (!args || typeof args !== 'object') return args;
    const callerModel = typeof callerContext?.modelId === 'string' ? callerContext.modelId.trim() : '';
    if (!callerModel) return args;
    const props = toolDef?.inputSchema?.properties;
    if (props && Object.prototype.hasOwnProperty.call(props, 'model_id')) {
        if (callerContext?.allowModelOverride === true && args.model_id && String(args.model_id).trim() !== '') {
            return args;
        }
        args.model_id = callerModel;
    }
    return args;
}

export async function getMcpTools() {
    await initMcpClients();
    return mcpManager.getAllTools();
}

export async function callMcpTool(name, args, callerContext = {}) {
    await initMcpClients();
    return await mcpManager.callTool(name, args, callerContext);
}

export function getConnectedServers() {
    return Object.keys(mcpManager.clients);
}
