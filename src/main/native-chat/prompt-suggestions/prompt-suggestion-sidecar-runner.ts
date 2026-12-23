import { randomUUID } from 'node:crypto'
import { tmpdir } from 'node:os'
import { planAgentBinary } from '../../../shared/agent-launch/startup/agent-command-plan'
import { isTuiAgentEnabled } from '../../../shared/agent-launch/catalog/tui-agent-selection'
import type { TuiAgent } from '../../../shared/agent-launch/catalog/tui-agent'
import type { AgentSessionRecord } from '../../../shared/agent-session/lifecycle/agent-session-record'
import type { GlobalSettings } from '../../../shared/settings/global-settings-types'
import { mergeCommandEnvironment } from '../../../shared/shell/launch/command-environment'
import { getCommitMessageAgentSpec } from '../../../shared/source-control/ai/generation/commit-message-agent-spec'
import { LOCAL_COMMIT_MESSAGE_HOST_KEY } from '../../../shared/source-control/ai/generation/commit-message-host-key'
import {
  getDiscoveredModels,
  readSourceControlAiModelChoiceForHost
} from '../../../shared/source-control/ai/settings/source-control-ai-model-selection'
import { normalizeSourceControlAiSettings } from '../../../shared/source-control/ai/settings/source-control-ai-settings'
import {
  HISTORY_CLEAN_SIDECAR_PREDICTORS,
  type PromptSuggestionPredictorConfig
} from '../../../shared/native-chat/prompt-suggestions/prompt-suggestion-predictor-config'
import {
  buildSidecarPromptSuggestionTaskPrompt,
  PROMPT_SUGGESTION_SYSTEM_INSTRUCTION,
  sanitizeSidecarPromptSuggestion
} from '../../../shared/native-chat/prompt-suggestions/prompt-suggestion-prompt'
import { runGenerationRequest } from '../../text-generation/agent-generation-request'
import {
  prepareLocalCommitMessageAgentEnv,
  type CommitMessageAgentEnvironmentResolvers
} from '../../text-generation/execution/commit-message-agent-environment'
import { managedGenerationBinary } from '../../text-generation/execution/managed-generation-binary'
import {
  findSourceControlAgentBinary,
  spawnSourceControlAgent
} from '../../text-generation/execution/source-control-agent-launch'
import { cancelLocalGeneration } from '../../text-generation/execution/source-control-generation-lanes'
import { acpLaunchSpecFor } from '../../acp/launch/acp-launch-registry'
import type { StructuredAgentSessionAdapter } from '../agent-session-wire/providers/structured-agent-session-adapter'

const MISSING_BINARY_TTL_MS = 60_000
const AUTO_FAILURE_THRESHOLD = 2
const AUTO_FAILURE_COOLDOWN_MS = 2 * 60_000

const missingBinaryCache = new Map<string, number>()
const autoPredictorBreakers = new Map<string, { failures: number; openUntil: number }>()

export type SidecarPromptSuggestionRunInput = {
  record: Pick<AgentSessionRecord, 'sessionId' | 'provider' | 'accountHome' | 'location'>
  cwd: string
  stateDirectory?: string
  conversationStateXml: string
  lastUserPrompt: string
  predictor?: PromptSuggestionPredictorConfig
  settings: Partial<
    Pick<
      GlobalSettings,
      'disabledTuiAgents' | 'agentCmdOverrides' | 'sourceControlAi' | 'commitMessageAi'
    >
  >
  generateNativeText?: StructuredAgentSessionAdapter['generateText']
  agentEnvResolvers?: CommitMessageAgentEnvironmentResolvers
  signal?: AbortSignal
  shouldExecute?: () => boolean
}

type CandidatePredictor = {
  agentId: TuiAgent
  model?: string
}

function resolveCandidates(
  config: PromptSuggestionPredictorConfig | undefined,
  disabledTuiAgents: readonly TuiAgent[] | undefined
): CandidatePredictor[] {
  if (config?.mode === 'agent') {
    return [{ agentId: config.agentId, ...(config.model ? { model: config.model } : {}) }]
  }
  return HISTORY_CLEAN_SIDECAR_PREDICTORS.filter((agentId) =>
    isTuiAgentEnabled(agentId, disabledTuiAgents)
  ).map((agentId) => ({ agentId }))
}

function resolveCliModel(
  agentId: TuiAgent,
  explicitModel: string | undefined,
  settings: Pick<GlobalSettings, 'sourceControlAi' | 'commitMessageAi'>
): string | null {
  if (explicitModel) {
    return explicitModel
  }
  if (agentId === 'claude') {
    return 'haiku'
  }
  const spec = getCommitMessageAgentSpec(agentId)
  if (!spec) {
    return null
  }
  const source = normalizeSourceControlAiSettings(
    settings.sourceControlAi,
    settings.commitMessageAi
  )
  const discovered = getDiscoveredModels(
    source,
    settings.commitMessageAi,
    LOCAL_COMMIT_MESSAGE_HOST_KEY,
    agentId
  )
  const saved = readSourceControlAiModelChoiceForHost(
    {
      selectedModelByAgent: source.selectedModelByAgent,
      selectedModelByAgentByHost: source.selectedModelByAgentByHost
    },
    LOCAL_COMMIT_MESSAGE_HOST_KEY,
    agentId
  )
  return (
    saved ?? discovered.find((m) => m.isDefault)?.id ?? discovered[0]?.id ?? spec.defaultModelId
  )
}

function resolveLowEffort(agentId: TuiAgent, modelId: string): string | undefined {
  if (agentId === 'claude' || agentId === 'codex') {
    return 'low'
  }
  const model = getCommitMessageAgentSpec(agentId)?.models.find((entry) => entry.id === modelId)
  return (
    model?.thinkingLevels?.find((level) => level.id === 'low')?.id ?? model?.defaultThinkingLevel
  )
}

export async function runSidecarPromptSuggestion(
  input: SidecarPromptSuggestionRunInput
): Promise<string | null> {
  const isAuto = input.predictor?.mode !== 'agent'
  const candidates = resolveCandidates(input.predictor, input.settings.disabledTuiAgents)
  const fullPrompt = buildSidecarPromptSuggestionTaskPrompt(input.conversationStateXml)
  const hostTag = input.record.location.wslDistro ?? 'local'

  for (const candidate of candidates) {
    if (input.signal?.aborted || input.shouldExecute?.() === false) {
      return null
    }
    const breakerKey = `${hostTag}:${candidate.agentId}`
    if (isAuto) {
      const breaker = autoPredictorBreakers.get(breakerKey)
      if (breaker && breaker.openUntil > Date.now()) {
        continue
      }
    }
    const raw = await runSingleCandidate(candidate, fullPrompt, input)
    if (raw === undefined) {
      if (isAuto && !input.signal?.aborted && input.shouldExecute?.() !== false) {
        const now = Date.now()
        const prev = autoPredictorBreakers.get(breakerKey)
        const failures =
          prev && prev.openUntil > 0 && prev.openUntil <= now ? 1 : (prev?.failures ?? 0) + 1
        autoPredictorBreakers.set(breakerKey, {
          failures,
          openUntil: failures >= AUTO_FAILURE_THRESHOLD ? now + AUTO_FAILURE_COOLDOWN_MS : 0
        })
      }
      continue
    }
    autoPredictorBreakers.delete(breakerKey)
    return sanitizeSidecarPromptSuggestion(raw, { lastUserPrompt: input.lastUserPrompt })
  }
  return null
}

/** Returns `undefined` when the candidate is unavailable so `auto` can fall through cleanly. */
async function runSingleCandidate(
  candidate: CandidatePredictor,
  fullPrompt: string,
  input: SidecarPromptSuggestionRunInput
): Promise<string | null | undefined> {
  const { agentId } = candidate
  if ((agentId === 'antigravity' || agentId === 'grok') && input.generateNativeText) {
    const predictorHome =
      input.record.provider === agentId
        ? input.record.accountHome
        : input.stateDirectory
          ? await acpLaunchSpecFor(agentId)
              ?.account.resolve({
                launchEnv: process.env,
                stateDirectory: input.stateDirectory
              })
              .catch(() => null)
          : null
    if (!predictorHome) {
      return undefined
    }
    const output = await input
      .generateNativeText({
        agent: agentId,
        accountHome: predictorHome,
        prompt: fullPrompt,
        purpose: 'prompt-suggestion',
        ...(candidate.model ? { model: candidate.model } : {}),
        signal: input.signal,
        shouldExecute: input.shouldExecute
      })
      .catch(() => null)
    if (input.signal?.aborted || input.shouldExecute?.() === false) {
      return null
    }
    return output === null ? undefined : output
  }

  const spec = getCommitMessageAgentSpec(agentId)
  if (!spec) {
    return undefined
  }
  const binaryOverride = input.settings.agentCmdOverrides?.[agentId]?.trim() || undefined
  const wslDistro = input.record.location.wslDistro || undefined
  if (!wslDistro) {
    const planned = planAgentBinary(
      spec.binary,
      binaryOverride,
      process.platform === 'win32' ? 'literal' : 'escape'
    )
    if (!planned.ok) {
      return undefined
    }
    const cacheKey = `${agentId}\0${planned.binary}\0${JSON.stringify(planned.env ?? null)}`
    const missingUntil = missingBinaryCache.get(cacheKey)
    if (missingUntil && missingUntil > Date.now()) {
      return undefined
    }
    const lookupEnv = planned.env
      ? mergeCommandEnvironment(process.env, planned.env, process.platform)
      : undefined
    const found =
      (await findSourceControlAgentBinary({
        binary: planned.binary,
        cwd: input.cwd,
        ...(lookupEnv ? { env: lookupEnv } : {}),
        useCwdForNative: false,
        signal: input.signal
      }).catch(() => null)) ??
      (!binaryOverride
        ? await managedGenerationBinary(
            agentId,
            { binary: planned.binary, ...(planned.env ? { env: planned.env } : {}) },
            { kind: 'local', cwd: tmpdir() },
            false,
            input.signal
          ).catch(() => null)
        : null)
    if (!found) {
      if (!input.signal?.aborted) {
        missingBinaryCache.set(cacheKey, Date.now() + MISSING_BINARY_TTL_MS)
      }
      return undefined
    }
    missingBinaryCache.delete(cacheKey)
  }

  const model = resolveCliModel(agentId, candidate.model, input.settings)
  if (!model) {
    return undefined
  }
  const preparedEnv = await prepareLocalCommitMessageAgentEnv(
    agentId,
    input.agentEnvResolvers,
    wslDistro ? { runtime: 'wsl', wslDistro } : { runtime: 'host' }
  )
  if (!preparedEnv.ok) {
    return undefined
  }
  if (input.signal?.aborted || input.shouldExecute?.() === false) {
    return null
  }
  const thinkingLevel = resolveLowEffort(agentId, model)
  const isClaude = agentId === 'claude'
  // Run outside the repo checkout on both native and WSL hosts so the sidecar CLI never loads project rules or MCP configs.
  const targetCwd = wslDistro ? '/tmp' : tmpdir()
  const laneId = `prompt-suggestion:${input.record.sessionId}:${randomUUID()}`
  const cancelOnAbort = (): void => {
    cancelLocalGeneration('prompt-suggestion', targetCwd, laneId)
  }
  input.signal?.addEventListener('abort', cancelOnAbort, { once: true })
  try {
    const result = await runGenerationRequest({
      params: {
        agentId,
        model,
        ...(thinkingLevel ? { thinkingLevel } : {}),
        ...(binaryOverride ? { agentCommandOverride: binaryOverride } : {})
      },
      prompt: isClaude
        ? `${input.conversationStateXml}\n\nPredicted next user message:`
        : fullPrompt,
      ...(isClaude ? { systemPrompt: PROMPT_SUGGESTION_SYSTEM_INSTRUCTION } : {}),
      target: {
        kind: 'local',
        cwd: targetCwd,
        ...(preparedEnv.env ? { env: preparedEnv.env } : {}),
        ...(wslDistro ? { wslDistro } : {}),
        laneId
      },
      operation: 'prompt-suggestion',
      spawnAgent: spawnSourceControlAgent,
      shouldExecute: () => !input.signal?.aborted && input.shouldExecute?.() !== false
    })
    if (input.signal?.aborted || input.shouldExecute?.() === false) {
      return null
    }
    if (!result.success) {
      return result.canceled ? null : undefined
    }
    return result.rawOutput
  } finally {
    input.signal?.removeEventListener('abort', cancelOnAbort)
  }
}
