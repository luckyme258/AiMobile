import type {RNLlamaOAICompatibleMessage} from 'llama.rn';

import {
  ApiCompletionParams,
  CompletionParams,
  CompletionResult,
  toApiCompletionParams,
} from '../../utils/completionTypes';

export const DEFAULT_MAX_TOKENS = 1024;
export const MAX_TOKENS_LIMIT = 2048;

export interface WireError {
  status: number;
  message: string;
  type: string;
  code: string;
}

export type WireRole = 'system' | 'user' | 'assistant' | 'tool';

/** `function.arguments` is JSON-encoded text on the wire, as OpenAI defines it. */
export interface WireToolCall {
  id: string;
  type: 'function';
  function: {name: string; arguments: string};
}

export interface WireMessage {
  role: WireRole;
  content: string;
  tool_calls?: WireToolCall[];
  tool_call_id?: string;
}

export interface ValidatedChat {
  messages: WireMessage[];
  /** The model the client named; undefined when it left the field out. */
  model: string | undefined;
  nPredict: number;
  stop: string[] | undefined;
  sampling: Partial<CompletionParams>;
  responseFormat: CompletionParams['response_format'] | undefined;
  enableThinking: boolean | undefined;
  /** SPIKE: OpenAI function tools, forwarded into the chat template. */
  tools: object[] | undefined;
  /** SPIKE: 'auto' | 'none' | 'required' | a single function name. */
  toolChoice: string | undefined;
  stream: boolean;
  includeUsage: boolean;
}

export type ValidatedChatRequest =
  | {ok: true; request: ValidatedChat}
  | {ok: false; error: WireError};

type Json = Record<string, unknown>;

const ROLES = new Set(['system', 'user', 'assistant', 'tool']);

const SAMPLING_FIELDS: [string, keyof CompletionParams][] = [
  ['temperature', 'temperature'],
  ['top_p', 'top_p'],
  ['top_k', 'top_k'],
  ['min_p', 'min_p'],
  ['seed', 'seed'],
  ['frequency_penalty', 'penalty_freq'],
  ['presence_penalty', 'penalty_present'],
  ['repeat_penalty', 'penalty_repeat'],
];

class RequestError extends Error {
  constructor(
    message: string,
    readonly code: 'invalid_request' | 'unsupported_parameter',
  ) {
    super(message);
  }
}

const isObject = (value: unknown): value is Json =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const isPresent = (value: unknown) => value !== undefined && value !== null;

function unsupported(name: string): never {
  throw new RequestError(`${name} is not supported`, 'unsupported_parameter');
}

function invalid(message: string): never {
  throw new RequestError(message, 'invalid_request');
}

function rejectUnsupported(body: Json) {
  // SPIKE: tools / tool_choice are now passed through to the engine for the
  // minimal tool-calling closed-loop test. Image parts, n>1 and logprobs stay
  // rejected. Revert this block after the spike.
  if (isPresent(body.n) && body.n !== 1) {
    unsupported('n');
  }
  if (body.logprobs === true) {
    unsupported('logprobs');
  }
}

function messageContent(content: unknown): string {
  if (typeof content === 'string') {
    return content;
  }
  if (!Array.isArray(content)) {
    invalid('message content must be a string or an array of parts');
  }
  return content
    .map(part => {
      if (!isObject(part) || part.type !== 'text') {
        unsupported('non-text content parts');
      }
      if (typeof part.text !== 'string') {
        invalid('text parts need a string text');
      }
      return part.text;
    })
    .join('');
}

/**
 * One tool call as llama.rn / OpenAI accept it. An arguments object is
 * stringified rather than rejected: chat templates render `arguments` as text,
 * and several clients send the object form.
 */
function toolCallOf(call: unknown): WireToolCall {
  if (!isObject(call)) {
    invalid('each tool call must be an object');
  }
  if (typeof call.id !== 'string' || call.id.length === 0) {
    invalid('each tool call needs a string id');
  }
  const fn = call.function;
  if (!isObject(fn) || typeof fn.name !== 'string' || fn.name.length === 0) {
    invalid('each tool call needs function.name');
  }
  const args = fn.arguments;
  let encoded: string;
  if (typeof args === 'string') {
    encoded = args;
  } else if (isObject(args)) {
    encoded = JSON.stringify(args);
  } else {
    invalid('function.arguments must be a JSON string or an object');
  }
  return {
    id: call.id,
    type: 'function',
    function: {name: fn.name, arguments: encoded},
  };
}

function toolCallsOf(value: unknown): WireToolCall[] | undefined {
  if (!isPresent(value)) {
    return undefined;
  }
  if (!Array.isArray(value)) {
    invalid('tool_calls must be an array');
  }
  return value.length === 0 ? undefined : value.map(toolCallOf);
}

/**
 * `tool` messages carry the outcome of a call and must name it with
 * `tool_call_id`; an assistant turn that called tools may have empty content.
 * Everything else is dropped, so a client cannot smuggle stray fields into the
 * chat template.
 */
function toMessage(message: unknown): WireMessage {
  if (!isObject(message) || !ROLES.has(message.role as string)) {
    invalid('each message needs a role of system, user, assistant or tool');
  }
  const role = message.role as WireRole;
  if (role !== 'assistant' && isPresent(message.tool_calls)) {
    invalid('tool_calls belong on assistant messages');
  }
  const toolCalls =
    role === 'assistant' ? toolCallsOf(message.tool_calls) : undefined;

  let content: string;
  if (isPresent(message.content)) {
    content = messageContent(message.content);
  } else if (role === 'assistant') {
    content = '';
  } else {
    invalid('message content must be a string or an array of parts');
  }

  const built: WireMessage = {role, content};
  if (toolCalls !== undefined && toolCalls.length > 0) {
    built.tool_calls = toolCalls;
  }
  if (role === 'tool') {
    const callId = message.tool_call_id;
    if (typeof callId !== 'string' || callId.length === 0) {
      invalid('tool messages need a string tool_call_id');
    }
    built.tool_call_id = callId;
  }
  return built;
}

function toMessages(messages: unknown): WireMessage[] {
  if (!Array.isArray(messages) || messages.length === 0) {
    invalid('messages must be a non-empty array');
  }
  return messages.map(toMessage);
}

/** Absent is fine (the served model is used); a wrong type is not. */
function modelName(value: unknown): string | undefined {
  if (!isPresent(value)) {
    return undefined;
  }
  if (typeof value !== 'string' || value.length === 0) {
    invalid('model must be a non-empty string');
  }
  return value;
}

function finiteOrAbsent(body: Json, name: string): number | undefined {
  const value = body[name];
  if (!isPresent(value)) {
    return undefined;
  }
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    invalid(`${name} must be a number`);
  }
  return value;
}

function maxTokens(body: Json): number {
  const requested =
    finiteOrAbsent(body, 'max_completion_tokens') ??
    finiteOrAbsent(body, 'max_tokens');
  if (requested === undefined || requested <= 0) {
    return DEFAULT_MAX_TOKENS;
  }
  return Math.min(MAX_TOKENS_LIMIT, Math.max(1, Math.floor(requested)));
}

function clientStop(stop: unknown): string[] | undefined {
  if (!isPresent(stop)) {
    return undefined;
  }
  const requested = typeof stop === 'string' ? [stop] : stop;
  if (
    !Array.isArray(requested) ||
    requested.some(word => typeof word !== 'string')
  ) {
    invalid('stop must be a string or an array of strings');
  }
  return requested as string[];
}

function sampling(body: Json): Partial<CompletionParams> {
  const fields: Json = {};
  for (const [name, key] of SAMPLING_FIELDS) {
    const value = finiteOrAbsent(body, name);
    if (value !== undefined) {
      fields[key] = value;
    }
  }
  return fields as Partial<CompletionParams>;
}

function requestedThinking(body: Json): boolean | undefined {
  const kwargs = body.chat_template_kwargs;
  if (isObject(kwargs) && typeof kwargs.enable_thinking === 'boolean') {
    return kwargs.enable_thinking;
  }
  return undefined;
}

/**
 * SPIKE: OpenAI function tools. Kept structurally validated here — an entry
 * without a function name would make the Jinja template render garbage.
 */
function toolsOf(body: Json): object[] | undefined {
  const tools = body.tools;
  if (!isPresent(tools)) {
    return undefined;
  }
  if (!Array.isArray(tools)) {
    invalid('tools must be an array');
  }
  for (const tool of tools) {
    if (!isObject(tool)) {
      invalid('each tool must be an object');
    }
    const fn = tool.function;
    if (!isObject(fn) || typeof fn.name !== 'string') {
      invalid('each tool needs function.name');
    }
  }
  return tools as object[];
}

/** SPIKE: llama.rn takes a single string; a pinned tool collapses to its name. */
function toolChoiceOf(body: Json): string | undefined {
  const choice = body.tool_choice;
  if (!isPresent(choice)) {
    return undefined;
  }
  if (typeof choice === 'string') {
    return choice;
  }
  if (isObject(choice)) {
    const fn = choice.function;
    if (isObject(fn) && typeof fn.name === 'string') {
      return fn.name;
    }
  }
  invalid('tool_choice must be a string or a function reference');
}

/**
 * Checks an OpenAI chat-completion body without reading any app state. Fields
 * the server cannot honour are rejected, not dropped, so a client never
 * mistakes an ignored tool or image for a model that declined it.
 */
export function validateChatRequest(body: unknown): ValidatedChatRequest {
  try {
    if (!isObject(body)) {
      invalid('request body must be a JSON object');
    }
    rejectUnsupported(body);
    const streamOptions = body.stream_options;
    return {
      ok: true,
      request: {
        messages: toMessages(body.messages),
        model: modelName(body.model),
        nPredict: maxTokens(body),
        stop: clientStop(body.stop),
        sampling: sampling(body),
        responseFormat: isObject(body.response_format)
          ? (body.response_format as CompletionParams['response_format'])
          : undefined,
        enableThinking: requestedThinking(body),
        tools: toolsOf(body),
        toolChoice: toolChoiceOf(body),
        stream: body.stream === true,
        includeUsage:
          isObject(streamOptions) && streamOptions.include_usage === true,
      },
    };
  } catch (error) {
    if (error instanceof RequestError) {
      return {
        ok: false,
        error: {
          status: 400,
          message: error.message,
          type: 'invalid_request_error',
          code: error.code,
        },
      };
    }
    throw error;
  }
}

export function buildChatParams(
  chat: ValidatedChat,
  base: CompletionParams,
  stopWords: string[] = [],
): ApiCompletionParams {
  const params: CompletionParams = {
    ...base,
    // Wire messages are already normalised to what the template understands;
    // the cast covers only llama.rn's narrower tool-call typing.
    messages: chat.messages as unknown as RNLlamaOAICompatibleMessage[],
    n_predict: chat.nPredict,
    stop: chat.stop ? [...new Set([...stopWords, ...chat.stop])] : stopWords,
    ...chat.sampling,
  };
  if (chat.responseFormat) {
    params.response_format = chat.responseFormat;
  }
  // SPIKE: the tool definitions must reach the chat template, which is where
  // llama.rn injects them (llama-chat / Jinja formatting), not the sampler.
  if (chat.tools && chat.tools.length > 0) {
    params.tools = chat.tools;
  }
  if (chat.toolChoice) {
    params.tool_choice = chat.toolChoice;
  }
  const enableThinking = chat.enableThinking ?? base.enable_thinking;

  const apiParams = toApiCompletionParams(params);
  apiParams.reasoning_format = 'auto';
  if (enableThinking !== undefined) {
    apiParams.enable_thinking = enableThinking;
    apiParams.chat_template_kwargs = {
      ...apiParams.chat_template_kwargs,
      enable_thinking: enableThinking,
    };
  }
  return apiParams;
}

export interface CompletionIds {
  id: string;
  /** Unix seconds at request start. */
  created: number;
  model: string;
}

export function newCompletionIds(
  model: string,
  now: number = Date.now(),
): CompletionIds {
  const random = Math.random().toString(36).slice(2, 14);
  return {id: `chatcmpl-${random}`, created: Math.floor(now / 1000), model};
}

export function finishReason(
  result: CompletionResult,
): 'length' | 'stop' | 'tool_calls' {
  if (result.tool_calls && result.tool_calls.length > 0) {
    return 'tool_calls';
  }
  return result.stopped_limit || result.context_full ? 'length' : 'stop';
}

export function usageOf(result: CompletionResult) {
  const promptTokens = result.tokens_evaluated ?? 0;
  const completionTokens = result.tokens_predicted ?? 0;
  return {
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    total_tokens: promptTokens + completionTokens,
  };
}

export function toCompletion(result: CompletionResult, ids: CompletionIds) {
  const message: Record<string, unknown> = {
    role: 'assistant',
    content: result.content ?? result.text,
  };
  if (result.reasoning_content) {
    message.reasoning_content = result.reasoning_content;
  }
  if (result.tool_calls && result.tool_calls.length > 0) {
    message.tool_calls = result.tool_calls;
  }
  return {
    id: ids.id,
    object: 'chat.completion',
    created: ids.created,
    model: ids.model,
    choices: [
      {
        index: 0,
        message,
        finish_reason: finishReason(result),
      },
    ],
    usage: usageOf(result),
  };
}

export interface ChunkDelta {
  role?: 'assistant';
  content?: string;
  reasoning_content?: string;
  tool_calls?: CompletionResult['tool_calls'];
}

export function toChunk(delta: ChunkDelta, ids: CompletionIds) {
  return {
    id: ids.id,
    object: 'chat.completion.chunk',
    created: ids.created,
    model: ids.model,
    choices: [{index: 0, delta, finish_reason: null}],
  };
}

export function toFinalChunk(
  result: CompletionResult,
  ids: CompletionIds,
  includeUsage: boolean,
) {
  return {
    id: ids.id,
    object: 'chat.completion.chunk',
    created: ids.created,
    model: ids.model,
    choices: [{index: 0, delta: {}, finish_reason: finishReason(result)}],
    ...(includeUsage ? {usage: usageOf(result)} : {}),
  };
}

export function errorBody(error: Omit<WireError, 'status'>) {
  return {
    error: {message: error.message, type: error.type, code: error.code},
  };
}
