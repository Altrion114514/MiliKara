import { create } from 'zustand';
import type { RuntimeNotice, RuntimeNoticeState } from './types';

/**
 * Local inbox for structured backend runtime notices.
 *
 * Pollers only feed successful job/task snapshots into this module.  An
 * acknowledgement is local to this browser profile: it never cancels, edits
 * or re-submits a task.  Identical snapshots are coalesced by
 * (owner kind, owner id, notice id), so polling and page reloads cannot bring
 * an acknowledged reminder back.
 */

export type RuntimeNoticeOwnerKind = 'job' | 'task';
export type RuntimeNoticeOwnerStatus =
  | 'preparing' | 'queued' | 'running' | 'waiting'
  | 'succeeded' | 'failed' | 'cancelled' | 'interrupted';

interface RuntimeNoticeOrder {
  revision?: number;
  sequence?: number;
}

export interface PendingRuntimeNotice {
  key: string;
  ownerKind: RuntimeNoticeOwnerKind;
  ownerId: string;
  notice: RuntimeNotice;
  /** Overall owner lifecycle, kept separate from the attempt notice. */
  ownerStatus?: RuntimeNoticeOwnerStatus;
  /** Optional bounded/sanitized context supplied with a successful snapshot. */
  ownerLabel?: string;
  operationLabel?: string;
  /** Safe backend owner identifier used only to distinguish concurrent work. */
  ownerReference?: string;
  order?: RuntimeNoticeOrder;
}

interface RuntimeNoticeStore {
  /** Insertion-ordered display queue. */
  pending: Map<string, PendingRuntimeNotice>;
  /** Acknowledgements for this page lifetime (also mirrored to localStorage). */
  acked: Set<string>;
  /**
   * Owners whose server-side job disappeared.  This local terminal verdict
   * keeps an already in-flight successful snapshot from reopening their
   * interrupted notices or overwriting their terminal owner state.
   */
  locallyInterruptedOwners: Set<string>;
}

const ROCM_NOTICE_KINDS: ReadonlySet<string> = new Set(['rocm_cpu_fallback', 'rocm_fallback']);
const ACK_STORAGE_PREFIX = 'mili.runtime-notice.ack.v1:';
const RUNTIME_NOTICE_STATES: ReadonlySet<string> = new Set([
  'pending', 'active', 'fallback', 'running', 'resolved',
  'succeeded', 'failed', 'cancelled', 'dismissed', 'superseded',
]);

export const useRuntimeNotices = create<RuntimeNoticeStore>()(() => ({
  pending: new Map(),
  acked: new Set(),
  locallyInterruptedOwners: new Set(),
}));

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function text(value: unknown): string {
  return typeof value === 'string' ? value.trim() : '';
}

function hasOwn(record: object, key: PropertyKey): boolean {
  return Object.prototype.hasOwnProperty.call(record, key);
}

/** Normalize only documented owner statuses; never infer one from an error string. */
export function normalizeRuntimeNoticeOwnerStatus(value: unknown): RuntimeNoticeOwnerStatus | null {
  const status = text(value).toLowerCase();
  switch (status) {
    case 'preparing':
    case 'queued':
    case 'running':
    case 'waiting':
    case 'succeeded':
    case 'failed':
    case 'cancelled':
    case 'interrupted':
      return status;
    case 'canceled':
      return 'cancelled';
    default:
      return null;
  }
}

function ownerStatusRank(status: RuntimeNoticeOwnerStatus): number {
  if (status === 'succeeded' || status === 'failed' || status === 'cancelled' || status === 'interrupted') return 2;
  if (status === 'running' || status === 'waiting') return 1;
  return 0;
}

export function isTerminalRuntimeNoticeOwnerStatus(status: RuntimeNoticeOwnerStatus | null): boolean {
  return Boolean(status && ownerStatusRank(status) === 2);
}

/**
 * Merge a snapshot's owner state without allowing an old in-flight poll to
 * reopen or downgrade an already-terminated owner.  A terminal state never
 * flips to a conflicting terminal state from a replay; genuinely different
 * attempts have different notice ids.
 */
function mergeOwnerStatus(
  previous: RuntimeNoticeOwnerStatus | undefined,
  incoming: RuntimeNoticeOwnerStatus | null,
  newerSnapshot: boolean,
): RuntimeNoticeOwnerStatus | undefined {
  if (!incoming) return previous;
  if (!previous) return incoming;
  if (previous === incoming) return previous;
  const prevRank = ownerStatusRank(previous);
  const nextRank = ownerStatusRank(incoming);
  // A terminal owner snapshot may only be replaced by a genuinely newer
  // snapshot (for example a corrected/overall failed result for a later
  // attempt).  Replayed old successes must not outlive newer failures, and
  // a newer terminal status must not be stuck behind an old success forever.
  if (prevRank === 2 && nextRank === 2) return newerSnapshot ? incoming : previous;
  if (nextRank < prevRank) return newerSnapshot ? incoming : previous;
  return incoming;
}

/**
 * Safe, bounded display label for an optional task name/operation supplied by
 * a trusted structured field.  Control/bidi characters and path/URL-shaped
 * values are omitted rather than echoed into the alert.
 */
export function safeRuntimeNoticeLabel(value: unknown, maxCodePoints = 80): string | null {
  if (typeof value !== 'string') return null;
  // Labels are optional display context, never a log dump.  Reject clear
  // traceback/stack-frame shapes before whitespace normalization would fold
  // them into something that looks like an ordinary task name.
  if (
    /Traceback \(most recent call last\)|\bFile\s+"[^"\r\n]+",\s+line\s+\d+|\bat\s+\S+:\d+:\d+\b|^\s*[A-Za-z_$][\w.$]*(?:Error|Exception)(?::|\s+at\b)/m
      .test(value)
  ) return null;
  const label = value
    .replace(/[\u0000-\u001f\u007f-\u009f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!label) return null;
  if (/[\\/]/.test(label) || /^[a-z]:/i.test(label) || label.includes('://')) return null;
  const chars = Array.from(label);
  const limit = Math.max(1, Math.min(200, Math.trunc(maxCodePoints)));
  return chars.length > limit ? `${chars.slice(0, limit).join('')}…` : label;
}

const OPERATION_LABELS: Record<string, string> = {
  align: '对齐',
  alignment: '对齐',
  '对齐': '对齐',
  separate: '人声分离',
  separation: '人声分离',
  '人声分离': '人声分离',
  calibrate: '首音校准',
  calibration: '首音校准',
  '首音校准': '首音校准',
  readings: '听音识别',
  audio_readings: '听音识别',
  asr: '听音识别',
  transcribe: '听音识别',
  '听音识别': '听音识别',
  mix: '混音导出',
  mixdown: '混音导出',
  export: '导出',
  '导出': '导出',
  video: '视频生成',
  '视频生成': '视频生成',
  'audio-readings': '听音注音',
  'asr-download': '下载语音识别模型',
  'asr-import': '导入本地模型',
  'separation-range-preview': '局部二次分离',
  'separation-range-apply': '应用局部分离结果',
  'line-reseparate': '逐行人声分离',
  ai: 'AI 注音',
  burn: '字幕烧录',
  // Pipeline task modes describe the kind of production task.  A task name
  // is still optional; these labels never stand in for a missing file name.
  lrc: 'LRC 增强制作',
  plain: '普通歌曲制作',
};

/** Map known backend operation codes; unknown codes are never echoed raw. */
export function runtimeNoticeOperationLabel(value: unknown): string | null {
  const raw = text(value);
  if (!raw) return null;
  const mapped = OPERATION_LABELS[raw.toLowerCase()];
  if (mapped) return mapped;
  // A human-readable backend operation label may be shown only when it is
  // bounded/safe and does not look like an internal code or identifier.
  if (/^[a-z0-9_.:-]+$/i.test(raw)) return null;
  return safeRuntimeNoticeLabel(raw);
}

function positiveAttempt(value: unknown): number | undefined {
  const number = typeof value === 'number'
    ? value
    : typeof value === 'string' && /^\d+$/.test(value.trim()) ? Number(value.trim()) : NaN;
  if (!Number.isSafeInteger(number) || number < 1 || number > 1_000_000) return undefined;
  return number;
}

/**
 * Backend owner ids are stable opaque identifiers (for example `t_…` or
 * `job-…`).  Display one only when it is a bounded identifier token, never a
 * path, URL, traceback or free-form sentence.
 */
function safeRuntimeNoticeIdentifier(value: unknown): string | undefined {
  if (typeof value !== 'string') return undefined;
  const id = value.trim();
  if (!id || id.length > 96) return undefined;
  return /^[A-Za-z0-9][A-Za-z0-9_.:-]*$/.test(id) ? id : undefined;
}

function orderCounter(value: unknown): number | undefined {
  const number = typeof value === 'number'
    ? value
    : typeof value === 'string' && /^\d+$/.test(value.trim()) ? Number(value.trim()) : NaN;
  return Number.isSafeInteger(number) && number >= 0 ? number : undefined;
}

function firstOrderCounter(record: Record<string, unknown>, keys: readonly string[]): number | undefined {
  for (const key of keys) {
    if (!hasOwn(record, key)) continue;
    const counter = orderCounter(record[key]);
    if (counter !== undefined) return counter;
  }
  return undefined;
}

/** Read optional explicit monotonic notice ordering fields. */
function extractNoticeOrder(raw: Record<string, unknown>): RuntimeNoticeOrder {
  const meta = isRecord(raw.meta) ? raw.meta : {};
  const sequence = firstOrderCounter(raw, ['sequence', 'seq', 'notice_sequence'])
    ?? firstOrderCounter(meta, ['sequence', 'seq', 'notice_sequence']);
  const revision = firstOrderCounter(raw, ['revision', 'notice_revision'])
    ?? firstOrderCounter(meta, ['revision', 'notice_revision']);
  const order: RuntimeNoticeOrder = {};
  if (sequence !== undefined) order.sequence = sequence;
  if (revision !== undefined) order.revision = revision;
  return order;
}

function hasNoticeOrder(order: RuntimeNoticeOrder | undefined): boolean {
  return Boolean(order && (order.sequence !== undefined || order.revision !== undefined));
}

/** Preserve a counter that a partial newer payload did not repeat. */
function mergeNoticeOrder(
  previous: RuntimeNoticeOrder | undefined,
  incoming: RuntimeNoticeOrder,
): RuntimeNoticeOrder | undefined {
  if (!hasNoticeOrder(incoming)) return previous;
  if (!hasNoticeOrder(previous)) return incoming;
  const sequence = incoming.sequence ?? previous?.sequence;
  const revision = incoming.revision ?? previous?.revision;
  const merged: RuntimeNoticeOrder = {};
  if (sequence !== undefined) merged.sequence = sequence;
  if (revision !== undefined) merged.revision = revision;
  return merged;
}

/** Positive means incoming is newer.  Both fields are monotonic when present. */
function compareNoticeOrder(incoming: RuntimeNoticeOrder, existing: RuntimeNoticeOrder): number | null {
  const sequenceCompare = incoming.sequence !== undefined && existing.sequence !== undefined
    && incoming.sequence !== existing.sequence
    ? (incoming.sequence > existing.sequence ? 1 : -1)
    : null;
  const revisionCompare = incoming.revision !== undefined && existing.revision !== undefined
    && incoming.revision !== existing.revision
    ? (incoming.revision > existing.revision ? 1 : -1)
    : null;
  // Both fields are monotonic. A payload where one advances while the other
  // regresses is mixed/stale evidence and must not replace either field.
  if (sequenceCompare !== null && revisionCompare !== null && sequenceCompare !== revisionCompare) return -1;
  if (sequenceCompare !== null) return sequenceCompare;
  if (revisionCompare !== null) return revisionCompare;
  const sharesSequence = incoming.sequence !== undefined && existing.sequence !== undefined;
  const sharesRevision = incoming.revision !== undefined && existing.revision !== undefined;
  // `revision` and `sequence` are independent counters.  When a partial
  // update supplies only the counter not seen before, merge it without
  // comparing its numeric value to the other counter.
  if (!sharesSequence && !sharesRevision) return null;
  return 0;
}

function comparableTimestamp(value: unknown): number | null {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value !== 'string' || !value.trim()) return null;
  const trimmed = value.trim();
  if (/^-?\d+(?:\.\d+)?$/.test(trimmed)) {
    const numeric = Number(trimmed);
    return Number.isFinite(numeric) ? numeric : null;
  }
  const parsed = Date.parse(trimmed);
  return Number.isFinite(parsed) ? parsed : null;
}

/**
 * Old/unknown notification states must not be presented as a successful
 * fallback.  Transport values are normalized to the documented set; an
 * unknown initial state is treated as active.
 */
export function normalizeRuntimeNoticeState(value: unknown, fallback: RuntimeNoticeState = 'active'): RuntimeNoticeState {
  const normalized = text(value).toLowerCase();
  const candidate = normalized === 'canceled' ? 'cancelled' : normalized;
  return RUNTIME_NOTICE_STATES.has(candidate) ? candidate as RuntimeNoticeState : fallback;
}

function metaOutcome(meta: Record<string, unknown> | undefined): RuntimeNoticeState | null {
  if (!meta) return null;
  // Read-only structured hints accepted when the generic lifecycle state is
  // `resolved`; unrecognized values deliberately remain neutral.
  for (const field of ['outcome', 'result', 'status', 'final_status']) {
    const value = text(meta[field]).toLowerCase();
    if (['succeeded', 'success', 'completed', 'ok', 'passed', 'fallback_succeeded'].includes(value)) return 'succeeded';
    if (['failed', 'failure', 'error', 'errored'].includes(value)) return 'failed';
    if (['cancelled', 'canceled'].includes(value)) return 'cancelled';
  }
  return null;
}

/**
 * Resolve the presentation lifecycle from the notice's own wire state.  The
 * owner task/job lifecycle is displayed separately: a completed task must
 * never rewrite a pending/running/failed fallback reminder into success.
 * `ownerStatus` remains an ignored compatibility parameter for callers/tests
 * using the previous signature.
 */
export function runtimeNoticeDisplayState(
  noticeState: RuntimeNoticeState,
  _ownerStatus?: unknown,
  meta?: Record<string, unknown>,
): RuntimeNoticeState {
  if (noticeState === 'dismissed' || noticeState === 'superseded') return noticeState;
  if (noticeState === 'resolved') return metaOutcome(meta) ?? 'resolved';
  return noticeState;
}

function noticeProgressRank(state: RuntimeNoticeState): number {
  switch (state) {
    case 'pending': return 0;
    case 'active':
    case 'fallback':
    case 'running': return 1;
    case 'resolved': return 2;
    case 'succeeded':
    case 'failed':
    case 'cancelled': return 3;
    case 'dismissed':
    case 'superseded': return 4;
    default: return 1;
  }
}

function isWithdrawnState(state: RuntimeNoticeState): boolean {
  return state === 'dismissed' || state === 'superseded';
}

/** Closed notice lifecycles that must never reopen to an in-progress state. */
function isTerminalNoticeState(state: RuntimeNoticeState): boolean {
  return state === 'resolved'
    || state === 'succeeded'
    || state === 'failed'
    || state === 'cancelled'
    || isWithdrawnState(state);
}

function runtimeNoticeOwnerKey(ownerKind: RuntimeNoticeOwnerKind, ownerId: string): string {
  return `${ownerKind}:${encodeURIComponent(ownerId)}`;
}

export function runtimeNoticeKey(ownerKind: RuntimeNoticeOwnerKind, ownerId: string, noticeId: string): string {
  return `${runtimeNoticeOwnerKey(ownerKind, ownerId)}:${encodeURIComponent(noticeId)}`;
}

export function runtimeNoticeAckStorageKey(key: string): string {
  return ACK_STORAGE_PREFIX + key;
}

function isStoredAcknowledged(key: string): boolean {
  try {
    const storage = globalThis.localStorage;
    if (!storage) return false;
    const stored = storage.getItem(runtimeNoticeAckStorageKey(key));
    return stored !== null && stored !== undefined;
  } catch {
    // Storage can be disabled; acknowledgements still live in memory.
    return false;
  }
}

function persistAcknowledgement(key: string): void {
  try {
    globalThis.localStorage?.setItem(runtimeNoticeAckStorageKey(key), '1');
  } catch {
    // Local acknowledgement must still work when storage is unavailable/full.
  }
}

function deepEqual(a: unknown, b: unknown, depth = 0): boolean {
  if (Object.is(a, b)) return true;
  if (depth > 32 || typeof a !== 'object' || typeof b !== 'object' || a === null || b === null) return false;
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    return a.every((item, index) => deepEqual(item, b[index], depth + 1));
  }
  const ak = Object.keys(a);
  const bk = Object.keys(b);
  if (ak.length !== bk.length) return false;
  return ak.every((key) => (
    Object.prototype.hasOwnProperty.call(b, key)
    && deepEqual((a as Record<string, unknown>)[key], (b as Record<string, unknown>)[key], depth + 1)
  ));
}

function sameRuntimeNotice(a: RuntimeNotice, b: RuntimeNotice): boolean {
  return a.id === b.id
    && a.kind === b.kind
    && a.stage === b.stage
    && a.reason === b.reason
    && a.message === b.message
    && a.state === b.state
    && (a.terminal_reason || '') === (b.terminal_reason || '')
    && Object.is(a.created_at, b.created_at)
    && Object.is(a.updated_at, b.updated_at)
    && deepEqual(a.meta, b.meta);
}

function normalizeTimestamp(value: unknown): number | string | undefined {
  if (typeof value === 'number') return Number.isFinite(value) ? value : undefined;
  if (typeof value === 'string' && value.trim()) return value;
  return undefined;
}

interface ParsedOwnerContext {
  ownerLabel?: string;
  operationLabel?: string;
}

/** Fifth-argument snapshot context: only structured, safe display labels. */
function parseOwnerContext(value: unknown): ParsedOwnerContext {
  if (typeof value === 'string') {
    const ownerLabel = safeRuntimeNoticeLabel(value);
    return ownerLabel ? { ownerLabel } : {};
  }
  if (!isRecord(value)) return {};
  const ownerLabel = safeRuntimeNoticeLabel(
    value.task_name ?? value.taskName ?? value.label ?? value.name ?? value.title,
  );
  const operationLabel = runtimeNoticeOperationLabel(
    value.operation_name ?? value.operationName ?? value.operation
      ?? value.task_type ?? value.taskType ?? value.kind ?? value.mode ?? value.task_mode,
  );
  const context: ParsedOwnerContext = {};
  if (ownerLabel) context.ownerLabel = ownerLabel;
  if (operationLabel) context.operationLabel = operationLabel;
  return context;
}

const OWNER_CONTEXT_META_KEYS = [
  'task_name', 'taskName', 'task_label', 'taskLabel', 'owner_name',
  'operation', 'operation_name', 'operationName', 'job_kind', 'task_type', 'taskType',
  'attempt', 'attempt_index', 'attemptIndex',
] as const;

/** Validate one wire entry; malformed/foreign notices are ignored. */
function normalizeRuntimeNotice(
  raw: unknown,
  previous: RuntimeNotice | undefined,
): RuntimeNotice | null {
  if (!isRecord(raw)) return null;
  const id = text(raw.id);
  const kind = text(raw.kind);
  if (!id || !ROCM_NOTICE_KINDS.has(kind)) return null;

  // stage_key/phase/error_summary are legacy read-only aliases.  Current
  // payloads use stage/message directly.
  const stage = text(raw.stage) || text(raw.stage_key) || text(raw.phase) || previous?.stage || '';
  const message = text(raw.message) || text(raw.error_summary) || previous?.message || '';
  const reason = text(raw.reason) || previous?.reason || text(raw.phase) || '';
  const wireState = normalizeRuntimeNoticeState(raw.state, previous?.state ?? 'active');
  const terminalReason = text(raw.terminal_reason)
    || (isRecord(raw.meta) ? text(raw.meta.terminal_reason) : '')
    || previous?.terminal_reason
    || '';
  const createdAt = normalizeTimestamp(raw.created_at) ?? previous?.created_at;
  const updatedAt = normalizeTimestamp(raw.updated_at) ?? previous?.updated_at;

  let incomingMeta: Record<string, unknown> | undefined;
  if (isRecord(raw.meta)) incomingMeta = { ...raw.meta };
  // Legacy occurrence_count is cumulative metadata, not a new notification.
  else if (typeof raw.occurrence_count === 'number' && Number.isFinite(raw.occurrence_count)) {
    incomingMeta = { occurrence_count: raw.occurrence_count };
  }
  for (const key of OWNER_CONTEXT_META_KEYS) {
    if (!hasOwn(raw, key) || raw[key] === undefined) continue;
    if (!incomingMeta) incomingMeta = {};
    if (incomingMeta[key] === undefined) incomingMeta[key] = raw[key];
  }
  let meta: Record<string, unknown> | undefined;
  if (incomingMeta && previous?.meta) meta = { ...previous.meta, ...incomingMeta };
  else if (incomingMeta) meta = { ...incomingMeta };
  else if (previous?.meta) meta = previous.meta;

  const notice: RuntimeNotice = {
    id,
    kind,
    stage,
    reason,
    message,
    state: runtimeNoticeDisplayState(wireState, undefined, meta),
  };
  if (terminalReason) notice.terminal_reason = terminalReason;
  if (meta !== undefined) notice.meta = meta;
  if (createdAt !== undefined) notice.created_at = createdAt;
  if (updatedAt !== undefined) notice.updated_at = updatedAt;
  return previous && sameRuntimeNotice(previous, notice) ? previous : notice;
}

function shouldReplaceNotice(
  existing: PendingRuntimeNotice,
  raw: Record<string, unknown>,
  notice: RuntimeNotice,
  incomingOrder: RuntimeNoticeOrder,
): boolean {
  if (existing.notice === notice) return true;
  const wasWithdrawn = isWithdrawnState(existing.notice.state);
  const isWithdrawn = isWithdrawnState(notice.state);
  if (wasWithdrawn && !isWithdrawn) return false;
  // Terminal outcomes are irreversible for one owner+notice id: even a higher
  // explicit revision/sequence must not reopen failed/resolved/cancelled as
  // pending/active/running/fallback.  Same-state updates and terminal
  // refinements remain allowed below.
  if (isTerminalNoticeState(existing.notice.state) && !isTerminalNoticeState(notice.state)) return false;

  const explicitCompare = hasNoticeOrder(incomingOrder) && hasNoticeOrder(existing.order)
    ? compareNoticeOrder(incomingOrder, existing.order as RuntimeNoticeOrder)
    : null;
  if (explicitCompare !== null) return explicitCompare > 0;

  // Once an explicit order has been observed, an unversioned replay may only
  // advance the lifecycle, never reopen, regress or reshape the message.
  if (hasNoticeOrder(existing.order)) {
    return noticeProgressRank(notice.state) > noticeProgressRank(existing.notice.state);
  }

  const incomingTime = comparableTimestamp(raw.updated_at) ?? comparableTimestamp(raw.created_at);
  const existingTime = comparableTimestamp(existing.notice.updated_at) ?? comparableTimestamp(existing.notice.created_at);
  if (incomingTime !== null && existingTime !== null && incomingTime < existingTime) return false;

  const previousRank = noticeProgressRank(existing.notice.state);
  const nextRank = noticeProgressRank(notice.state);
  if (nextRank < previousRank) return false;
  // Conflicting terminal outcomes (including withdrawn variants) without a
  // newer timestamp/revision are ambiguity, not permission to replace truth.
  if (nextRank === previousRank && notice.state !== existing.notice.state
    && (nextRank === 3 || nextRank === 4 || isWithdrawnState(notice.state))) {
    return incomingTime !== null && existingTime !== null && incomingTime > existingTime;
  }
  return true;
}

/**
 * Ingest one already-successful job/task snapshot.  New notices join the
 * FIFO queue; updates merge in place without moving or re-toasting a reminder.
 * Owned by ownerKind+ownerId, so identical notice ids on other tasks stay
 * independent.  Replaying a dismissed or older snapshot is a no-op.
 */
export function ingestRuntimeNotices(
  ownerKind: RuntimeNoticeOwnerKind,
  ownerId: string,
  notices: unknown,
  ownerStatus?: unknown,
  ownerContext?: unknown,
): void {
  if (typeof ownerId !== 'string' || !Array.isArray(notices)) return;
  const cleanOwnerId = ownerId.trim();
  if (!cleanOwnerId) return;
  // A disappeared owner has already been locally settled as interrupted.
  // Successful snapshots already in flight/replayed afterwards are stale;
  // they must not reopen a notice, restore a running label, or replace a
  // terminal result.  A fresh owner/attempt has a different id.
  if (useRuntimeNotices.getState().locallyInterruptedOwners.has(
    runtimeNoticeOwnerKey(ownerKind, cleanOwnerId),
  )) return;

  let nextPending: Map<string, PendingRuntimeNotice> | null = null;
  const context = parseOwnerContext(ownerContext);
  const incomingOwnerStatus = normalizeRuntimeNoticeOwnerStatus(ownerStatus);
  for (const raw of notices) {
    if (!isRecord(raw) || !ROCM_NOTICE_KINDS.has(text(raw.kind))) continue;
    const noticeId = text(raw.id);
    if (!noticeId) continue;
    const key = runtimeNoticeKey(ownerKind, cleanOwnerId, noticeId);
    const state = useRuntimeNotices.getState();
    if (state.acked.has(key) || isStoredAcknowledged(key)) continue;

    const existing = (nextPending ?? state.pending).get(key);
    const incomingOrder = extractNoticeOrder(raw);
    const explicitCompare = existing && hasNoticeOrder(incomingOrder) && hasNoticeOrder(existing.order)
      ? compareNoticeOrder(incomingOrder, existing.order as RuntimeNoticeOrder)
      : null;
    if (existing && explicitCompare !== null && explicitCompare < 0) continue;

    const notice = normalizeRuntimeNotice(raw, existing?.notice);
    if (!notice) continue;
    if (existing && !shouldReplaceNotice(existing, raw, notice, incomingOrder)) continue;

    const noticeChanged = !existing || existing.notice !== notice;
    const newerExplicitOrder = explicitCompare !== null && explicitCompare > 0;
    const incomingEvidenceTime = comparableTimestamp(raw.updated_at) ?? comparableTimestamp(raw.created_at);
    const existingEvidenceTime = comparableTimestamp(existing?.notice.updated_at)
      ?? comparableTimestamp(existing?.notice.created_at);
    const newerOwnerEvidence = newerExplicitOrder
      || (incomingEvidenceTime !== null && existingEvidenceTime !== null && incomingEvidenceTime > existingEvidenceTime);
    const nextOwnerStatus = mergeOwnerStatus(existing?.ownerStatus, incomingOwnerStatus, newerOwnerEvidence);
    const nextOwnerLabel = context.ownerLabel && (noticeChanged || newerExplicitOrder || !existing?.ownerLabel)
      ? context.ownerLabel
      : existing?.ownerLabel;
    const nextOperationLabel = context.operationLabel && (noticeChanged || newerExplicitOrder || !existing?.operationLabel)
      ? context.operationLabel
      : existing?.operationLabel;
    const nextOrder = mergeNoticeOrder(existing?.order, incomingOrder);

    // Clone only when something really changed; unchanged polls keep both the
    // Map and every object identity untouched.
    if (
      existing && !noticeChanged
      && nextOwnerStatus === existing.ownerStatus
      && nextOwnerLabel === existing.ownerLabel
      && nextOperationLabel === existing.operationLabel
      && (
        nextOrder === existing.order
        || (nextOrder && existing.order && nextOrder.sequence === existing.order.sequence && nextOrder.revision === existing.order.revision)
      )
    ) continue;
    if (!nextPending) nextPending = new Map(state.pending);
    const entry: PendingRuntimeNotice = {
      key,
      ownerKind,
      ownerId: cleanOwnerId,
      notice,
    };
    if (nextOwnerStatus) entry.ownerStatus = nextOwnerStatus;
    if (nextOwnerLabel) entry.ownerLabel = nextOwnerLabel;
    if (nextOperationLabel) entry.operationLabel = nextOperationLabel;
    const ownerReference = safeRuntimeNoticeIdentifier(cleanOwnerId);
    if (ownerReference) entry.ownerReference = ownerReference;
    if (nextOrder && hasNoticeOrder(nextOrder)) entry.order = nextOrder;
    nextPending.set(key, entry);
  }
  if (nextPending) useRuntimeNotices.setState({ pending: nextPending });
}

/**
 * Locally settle the open reminders of an owner whose job has disappeared
 * (authoritative 404).  Only the separate owner lifecycle is marked
 * `interrupted`; the reminder's own wire state/message is left untouched, no
 * notice is created, and no backend result is fabricated.  Already-terminal
 * owner states and closed notice lifecycles are preserved.
 *
 * The absorbing owner marker also rejects later/out-of-order successful
 * snapshots for this owner, while acknowledgements for its existing notices
 * (including cross-tab acknowledgements) continue to work normally.
 */
export function interruptRuntimeNoticesForOwner(
  ownerKind: RuntimeNoticeOwnerKind,
  ownerId: string,
): void {
  if (typeof ownerId !== 'string' || (ownerKind !== 'job' && ownerKind !== 'task')) return;
  const cleanOwnerId = ownerId.trim();
  if (!cleanOwnerId) return;

  const ownerKey = runtimeNoticeOwnerKey(ownerKind, cleanOwnerId);
  const state = useRuntimeNotices.getState();
  if (state.locallyInterruptedOwners.has(ownerKey)) return;

  let pending: Map<string, PendingRuntimeNotice> | null = null;
  for (const [key, entry] of state.pending) {
    if (entry.ownerKind !== ownerKind || entry.ownerId !== cleanOwnerId) continue;
    // Preserve an owner result already confirmed by the backend (for example
    // an overall succeeded job), while settling ownerStatus to interrupted for
    // every still-non-terminal owner entry regardless of the notice's own state.
    // The notice object itself (state/message/outcome) is never mutated.
    if (isTerminalRuntimeNoticeOwnerStatus(entry.ownerStatus ?? null)) continue;
    if (!pending) pending = new Map(state.pending);
    pending.set(key, { ...entry, ownerStatus: 'interrupted' });
  }

  const locallyInterruptedOwners = new Set(state.locallyInterruptedOwners);
  locallyInterruptedOwners.add(ownerKey);
  useRuntimeNotices.setState({
    ...(pending ? { pending } : {}),
    locallyInterruptedOwners,
  });
}

/**
 * Locally acknowledge one queued reminder.  Returns false when already gone.
 * Persisting the acknowledgement is best-effort; memory always wins locally.
 */
export function acknowledgeRuntimeNotice(key: string): boolean {
  const state = useRuntimeNotices.getState();
  if (!state.pending.has(key)) return false;

  persistAcknowledgement(key);
  const pending = new Map(state.pending);
  pending.delete(key);
  const acked = new Set(state.acked);
  acked.add(key);
  useRuntimeNotices.setState({ pending, acked });
  return true;
}

/** Test isolation helper; does not erase persisted browser acknowledgements. */
export function resetRuntimeNotices(): void {
  useRuntimeNotices.setState({
    pending: new Map(),
    acked: new Set(),
    locallyInterruptedOwners: new Set(),
  });
}

function adaptStoredAcknowledgement(key: string): void {
  const state = useRuntimeNotices.getState();
  if (!state.pending.has(key) && state.acked.has(key)) return;
  const pending = new Map(state.pending);
  pending.delete(key);
  const acked = new Set(state.acked);
  acked.add(key);
  useRuntimeNotices.setState({ pending, acked });
}

if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
  window.addEventListener('storage', (event: StorageEvent) => {
    if (!event.key || event.newValue === null || !event.key.startsWith(ACK_STORAGE_PREFIX)) return;
    adaptStoredAcknowledgement(event.key.slice(ACK_STORAGE_PREFIX.length));
  });
}

function observeSnapshotItem(item: unknown): void {
  if (!isRecord(item) || !Array.isArray(item.notices) || item.notices.length === 0) return;
  const id = text(item.id);
  if (!id) return;

  let ownerKind: RuntimeNoticeOwnerKind | null = null;
  if (Array.isArray(item.stages) || typeof item.lyrics_kind === 'string') ownerKind = 'task';
  else if (typeof item.kind === 'string' && typeof item.status === 'string') ownerKind = 'job';
  else if (Array.isArray(item.warnings) && typeof item.message === 'string') ownerKind = 'task';
  if (ownerKind) {
    const operation = ownerKind === 'job'
      ? item.operation_name ?? item.task_type ?? item.kind
      : item.operation_name ?? item.task_type ?? item.mode;
    ingestRuntimeNotices(ownerKind, id, item.notices, item.status, {
      name: item.name ?? item.task_name ?? item.label ?? item.title,
      operation,
    });
  }
}

/**
 * Opportunistic observer for successful API JSON.  Explicit pollers also
 * ingest their snapshots; an unchanged re-ingest is a cheap no-op, while this
 * catches background GETs (for example an ASR job lookup) without SSE.
 */
export function observeRuntimeNoticesSnapshot(snapshot: unknown): void {
  if (Array.isArray(snapshot)) {
    for (const item of snapshot) observeSnapshotItem(item);
    return;
  }
  observeSnapshotItem(snapshot);
}

// UI copy (kept pure so the reminder and its tests share one source).

export type RuntimeNoticeTone = 'info' | 'warn' | 'danger' | 'ok';

/**
 * An interrupted owner cannot keep presenting an open CPU attempt as if it
 * were still running.  Explicit attempt terminal states remain authoritative;
 * only otherwise-open/unknown notices are closed as an unknown result.
 * Shared by title, state label, tone, body, stage heading and ARIA copy so
 * the alert cannot say "interrupted" in one place and still promise
 * automatic continuation in another.
 */
export function runtimeNoticeShowsInterruptedUnknown(
  state: RuntimeNoticeState,
  ownerStatus?: unknown,
): boolean {
  if (normalizeRuntimeNoticeOwnerStatus(ownerStatus) !== 'interrupted') return false;
  return state === 'pending' || state === 'active' || state === 'fallback'
    || state === 'running' || state === 'resolved';
}

function isOpenAttemptState(state: RuntimeNoticeState): boolean {
  return state === 'pending' || state === 'active' || state === 'fallback'
    || state === 'running' || state === 'resolved';
}

function isInProgressNoticeState(state: RuntimeNoticeState): boolean {
  return state === 'pending' || state === 'active' || state === 'fallback' || state === 'running';
}

function runtimeNoticeOwnerClosedNonSuccess(ownerStatus?: unknown): 'failed' | 'cancelled' | null {
  const normalized = normalizeRuntimeNoticeOwnerStatus(ownerStatus);
  return normalized === 'failed' || normalized === 'cancelled' ? normalized : null;
}

/**
 * The wire message of an interrupted, still-open attempt is a report from
 * before the interruption and may promise automatic continuation.  Keep
 * `notice.message` untouched for audit/serialization; only the visible body
 * is replaced by historical copy that cannot conflict with the title, owner
 * summary or ARIA description.
 */
const INTERRUPTED_HISTORY_BODY =
  '后端中断前的最后一次上报仅代表中断前最后状态/进度，不代表任务仍在运行或已经完成；所属任务已中断，结果未确认。';
const CLOSED_OWNER_HISTORY_BODY =
  '所属任务已结束（失败或已取消），不会自动继续运行；此前记录仅代表任务结束前的最后一次上报。';
const WAITING_UNCONFIRMED_HISTORY_BODY =
  '所属任务当前处于等待处理状态，不会自动继续运行；此前记录仅代表回退前的最后一次上报，不代表本次 CPU 回退已确认完成。';
const SUCCEEDED_OWNER_HISTORY_BODY =
  '所属任务已结束，不会自动继续运行；此前记录仅代表任务结束前的最后一次上报，不代表本次 CPU 回退已确认完成。';

export interface RuntimeNoticeBody {
  /** True when the wire message is withheld and historical copy is shown. */
  historical: boolean;
  /** Safe visible body copy; the queued wire message itself is never mutated. */
  text: string;
}

const UNCONFIRMED_TERMINAL_REASONS: ReadonlySet<string> = new Set([
  'job_completed_unconfirmed',
  'task_completed_unconfirmed',
  'task_waiting_unconfirmed',
  'task_scope_unconfirmed',
  'task_retried',
]);

function isUnconfirmedTerminalReason(state: RuntimeNoticeState, terminalReason?: unknown): boolean {
  return state === 'failed' && UNCONFIRMED_TERMINAL_REASONS.has(text(terminalReason).toLowerCase());
}

export function runtimeNoticeBody(
  notice: Pick<RuntimeNotice, 'state' | 'message'> & { terminal_reason?: unknown },
  ownerStatus?: unknown,
): RuntimeNoticeBody {
  if (runtimeNoticeShowsInterruptedUnknown(notice.state, ownerStatus)) {
    return { historical: true, text: INTERRUPTED_HISTORY_BODY };
  }
  const closedOwner = runtimeNoticeOwnerClosedNonSuccess(ownerStatus);
  if (closedOwner && isOpenAttemptState(notice.state)) {
    return { historical: true, text: CLOSED_OWNER_HISTORY_BODY };
  }
  if (normalizeRuntimeNoticeOwnerStatus(ownerStatus) === 'succeeded' && isInProgressNoticeState(notice.state)) {
    return { historical: true, text: SUCCEEDED_OWNER_HISTORY_BODY };
  }
  if (isUnconfirmedTerminalReason(notice.state, notice.terminal_reason)) {
    const rawMsg = notice.message || '';
    if (!rawMsg || /(?:将|会)自动继续/.test(rawMsg)) {
      if (normalizeRuntimeNoticeOwnerStatus(ownerStatus) === 'waiting') {
        return { historical: true, text: WAITING_UNCONFIRMED_HISTORY_BODY };
      }
      return { historical: true, text: SUCCEEDED_OWNER_HISTORY_BODY };
    }
    return { historical: false, text: rawMsg };
  }
  return {
    historical: false,
    text: notice.message || '后端未提供更详细的说明。',
  };
}

/** Stage field heading; an interrupted-unknown or closed-owner open stage is historical. */
export function runtimeNoticeStageFieldLabel(
  state: RuntimeNoticeState,
  ownerStatus?: unknown,
  terminalReason?: unknown,
): string {
  if (runtimeNoticeShowsInterruptedUnknown(state, ownerStatus)) return '中断前最后阶段';
  if (runtimeNoticeOwnerClosedNonSuccess(ownerStatus) && isOpenAttemptState(state)) return '结束前最后阶段';
  if (normalizeRuntimeNoticeOwnerStatus(ownerStatus) === 'succeeded' && isInProgressNoticeState(state)) return '结束前最后阶段';
  if (isUnconfirmedTerminalReason(state, terminalReason)) return '结束前最后阶段';
  return '当前处理阶段';
}

export function runtimeNoticeTitle(
  state: RuntimeNoticeState,
  ownerStatus?: unknown,
  terminalReason?: unknown,
): string {
  if (runtimeNoticeShowsInterruptedUnknown(state, ownerStatus)) return '任务已中断，CPU 回退结果未确认';
  const owner = normalizeRuntimeNoticeOwnerStatus(ownerStatus);
  const closedOwner = runtimeNoticeOwnerClosedNonSuccess(ownerStatus);
  if (closedOwner && isOpenAttemptState(state)) {
    return closedOwner === 'failed'
      ? '任务已失败，CPU 回退不会继续'
      : '任务已取消，CPU 回退不会继续';
  }
  if (owner === 'succeeded' && isInProgressNoticeState(state)) {
    return '任务已结束，CPU 回退不会继续';
  }
  if (isUnconfirmedTerminalReason(state, terminalReason)) {
    return owner === 'waiting'
      ? '任务等待处理，本次回退结果未确认'
      : '任务已结束，本次回退结果未确认';
  }
  if (owner === 'succeeded' && state === 'failed') {
    return '该步骤处理失败，CPU 未完成本次回退';
  }
  switch (state) {
    case 'pending': return 'AMD 显卡运行提醒：正在检查运行状态';
    case 'failed': return '任务处理失败，CPU 未完成当前处理';
    case 'cancelled': return '任务已取消，CPU 未完成当前处理';
    case 'succeeded': return '已切换到 CPU 并完成当前处理';
    case 'resolved': return 'CPU 回退提醒已结束';
    case 'dismissed': return 'CPU 回退提醒已撤回';
    case 'superseded': return 'CPU 回退提醒已更新';
    default: return '已切换到 CPU 继续处理';
  }
}

export function runtimeNoticeStateLabel(
  state: RuntimeNoticeState,
  ownerStatus?: unknown,
  terminalReason?: unknown,
): string {
  if (runtimeNoticeShowsInterruptedUnknown(state, ownerStatus)) return '结果未知（任务已中断）';
  const owner = normalizeRuntimeNoticeOwnerStatus(ownerStatus);
  const closedOwner = runtimeNoticeOwnerClosedNonSuccess(ownerStatus);
  if (closedOwner && isOpenAttemptState(state)) {
    return closedOwner === 'failed' ? '已随任务失败停止' : '已随任务取消停止';
  }
  if (owner === 'succeeded' && isInProgressNoticeState(state)) {
    return '结果未确认（任务已结束）';
  }
  if (isUnconfirmedTerminalReason(state, terminalReason)) {
    return '回退结果未确认';
  }
  if (owner === 'succeeded' && state === 'failed') {
    return '该步骤失败';
  }
  switch (state) {
    case 'pending': return '等待确认（尚未切换）';
    case 'active': return '回退进行中';
    case 'fallback': return 'CPU 回退处理中';
    case 'running': return 'CPU 正在继续处理';
    case 'resolved': return '提醒已结束（结果未注明）';
    case 'succeeded': return 'CPU 处理已完成';
    case 'failed': return '任务失败';
    case 'cancelled': return '任务已取消';
    case 'dismissed': return '后端已撤回提醒';
    case 'superseded': return '已由后续提醒替代';
    default: return '回退进行中';
  }
}

export function runtimeNoticeTone(
  state: RuntimeNoticeState,
  ownerStatus?: unknown,
  terminalReason?: unknown,
): RuntimeNoticeTone {
  if (runtimeNoticeShowsInterruptedUnknown(state, ownerStatus)) return 'danger';
  if (isUnconfirmedTerminalReason(state, terminalReason)) return 'warn';
  switch (state) {
    case 'succeeded': return 'ok';
    case 'failed': return 'danger';
    case 'cancelled': return 'warn';
    case 'resolved':
    case 'dismissed':
    case 'superseded': return 'info';
    default: return 'warn';
  }
}

export function runtimeNoticeOwnerStatusLabel(status: unknown): string | null {
  const normalized = normalizeRuntimeNoticeOwnerStatus(status);
  switch (normalized) {
    case 'preparing': return '准备中';
    case 'queued': return '排队中';
    case 'running': return '运行中';
    case 'waiting': return '等待中';
    case 'succeeded': return '已完成';
    case 'failed': return '失败';
    case 'cancelled': return '已取消';
    case 'interrupted': return '已中断';
    default: return null;
  }
}

export function runtimeNoticeOwnerStatusTone(
  noticeState: RuntimeNoticeState,
  ownerStatus: unknown,
): RuntimeNoticeTone | null {
  switch (normalizeRuntimeNoticeOwnerStatus(ownerStatus)) {
    case 'failed':
    case 'interrupted': return 'danger';
    case 'cancelled': return noticeState === 'failed' ? 'danger' : 'warn';
    case 'succeeded': return noticeState === 'succeeded' ? 'ok' : 'info';
    case 'preparing':
    case 'queued':
    case 'running':
    case 'waiting': return 'info';
    default: return null;
  }
}

/** Separate explanation for the owner lifecycle (never rewrites notice state). */
export function runtimeNoticeOwnerSummary(
  noticeState: RuntimeNoticeState,
  ownerStatus: unknown,
  terminalReason?: unknown,
): string | null {
  const stateLabel = runtimeNoticeStateLabel(noticeState, ownerStatus, terminalReason);
  switch (normalizeRuntimeNoticeOwnerStatus(ownerStatus)) {
    case 'succeeded':
      if (noticeState === 'succeeded') {
        return '所属任务整体已完成，本条 CPU 回退提醒也已完成；关闭提醒不会改变任务。';
      }
      return `所属任务整体已完成，但本条回退提醒仍为「${stateLabel}」；单次回退结果以提醒状态为准，关闭提醒不会改变任务。`;
    case 'failed':
      if (noticeState === 'failed') {
        return '所属任务整体失败，本条 CPU 回退提醒也为失败；不会自动继续，关闭提醒不会改变失败结果。';
      }
      return `所属任务整体失败，不会自动继续；本条回退提醒仍为「${stateLabel}」，两者分别呈现，关闭提醒不会改变任务。`;
    case 'cancelled':
      if (noticeState === 'cancelled') {
        return '所属任务整体已取消，本条 CPU 回退提醒也已取消；不会自动继续，关闭提醒不会改变已取消状态。';
      }
      return `所属任务整体已取消，不会自动继续；本条回退提醒仍为「${stateLabel}」，两者分别呈现，关闭提醒不会改变任务。`;
    case 'interrupted':
      return `所属任务在运行或重启恢复时已中断，不会自动继续，未确认成功；本次回退提醒按「${stateLabel}」呈现，关闭提醒不会改变任务。`;
    default:
      return null;
  }
}

export function runtimeNoticeDescription(
  state: RuntimeNoticeState,
  ownerStatus?: unknown,
  terminalReason?: unknown,
): string {
  const owner = normalizeRuntimeNoticeOwnerStatus(ownerStatus);
  const stateLabel = runtimeNoticeStateLabel(state, owner, terminalReason);
  if (owner === 'failed') {
    if (state === 'failed') {
      return '所属任务整体失败，本次任务处理也失败，不会自动继续；关闭提醒不会改变失败结果。';
    }
    return `所属任务整体失败，不会自动继续；本条回退提醒当前为「${stateLabel}」，两者分别呈现，关闭提醒不会改变任务。`;
  }
  if (owner === 'cancelled') {
    if (state === 'cancelled') {
      return '所属任务整体已取消，本次任务也已取消，不会自动继续；关闭提醒不会改变已取消状态。';
    }
    return `所属任务整体已取消，不会自动继续；本条回退提醒当前为「${stateLabel}」，两者分别呈现，关闭提醒不会改变任务。`;
  }
  if (owner === 'interrupted') {
    if (runtimeNoticeShowsInterruptedUnknown(state, owner)) {
      return `所属任务在运行或重启恢复时已中断，不会自动继续，未确认成功；后端旧上报仅代表中断前最后状态/进度，本次回退提醒当前为「${stateLabel}」，关闭提醒不会改变任务。`;
    }
    return `所属任务在运行或重启恢复时已中断，不会自动继续，未确认成功；本次回退提醒当前为「${stateLabel}」，关闭提醒不会改变任务。`;
  }
  if (owner === 'succeeded' && state !== 'succeeded') {
    return `所属任务整体已完成，但本条回退提醒当前为「${stateLabel}」；单次回退结果仍以提醒状态为准，关闭提醒不会改变任务。`;
  }
  if (isUnconfirmedTerminalReason(state, terminalReason)) {
    return '后端已结束前一次回退提醒，但未收到完成确认；本次回退结果未确认，关闭提醒不会改变任务。';
  }
  switch (state) {
    case 'pending':
      return '后端尚未确认已切换到 CPU，请以实际进展为准；关闭提醒不会取消任务。';
    case 'succeeded':
      return '已切换到 CPU，CPU 已完成当前处理，无需操作；关闭提醒不会取消任务。';
    case 'failed':
      return '本次任务处理失败，不会自动继续；关闭提醒不会改变失败结果。';
    case 'cancelled':
      return '本次任务已取消，不会自动继续；关闭提醒不会改变已取消状态。';
    case 'resolved':
      return '后端已结束本条提醒，但未注明最终结果；任务是否成功请以任务状态为准，关闭提醒不会改变任务。';
    case 'dismissed':
      return '后端已将本条提醒标记为撤回；这不代表任务成功或失败，关闭提醒不会改变任务状态。';
    case 'superseded':
      return '后端已用后续提醒替代本条；这不代表任务成功或失败，关闭本条不会取消任务。';
    default:
      return '已切换到 CPU，任务会自动继续，无需操作；关闭提醒不会取消任务。';
  }
}

export interface RuntimeNoticeSafetyContext {
  taskLabel?: string;
  ownerReference?: string;
  operationLabel?: string;
  attempt?: number;
}

/** Optional safe context for display; never includes free-form errors/paths. */
export function runtimeNoticeSafetyContext(
  entry: PendingRuntimeNotice | null | undefined,
): RuntimeNoticeSafetyContext {
  if (!entry) return {};
  const meta = entry.notice.meta;
  const taskLabel = entry.ownerLabel ?? safeRuntimeNoticeLabel(
    meta?.task_name ?? meta?.taskName ?? meta?.task_label ?? meta?.taskLabel ?? meta?.owner_name,
  );
  const operationLabel = entry.operationLabel ?? runtimeNoticeOperationLabel(
    meta?.operation_name ?? meta?.operationName ?? meta?.operation ?? meta?.job_kind
      ?? meta?.task_type ?? meta?.taskType,
  );
  const attempt = positiveAttempt(meta?.attempt ?? meta?.attempt_index ?? meta?.attemptIndex);
  const ownerReference = entry.ownerReference ?? safeRuntimeNoticeIdentifier(entry.ownerId);
  const context: RuntimeNoticeSafetyContext = {};
  if (taskLabel) context.taskLabel = taskLabel;
  if (ownerReference) context.ownerReference = ownerReference;
  if (operationLabel) context.operationLabel = operationLabel;
  if (attempt !== undefined) context.attempt = attempt;
  return context;
}

const STAGE_LABELS: Record<string, string> = {
  gpu_availability: 'ROCm 可用性检测',
  gpu_device_probe: 'ROCm 显卡检测',
  gpu_device_select: 'ROCm 显卡切换',
  gpu_model_load: 'GPU 模型加载',
  gpu_load: 'GPU 模型加载',
  model_load: '模型加载',
  load: '模型加载',
  loading: '模型加载',
  '加载模型': '模型加载',
  gpu_forward: 'GPU 模型推理',
  cpu_worker: '独立 CPU 回退进程',
  cpu_setup: 'CPU 回退准备',
  cpu_loading: 'CPU 回退模型加载',
  cpu_inferencing: 'CPU 回退推理',
  cpu_verifying: 'CPU 回退来源校验',
  cpu_validating: 'CPU 回退结果校验',
  cpu_committing: 'CPU 回退结果校验',
  cpu_completed: 'CPU 回退完成',
  cpu_failed: 'CPU 回退失败',
  cpu_cancelled: 'CPU 回退已取消',
  cpu_cleanup_failed: 'CPU 回退进程清理失败',
  cpu_job_failed: 'CPU 回退任务失败',
  forward: '模型推理',
  inference: '模型推理',
  infer: '模型推理',
  '模型推理': '模型推理',
  '推理': '模型推理',
  align: '对齐',
  alignment: '对齐',
  '对齐': '对齐',
  separate: '人声分离',
  separation: '人声分离',
  '人声分离': '人声分离',
  calibrate: '首音校准',
  calibration: '首音校准',
  '首音校准': '首音校准',
  readings: '听音识别',
  audio_readings: '听音识别',
  asr: '听音识别',
  '听音识别': '听音识别',
  mix: '混音导出',
  export: '导出',
  video: '视频生成',
  '视频生成': '视频生成',
};

export function runtimeNoticeStageLabel(stage: string): string {
  return STAGE_LABELS[stage.trim().toLowerCase()] ?? '当前处理阶段';
}
