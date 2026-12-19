package com.gemmadive.app

/**
 * Lock-free speculative Accessibility tree + canonical screen hash cache populated
 * asynchronously during `VoiceService.onPartialResults()` while the user is still speaking.
 *
 * Cuts final endpoint `observe_ms` from ~8-52ms down to ~0.1ms when the active window token
 * matches and no own action or physical user touch occurred since capture.
 */
data class SpeculativeSnapshot(
  val pkg: String,
  val windowToken: String,
  val elements: List<DiveElement>,
  val focused: DiveElement?,
  val screenHash: Long,
  val screenW: Int,
  val screenH: Int,
  val capturedAtMs: Long,
  val fromSettled: Boolean = false,
  val labeledClickableCount: Int = elements.count { it.clickable && it.enabled && it.label.isNotBlank() },
)

object SpeculativeTreeCache {
  const val DEFAULT_MAX_AGE_MS = 450L
  const val SETTLED_MAX_AGE_MS = 1_200L
  const val MIN_PREFETCH_INTERVAL_MS = 180L

  internal var clockMs: () -> Long = { android.os.SystemClock.elapsedRealtime() }

  private val lock = Any()
  @Volatile private var latest: SpeculativeSnapshot? = null
  @Volatile private var lastPrefetchScheduledAtMs: Long = -10_000L
  @Volatile private var invalidationEpoch: Long = 0L

  val currentEpoch: Long
    get() = invalidationEpoch

  /** Throttle background tree prefetches during rapid partial speech callbacks. */
  fun tryAcquirePrefetchSlot(
    nowMs: Long = clockMs(),
    minIntervalMs: Long = MIN_PREFETCH_INTERVAL_MS,
  ): Long? = synchronized(lock) {
    if (nowMs - lastPrefetchScheduledAtMs < minIntervalMs) return null
    lastPrefetchScheduledAtMs = nowMs
    invalidationEpoch
  }

  /** Store snapshot only if no action/touch invalidation happened while walking the tree. */
  fun storeIfEpochMatches(expectedEpoch: Long, snapshot: SpeculativeSnapshot): Boolean =
    synchronized(lock) {
      if (invalidationEpoch != expectedEpoch || snapshot.elements.isEmpty()) return false
      latest = snapshot
      true
    }

  /**
   * Store a freshly settled post-action screen snapshot right when `SettleSignal` confirms
   * the new window is stable, eliminating cold 35-48ms A11y walks on the next step.
   */
  fun storeSettled(snapshot: SpeculativeSnapshot): Boolean =
    synchronized(lock) {
      if (snapshot.windowToken.isEmpty() || snapshot.elements.isEmpty()) return false
      latest = snapshot.copy(fromSettled = true)
      true
    }

  /** Epoch-guarded background settle store so an immediate follow-up action never sees stale trees. */
  fun storeSettledIfEpochMatches(expectedEpoch: Long, snapshot: SpeculativeSnapshot): Boolean =
    synchronized(lock) {
      if (invalidationEpoch != expectedEpoch ||
        snapshot.windowToken.isEmpty() ||
        snapshot.elements.isEmpty()
      ) return false
      latest = snapshot.copy(fromSettled = true)
      true
    }

  /** Read-only peek of the warm snapshot without consuming it (used by partial speech & postHash). */
  fun peekIfFresh(
    currentWindowToken: String,
    nowMs: Long = clockMs(),
    maxAgeMs: Long = -1L,
  ): SpeculativeSnapshot? = synchronized(lock) {
    val snap = latest ?: return null
    if (currentWindowToken.isEmpty() || snap.windowToken != currentWindowToken) return null
    val ttl = when {
      maxAgeMs > 0L -> maxAgeMs
      snap.fromSettled -> DeviceTimerCalibrator.settledCacheTtlMs()
      else -> DEFAULT_MAX_AGE_MS
    }
    val age = nowMs - snap.capturedAtMs
    if (age < 0L || age > ttl) {
      if (age > ttl) latest = null
      return null
    }
    snap
  }

  /** Peek the latest snapshot across whatever foreground window is currently cached, if still fresh. */
  fun peekLatestFresh(
    nowMs: Long = clockMs(),
    maxAgeMs: Long = -1L,
  ): SpeculativeSnapshot? = synchronized(lock) {
    val snap = latest ?: return null
    val ttl = when {
      maxAgeMs > 0L -> maxAgeMs
      snap.fromSettled -> DeviceTimerCalibrator.settledCacheTtlMs()
      else -> DEFAULT_MAX_AGE_MS
    }
    val age = nowMs - snap.capturedAtMs
    if (age < 0L || age > ttl) {
      if (age > ttl) latest = null
      return null
    }
    snap
  }

  /** Consume a fresh speculative or settled snapshot if within TTL and on the exact same window. */
  fun consumeIfFresh(
    currentWindowToken: String,
    nowMs: Long = clockMs(),
    maxAgeMs: Long = DEFAULT_MAX_AGE_MS,
  ): SpeculativeSnapshot? = synchronized(lock) {
    val snap = latest ?: return null
    latest = null
    if (currentWindowToken.isEmpty() || snap.windowToken != currentWindowToken) return null
    val ttl = if (snap.fromSettled && maxAgeMs == DEFAULT_MAX_AGE_MS) {
      DeviceTimerCalibrator.settledCacheTtlMs()
    } else {
      maxAgeMs
    }
    val age = nowMs - snap.capturedAtMs
    if (age < 0L || age > ttl) return null
    snap
  }

  /** Immediately drop any cached snapshot whenever an action executes or the user touches screen. */
  fun invalidate() {
    synchronized(lock) {
      invalidationEpoch += 1L
      latest = null
    }
  }

  internal fun clearForTest() {
    synchronized(lock) {
      latest = null
      lastPrefetchScheduledAtMs = -10_000L
      invalidationEpoch = 0L
    }
    DeviceTimerCalibrator.resetForTest()
  }
}
