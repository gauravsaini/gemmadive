package com.gemmadive.app

/**
 * Satellite Principle #7 — Self-Calibrating Bounded `p90` Device Timers:
 * - Replaces static one-size-fits-all delays with a closed-loop rolling 20-command `p90` calibrator
 *   backed by primitive `LongArray(20)` ring buffers (zero heap boxing, zero GC pressure).
 * - Tracks real device `settleMs`, `observeMs` (CPU A11y speed proxy), and `asrJitterMs`
 *   (speech recognizer inter-partial cadence).
 * - Enforces strict `[min, max]` safety rails so a single slow app launch or network stall
 *   never freezes or destabilizes GemmaDive.
 */
object DeviceTimerCalibrator {
  const val WINDOW_SIZE = 20
  const val MIN_CALIBRATED_SAMPLES = 4

  // Default baseline constants (used when < 4 samples collected)
  const val DEFAULT_ULTRA_FAST_SPEECH_PAUSE_MS = 140L
  const val DEFAULT_SETTLED_CACHE_TTL_MS = 1_200L
  const val DEFAULT_EDITABLE_FOCUS_WAIT_MS = 160L
  const val DEFAULT_SETTLE_MIN_WAIT_MS = 45L

  // Hard safety rails [min, max]
  const val MIN_SPEECH_PAUSE_MS = 115L
  const val MAX_SPEECH_PAUSE_MS = 220L
  const val MIN_SETTLED_CACHE_TTL_MS = 950L
  const val MAX_SETTLED_CACHE_TTL_MS = 2_200L
  const val MIN_FOCUS_WAIT_MS = 115L
  const val MAX_FOCUS_WAIT_MS = 300L
  const val MIN_SETTLE_POLL_MS = 25L
  const val MAX_SETTLE_POLL_MS = 90L

  private class LongRing20 {
    private val buf = LongArray(WINDOW_SIZE)
    private val sortScratch = LongArray(WINDOW_SIZE)
    var count = 0
      private set
    private var head = 0

    fun push(v: Long) {
      buf[head] = v
      head = (head + 1) % WINDOW_SIZE
      if (count < WINDOW_SIZE) count++
    }

    fun clear() {
      count = 0
      head = 0
    }

    /** Integer-only p90 computation using in-place insertion sort on `sortScratch` (zero allocations). */
    fun p90OrDefault(defaultVal: Long): Long {
      val n = count
      if (n < MIN_CALIBRATED_SAMPLES) return defaultVal
      for (i in 0 until n) {
        val x = buf[i]
        var j = i - 1
        while (j >= 0 && sortScratch[j] > x) {
          sortScratch[j + 1] = sortScratch[j]
          j--
        }
        sortScratch[j + 1] = x
      }
      // p90 index in 0..(n-1) using fixed-point 10x linear interpolation
      val pos10 = (n - 1) * 9
      val lo = pos10 / 10
      val rem = pos10 % 10
      val hi = if (lo + 1 < n) lo + 1 else lo
      return sortScratch[lo] + ((sortScratch[hi] - sortScratch[lo]) * rem) / 10L
    }
  }

  private val lock = Any()
  private val observeRing = LongRing20()
  private val settleRing = LongRing20()
  private val asrJitterRing = LongRing20()

  init {
    PerfAnalytics.onStepTelemetrySample = { obsMs, settleMs ->
      recordStepSample(obsMs, settleMs)
    }
  }

  fun recordStepSample(observeMs: Long, settleMs: Long) = synchronized(lock) {
    if (observeMs in 1L..2_000L) observeRing.push(observeMs)
    if (settleMs in 5L..2_500L) settleRing.push(settleMs)
  }

  fun recordAsrJitterSample(deltaMs: Long) = synchronized(lock) {
    if (deltaMs in 15L..450L) asrJitterRing.push(deltaMs)
  }

  fun p90ObserveMs(): Long = synchronized(lock) {
    observeRing.p90OrDefault(12L)
  }

  fun p90SettleMs(): Long = synchronized(lock) {
    settleRing.p90OrDefault(120L)
  }

  fun p90AsrJitterMs(): Long = synchronized(lock) {
    asrJitterRing.p90OrDefault(110L)
  }

  /** Calibrated fast speech pause (115..220ms; 140ms default before 4 samples). */
  fun ultraFastSpeechPauseMs(): Long = synchronized(lock) {
    if (asrJitterRing.count < MIN_CALIBRATED_SAMPLES) return@synchronized DEFAULT_ULTRA_FAST_SPEECH_PAUSE_MS
    val p90Jitter = asrJitterRing.p90OrDefault(110L)
    ((p90Jitter * 9L) / 10L + 35L).coerceIn(MIN_SPEECH_PAUSE_MS, MAX_SPEECH_PAUSE_MS)
  }

  /** Calibrated post-settle warm tree cache TTL (950..2200ms; 1200ms default before 4 samples). */
  fun settledCacheTtlMs(): Long = synchronized(lock) {
    if (observeRing.count < MIN_CALIBRATED_SAMPLES && settleRing.count < MIN_CALIBRATED_SAMPLES) {
      return@synchronized DEFAULT_SETTLED_CACHE_TTL_MS
    }
    val p90Obs = observeRing.p90OrDefault(12L)
    val p90Set = settleRing.p90OrDefault(120L)
    (950L + p90Obs * 8L + p90Set / 2L).coerceIn(MIN_SETTLED_CACHE_TTL_MS, MAX_SETTLED_CACHE_TTL_MS)
  }

  /** Calibrated editable focus wait after tapping an input field (115..300ms; 160ms default). */
  fun editableFocusWaitMs(): Long = synchronized(lock) {
    if (settleRing.count < MIN_CALIBRATED_SAMPLES) return@synchronized DEFAULT_EDITABLE_FOCUS_WAIT_MS
    val p90Set = settleRing.p90OrDefault(120L)
    ((p90Set * 3L) / 5L + 70L).coerceIn(MIN_FOCUS_WAIT_MS, MAX_FOCUS_WAIT_MS)
  }

  /** Calibrated initial settle poll wait (25..90ms; 45ms default). */
  fun settleMinWaitMs(): Long = synchronized(lock) {
    if (settleRing.count < MIN_CALIBRATED_SAMPLES) return@synchronized DEFAULT_SETTLE_MIN_WAIT_MS
    val p90Set = settleRing.p90OrDefault(120L)
    (p90Set / 4L).coerceIn(MIN_SETTLE_POLL_MS, MAX_SETTLE_POLL_MS)
  }

  fun resetForTest() = synchronized(lock) {
    observeRing.clear()
    settleRing.clear()
    asrJitterRing.clear()
  }
}
