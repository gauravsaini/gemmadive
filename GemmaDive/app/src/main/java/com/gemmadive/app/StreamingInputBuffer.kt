package com.gemmadive.app

import android.os.SystemClock

/**
 * Rolling streaming input buffer for partial speech transcripts + RMS voice-activity energy.
 *
 * - Tracks monotonic partial prefix stability across ASR callbacks.
 * - Filters 1-char ASR flicker/retractions within 150ms so silence countdowns do not jitter-reset.
 * - Detects acoustic silence drop right after speech to cut pause wait from 560ms -> 260ms
 *   (and 180ms -> 140ms for Instant/Reflex commands).
 */
class StreamingInputBuffer(
  private val clockMs: () -> Long = { SystemClock.elapsedRealtime() },
) {
  data class PartialFrame(
    val candidates: List<String>,
    val topNorm: String,
    val epoch: Long,
    val atMs: Long,
  )

  data class PartialUpdate(
    val candidates: List<String>,
    val topNorm: String,
    val stableFrames: Int,
    val textChanged: Boolean,
    val acousticSilenceAfterSpeech: Boolean,
    val epoch: Long,
  )

  private val lock = Any()
  private val frames = ArrayDeque<PartialFrame>(MAX_FRAMES)
  private var stableCount = 0
  private var lastStableNorm = ""
  private var lastSpeechAtMs = 0L
  private var silenceSinceMs = 0L
  private var sawSpeechInUtterance = false

  fun reset() = synchronized(lock) {
    frames.clear()
    stableCount = 0
    lastStableNorm = ""
    lastSpeechAtMs = 0L
    silenceSinceMs = 0L
    sawSpeechInUtterance = false
  }

  fun pushRms(rmsDb: Float, nowMs: Long = clockMs()) = synchronized(lock) {
    if (rmsDb >= SPEECH_RMS_THRESHOLD) {
      sawSpeechInUtterance = true
      lastSpeechAtMs = nowMs
      silenceSinceMs = 0L
    } else if (sawSpeechInUtterance && rmsDb <= SILENCE_RMS_THRESHOLD) {
      if (silenceSinceMs == 0L) silenceSinceMs = nowMs
    }
  }

  fun isAcousticSilenceAfterSpeech(nowMs: Long = clockMs()): Boolean = synchronized(lock) {
    if (!sawSpeechInUtterance || silenceSinceMs == 0L) return@synchronized false
    val sinceSpeech = nowMs - lastSpeechAtMs
    val silentFor = nowMs - silenceSinceMs
    sinceSpeech in 0..SPEECH_WINDOW_MS && silentFor >= SILENCE_HOLD_MS
  }

  fun pushPartial(
    candidates: List<String>,
    epoch: Long,
    nowMs: Long = clockMs(),
  ): PartialUpdate = synchronized(lock) {
    val clean = candidates.map { it.trim() }.filter { it.isNotEmpty() }
    if (clean.isEmpty()) {
      return@synchronized PartialUpdate(
        candidates = emptyList(),
        topNorm = lastStableNorm,
        stableFrames = stableCount,
        textChanged = false,
        acousticSilenceAfterSpeech = isAcousticSilenceAfterSpeech(nowMs),
        epoch = epoch,
      )
    }

    val topNorm = CommandChainRunner.normalizePhrase(clean.first()).ifEmpty { clean.first().lowercase() }
    val prev = frames.lastOrNull()
    if (prev != null) {
      val deltaMs = nowMs - prev.atMs
      if (deltaMs in 15L..450L) {
        DeviceTimerCalibrator.recordAsrJitterSample(deltaMs)
      }
    }

    // Jitter filter: ignore transient 1-char retraction within 150ms of the previous partial.
    val isTransientRetraction = prev != null &&
      (nowMs - prev.atMs) in 0..JITTER_WINDOW_MS &&
      prev.topNorm.length > topNorm.length &&
      prev.topNorm.startsWith(topNorm) &&
      (prev.topNorm.length - topNorm.length) <= 2

    val effectiveCandidates = if (isTransientRetraction && prev != null) prev.candidates else clean
    val effectiveNorm = if (isTransientRetraction && prev != null) prev.topNorm else topNorm

    val textChanged = effectiveNorm != lastStableNorm
    if (!textChanged) {
      stableCount += 1
    } else {
      stableCount = 1
      lastStableNorm = effectiveNorm
    }

    if (frames.size >= MAX_FRAMES) frames.removeFirst()
    frames.addLast(PartialFrame(effectiveCandidates, effectiveNorm, epoch, nowMs))

    PartialUpdate(
      candidates = effectiveCandidates,
      topNorm = effectiveNorm,
      stableFrames = stableCount,
      textChanged = textChanged,
      acousticSilenceAfterSpeech = isAcousticSilenceAfterSpeech(nowMs),
      epoch = epoch,
    )
  }

  fun latestCandidates(): List<String> = synchronized(lock) {
    frames.lastOrNull()?.candidates.orEmpty()
  }

  fun latestAtMs(): Long = synchronized(lock) {
    frames.lastOrNull()?.atMs ?: 0L
  }

  fun latestEpoch(): Long = synchronized(lock) {
    frames.lastOrNull()?.epoch ?: 0L
  }

  fun recommendedPauseMs(
    basePauseMs: Long,
    isInstantOrReflex: Boolean,
    nowMs: Long = clockMs(),
  ): Long = synchronized(lock) {
    val silent = isAcousticSilenceAfterSpeech(nowMs)
    val calibratedFastPause = DeviceTimerCalibrator.ultraFastSpeechPauseMs()
    return@synchronized when {
      isInstantOrReflex && (stableCount >= 2 || silent) ->
        minOf(basePauseMs, calibratedFastPause)
      !isInstantOrReflex && stableCount >= 2 && silent ->
        minOf(basePauseMs, ACOUSTIC_SILENCE_PAUSE_MS)
      else -> basePauseMs
    }
  }

  companion object {
    const val MAX_FRAMES = 12
    const val JITTER_WINDOW_MS = 150L
    const val SPEECH_RMS_THRESHOLD = 4.5f
    const val SILENCE_RMS_THRESHOLD = 2.0f
    const val SILENCE_HOLD_MS = 110L
    const val SPEECH_WINDOW_MS = 3_500L
    const val ULTRA_FAST_PAUSE_MS = 140L
    const val ACOUSTIC_SILENCE_PAUSE_MS = 260L
  }
}
