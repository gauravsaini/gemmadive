package com.gemmadive.app

import android.os.Process
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

/**
 * Satellite Principle #6 — Strict Core Scheduling (Real-Time Flight Control vs. Background I/O):
 * - Elevates real-time control paths (voice partial parsing, `InstantGrammar`, `UiEngram` routing)
 *   to display/interactive priority (`THREAD_PRIORITY_DISPLAY = -4`) so UI/tap latency never stalls.
 * - Isolates non-critical disk writes (`analytics.jsonl`, `ui_engram.bin` flushes, telemetry) onto
 *   a dedicated single-thread `THREAD_PRIORITY_BACKGROUND` (`+10`) queue so flash I/O never spikes
 *   `p90` command latency on 4-core/8-core budget ARM phones.
 * - JVM-test safe: catches unmocked `android.os.Process` calls cleanly during host unit tests.
 */
object CoreScheduler {
  // Mirror android.os.Process constants for pure JVM readability & tests
  const val PRIORITY_REALTIME_CONTROL = -4 // Process.THREAD_PRIORITY_DISPLAY
  const val PRIORITY_BACKGROUND_IO = 10    // Process.THREAD_PRIORITY_BACKGROUND

  private val realtimeBoostCount = AtomicLong(0L)
  private val bgTaskCount = AtomicLong(0L)

  private val bgIoExecutor = Executors.newSingleThreadExecutor { runnable ->
    Thread(
      {
        setThreadPrioritySafe(PRIORITY_BACKGROUND_IO)
        runnable.run()
      },
      "DiveBgTelemetryIo",
    ).apply {
      isDaemon = true
      priority = Thread.MIN_PRIORITY + 1
    }
  }

  val totalRealtimeBoosts: Long
    get() = realtimeBoostCount.get()

  val totalBackgroundTasks: Long
    get() = bgTaskCount.get()

  fun setThreadPrioritySafe(linuxPriority: Int): Boolean {
    return try {
      Process.setThreadPriority(linuxPriority)
      true
    } catch (_: Throwable) {
      false
    }
  }

  /** Elevate current thread to real-time control priority (`THREAD_PRIORITY_DISPLAY`). */
  fun boostCurrentThreadRealtime() {
    realtimeBoostCount.incrementAndGet()
    setThreadPrioritySafe(PRIORITY_REALTIME_CONTROL)
  }

  /** Run a critical control-loop block under real-time scheduling priority. */
  inline fun <T> runRealtimeControl(block: () -> T): T {
    boostCurrentThreadRealtime()
    return block()
  }

  /** Submit non-critical disk/logging work to the strictly low-priority background queue. */
  fun submitBackgroundIo(task: () -> Unit) {
    bgTaskCount.incrementAndGet()
    try {
      bgIoExecutor.execute {
        try {
          task()
        } catch (_: Throwable) {}
      }
    } catch (_: Throwable) {}
  }

  /** Deterministic barrier for unit tests verifying background disk persistence. */
  fun awaitBackgroundIdle(timeoutMs: Long = 1_000L): Boolean {
    val latch = CountDownLatch(1)
    return try {
      bgIoExecutor.execute { latch.countDown() }
      latch.await(timeoutMs, TimeUnit.MILLISECONDS)
    } catch (_: Throwable) {
      false
    }
  }
}
