package com.gemmadive.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

private const val TAG = "VoiceService"
private const val WATCH_MS = 5_000L
private const val STALE_MS = 15_000L
private const val EARLY_PAUSE_MS = 560L
private const val FAST_EARLY_PAUSE_MS = 180L

enum class VoiceState { OFF, WAITING_MODEL, LISTENING, RESTARTING, WORKING }

/** Cross-component voice bus: service & CommandChainRunner publish, MainActivity observes. */
object VoiceBus {
  var onStateChanged: (() -> Unit)? = null
  var onTaskStateChanged: ((Boolean) -> Unit)? = null
  private val tileObservers = java.util.concurrent.CopyOnWriteArraySet<() -> Unit>()

  @Volatile var state: VoiceState = VoiceState.OFF
    private set
  @Volatile var busy: Boolean = false
    private set

  private var seq: Long = 0
  private var currentTask: Long = 0

  fun addTileObserver(obs: () -> Unit) {
    tileObservers.add(obs)
  }

  fun removeTileObserver(obs: () -> Unit) {
    tileObservers.remove(obs)
  }

  private fun dispatchObservers() {
    onStateChanged?.invoke()
    CompanionStatus.notifyChanged()
    tileObservers.forEach { try { it() } catch (_: Exception) {} }
  }

  fun setState(next: VoiceState) {
    if (state == next) return
    state = next
    dispatchObservers()
  }

  fun notifyChanged() {
    dispatchObservers()
  }

  @Synchronized fun beginTask(): Long {
    val id = ++seq
    currentTask = id
    setBusy(true)
    return id
  }

  @Synchronized fun endTask(id: Long) {
    if (id != currentTask) return
    setBusy(false)
  }

  @Synchronized fun forceIdle() {
    currentTask = 0
    setBusy(false)
  }

  private fun setBusy(v: Boolean) {
    if (busy == v) return
    busy = v
    onTaskStateChanged?.invoke(v)
    dispatchObservers()
  }
}

/**
 * Always-on persistent voice listener with Freefall-style early pause dispatch and
 * continuous command chaining. Crucially, the microphone NEVER shuts off while
 * CommandChainRunner is executing tasks (`VoiceBus.busy == true`), so the user can
 * keep speaking follow-up commands, corrections, or "stop" back-to-back.
 */
class VoiceService : Service() {

  private var recognizer: SpeechRecognizer? = null
  private var lastLine: String? = null
  private val restart by lazy { Handler(Looper.getMainLooper()) }
  private val main by lazy { Handler(Looper.getMainLooper()) }
  private val watch by lazy { Handler(Looper.getMainLooper()) }
  private val earlyHandler by lazy { Handler(Looper.getMainLooper()) }

  @Volatile private var sessionActive = false
  @Volatile private var restartPending = false
  @Volatile private var reuseNext = false
  @Volatile private var startedAt = 0L
  @Volatile private var lastCallbackAt = 0L
  @Volatile private var errStreak = 0
  @Volatile private var destroying = false

  private val inputBuffer = StreamingInputBuffer()
  @Volatile private var latestScheduledPauseMs = EARLY_PAUSE_MS
  @Volatile private var earlyDispatchedNorm = ""

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onCreate() {
    super.onCreate()
    destroying = false
    alive = true
    PerfAnalytics.init(this)
    LifecycleFlightRecorder.init(this)
    UiEngram.init(this)
    ensureChannel()
    CommandChainRunner.serviceLogger = ::notifyLine
    CommandChainRunner.onStopFlushed = {
      earlyHandler.removeCallbacksAndMessages(null)
      inputBuffer.reset()
      latestScheduledPauseMs = EARLY_PAUSE_MS
      earlyDispatchedNorm = ""
    }
    VoiceBus.onTaskStateChanged = { busy -> handleBusyChange(busy) }
    ModelStore.onReadinessChanged = { ready ->
      main.post { handleModelReadiness(ready) }
    }
    VoiceBus.setState(
      when {
        !wanted() -> VoiceState.OFF
        modelReady() -> VoiceState.RESTARTING
        else -> VoiceState.WAITING_MODEL
      }
    )
    ModelStore.ensure(this)
    watch.postDelayed(watchTick, WATCH_MS)
  }

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    startForegroundCompat()
    when (intent?.action) {
      ACTION_VOICE_COMMAND -> {
        if (!modelReady() && !ModelStore.loading && !ModelStore.switching) {
          ModelStore.ensure(this)
        }
        intent.getStringExtra(EXTRA_TEXT)?.takeIf { it.isNotBlank() }?.let { cmd ->
          Log.i(TAG, "external command: $cmd")
          CommandChainRunner.openChainWindow(justWoke = false)
          val uttId = LifecycleFlightRecorder.recordHeard(
            source = "EXTERNAL_INTENT",
            candidates = listOf(cmd),
            chosenRaw = cmd,
            chainOpen = true,
            chainRemainingMs = CommandChainRunner.chainRemainingMs(),
            routeOutcome = "ACCEPTED",
            routeReason = "external voice intent",
          )
          CommandChainRunner.submit(this, cmd, fromVoice = true, utteranceId = uttId)
        }
        return START_STICKY
      }
      ACTION_TURING_SWEEP -> {
        if (!modelReady() && !ModelStore.loading && !ModelStore.switching) {
          ModelStore.ensure(this)
        }
        val sweepPrompt = intent.getStringExtra(EXTRA_TEXT)?.takeIf { it.isNotBlank() } ?: "tap the primary link or option"
        CoroutineScope(Dispatchers.IO).launch {
          try {
            var waited = 0
            while (ModelStore.engine == null && waited < 40) {
              delay(500)
              waited++
            }
            val eng = ModelStore.engine
            val ctrl = ControlService.instance
            if (eng != null && ctrl != null) {
              TuringMachineOracle.runLiveResolutionCliffSweep(
                context = applicationContext,
                control = ctrl,
                engine = eng,
                instruction = sweepPrompt,
              )
            } else {
              Log.w(TAG, "TURING_SWEEP skipped: engine=${eng != null} control=${ctrl != null}")
            }
          } catch (e: Throwable) {
            Log.w(TAG, "TURING_SWEEP failed: ${e.message}")
          }
        }
        return START_STICKY
      }
      ACTION_TOGGLE -> {
        val next = !wanted()
        setEnabled(this, next)
        cancelRestart()
        if (!next) {
          CommandChainRunner.closeChainWindow()
          stopRecognizer()
          setState(VoiceState.OFF)
        } else {
          startListening()
        }
        updateNotification()
        return START_STICKY
      }
      ACTION_QUICK_WAKE -> {
        if (VoiceBus.busy) {
          CommandChainRunner.stopAll("stopped from quick control")
          updateNotification()
          DiveWidgetProvider.refresh(this)
          return START_STICKY
        }
        if (wanted() && CommandChainRunner.isChainWindowOpen()) {
          CommandChainRunner.closeChainWindow()
          lastLine = "Chain paused — say \"${WakeWord.phrase(this)}\" or tap again"
          updateNotification()
          DiveWidgetProvider.refresh(this)
          return START_STICKY
        }
        setEnabled(this, true)
        CommandChainRunner.openChainWindow(justWoke = true)
        lastLine = "Awake — speak commands back-to-back…"
        startListening()
        updateNotification()
        DiveWidgetProvider.refresh(this)
        return START_STICKY
      }
      ACTION_REFRESH -> {
        lastLine = "Say \"${WakeWord.phrase(this)} \u2026\" to control"
        if (!wanted()) {
          cancelRestart()
          stopRecognizer()
          setState(VoiceState.OFF)
        } else if (!sessionActive) {
          startListening()
        }
        updateNotification()
        DiveWidgetProvider.refresh(this)
        return START_STICKY
      }
    }
    if (!wanted()) {
      cancelRestart()
      stopRecognizer()
      setState(VoiceState.OFF)
    } else {
      startListening()
    }
    return START_STICKY
  }

  override fun onTaskRemoved(rootIntent: Intent?) {
    if (!wanted()) return
    try {
      val restartIntent = Intent(applicationContext, VoiceService::class.java)
      if (Build.VERSION.SDK_INT >= 26) startForegroundService(restartIntent)
      else startService(restartIntent)
    } catch (e: Exception) {
      Log.w(TAG, "onTaskRemoved restart skipped: ${e.message}")
    }
  }

  override fun onDestroy() {
    destroying = true
    alive = false
    watch.removeCallbacksAndMessages(null)
    earlyHandler.removeCallbacksAndMessages(null)
    cancelRestart()
    stopRecognizer()
    if (CommandChainRunner.serviceLogger != null) {
      CommandChainRunner.serviceLogger = null
    }
    if (CommandChainRunner.onStopFlushed != null) {
      CommandChainRunner.onStopFlushed = null
    }
    VoiceBus.onTaskStateChanged = null
    ModelStore.onReadinessChanged = null
    VoiceBus.setState(VoiceState.OFF)
    super.onDestroy()
  }

  private fun setState(next: VoiceState) {
    if (VoiceBus.state == next) return
    Log.i(TAG, "state ${VoiceBus.state} -> $next")
    VoiceBus.setState(next)
    if (!destroying) {
      updateNotification()
      DiveWidgetProvider.refresh(this)
    }
  }

  private fun startForegroundCompat() {
    if (destroying) return
    val toggle = PendingIntent.getService(
      this, 0, Intent(this, VoiceService::class.java).setAction(ACTION_TOGGLE),
      PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
    )
    val open = PendingIntent.getActivity(
      this, 1, Intent(this, MainActivity::class.java),
      PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
    )
    val state = VoiceBus.state
    val queued = CommandChainRunner.queuedCount()
    val chainOpen = CommandChainRunner.isChainWindowOpen()
    val title = when {
      state == VoiceState.OFF -> "GemmaDive voice off"
      state == VoiceState.WAITING_MODEL -> "GemmaDive waiting for model\u2026"
      VoiceBus.busy -> if (queued > 0) "GemmaDive chaining (+$queued queued)\u2026" else "GemmaDive working & listening\u2026"
      chainOpen -> "GemmaDive awake \u2014 keep talking\u2026"
      else -> "GemmaDive voice on"
    }
    val notif = Notification.Builder(this, CHANNEL)
      .setContentTitle(title)
      .setContentText(lastLine ?: "Say \"${WakeWord.phrase(this)} \u2026\" then keep talking")
      .setSmallIcon(android.R.drawable.ic_btn_speak_now)
      .setContentIntent(open)
      .addAction(
        android.R.drawable.ic_media_pause,
        if (state == VoiceState.OFF) "Resume" else "Pause",
        toggle,
      )
      .setOngoing(true)
      .build()
    if (Build.VERSION.SDK_INT >= 29) {
      startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
    } else {
      @Suppress("DEPRECATION")
      startForeground(NOTIF_ID, notif)
    }
  }

  private fun updateNotification() {
    if (destroying) return
    if (Looper.myLooper() == Looper.getMainLooper()) startForegroundCompat()
    else main.post { if (!destroying) startForegroundCompat() }
  }

  private fun ensureChannel() {
    val mgr = getSystemService(NotificationManager::class.java) ?: return
    if (mgr.getNotificationChannel(CHANNEL) == null) {
      mgr.createNotificationChannel(
        NotificationChannel(CHANNEL, "Voice listener", NotificationManager.IMPORTANCE_LOW)
      )
    }
  }

  private fun startListening(force: Boolean = false) {
    if (destroying) return
    if (!wanted()) {
      cancelRestart()
      stopRecognizer()
      setState(VoiceState.OFF)
      return
    }
    if (!modelReady()) {
      cancelRestart()
      stopRecognizer()
      setState(VoiceState.WAITING_MODEL)
      return
    }
    if (!force && recognizer != null && sessionActive && !restartPending) {
      setState(if (VoiceBus.busy) VoiceState.WORKING else VoiceState.LISTENING)
      return
    }
    if (!SpeechRecognizer.isRecognitionAvailable(this)) {
      Log.w(TAG, "recognizer unavailable")
      scheduleRestart(1_000L)
      return
    }

    cancelRestart()
    earlyHandler.removeCallbacksAndMessages(null)
    inputBuffer.reset()
    latestScheduledPauseMs = EARLY_PAUSE_MS
    earlyDispatchedNorm = ""

    val reuse = reuseNext && recognizer != null
    reuseNext = false
    if (!reuse) stopRecognizer()
    try {
      val r = if (reuse) {
        recognizer!!
      } else {
        SpeechRecognizer.createSpeechRecognizer(this).also {
          it.setRecognitionListener(listener)
          recognizer = it
        }
      }
      val i = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
        putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
        putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
        putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 3)
        // Natural 1150ms/850ms silence endpointing so mid-breath pauses never split multi-step or URL speech.
        putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 1150L)
        putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 850L)
      }
      val now = SystemClock.elapsedRealtime()
      startedAt = now
      lastCallbackAt = now
      sessionActive = true
      r.startListening(i)
      setState(if (VoiceBus.busy) VoiceState.WORKING else VoiceState.LISTENING)
      Log.i(TAG, "listening started (busy=${VoiceBus.busy}, chain=${CommandChainRunner.isChainWindowOpen()})")
    } catch (e: Exception) {
      Log.w(TAG, "start failed: ${e.message}")
      reuseNext = false
      stopRecognizer()
      errStreak++
      scheduleRestart(450L, reuse = false)
    }
  }

  private fun stopRecognizer() {
    sessionActive = false
    reuseNext = false
    earlyHandler.removeCallbacksAndMessages(null)
    CompanionStatus.reportRms(0f)
    try { recognizer?.cancel() } catch (_: Exception) {}
    try { recognizer?.destroy() } catch (_: Exception) {}
    recognizer = null
  }

  private fun cancelRestart() {
    restart.removeCallbacksAndMessages(null)
    restartPending = false
  }

  private fun scheduleRestart(waitMs: Long, reuse: Boolean = false) {
    restart.removeCallbacksAndMessages(null)
    if (destroying) return
    if (!wanted()) {
      reuseNext = false
      stopRecognizer()
      setState(VoiceState.OFF)
      return
    }
    if (!modelReady()) {
      reuseNext = false
      stopRecognizer()
      setState(VoiceState.WAITING_MODEL)
      return
    }
    sessionActive = false
    restartPending = true
    reuseNext = reuse && recognizer != null
    setState(if (VoiceBus.busy) VoiceState.WORKING else VoiceState.RESTARTING)
    restart.postDelayed({
      restartPending = false
      if (!destroying && wanted() && modelReady()) startListening()
    }, waitMs)
  }

  private val watchTick = object : Runnable {
    override fun run() {
      if (destroying) return
      when {
        !wanted() -> {
          if (VoiceBus.state != VoiceState.OFF) {
            cancelRestart()
            stopRecognizer()
            setState(VoiceState.OFF)
          }
        }
        !modelReady() -> {
          if (VoiceBus.state != VoiceState.WAITING_MODEL) {
            cancelRestart()
            stopRecognizer()
            setState(VoiceState.WAITING_MODEL)
          }
        }
        restartPending -> {
          // Scheduled restart already queued.
        }
        else -> {
          // Keep recognizer alive even while VoiceBus.busy == true so chaining never goes deaf.
          val stale = recognizer == null || !sessionActive ||
            SystemClock.elapsedRealtime() - lastCallbackAt > STALE_MS
          if (stale) {
            Log.i(TAG, "watchdog: restarting recognizer (busy=${VoiceBus.busy})")
            startListening(force = true)
          } else {
            setState(if (VoiceBus.busy) VoiceState.WORKING else VoiceState.LISTENING)
          }
        }
      }
      watch.postDelayed(this, WATCH_MS)
    }
  }

  private fun markAlive() {
    lastCallbackAt = SystemClock.elapsedRealtime()
  }

  /**
   * Streaming early-pause trigger: fires ONLY on verified fast deterministic hits
   * (1ms Tier-0 InstantGrammar or high-confidence L1 UI-Engram Reflex), never chopping
   * open-ended multi-step, messaging, dictation, or URL utterances mid-breath.
   */
  private val earlyPauseCheck = Runnable {
    if (destroying || !sessionActive || !wanted() || !modelReady()) return@Runnable
    if (earlyDispatchedNorm.isNotEmpty()) return@Runnable
    val partials = inputBuffer.latestCandidates()
    val ep = inputBuffer.latestEpoch()
    if (partials.isEmpty()) return@Runnable
    val previewCmd = CommandChainRunner.previewSpokenCommand(this@VoiceService, partials) ?: return@Runnable
    val warmSnap = SpeculativeTreeCache.peekLatestFresh()
    val fastReflex = CommandChainRunner.computePartialPauseMs(previewCmd, warmSnap) <= CommandChainRunner.FAST_PARTIAL_PAUSE_MS
    if (!fastReflex || !CommandChainRunner.canEarlyDispatch(previewCmd)) return@Runnable
    when (val routed = CommandChainRunner.routeSpokenCandidates(this@VoiceService, partials)) {
      is SpokenRoute.Accepted -> {
        earlyDispatchedNorm = CommandChainRunner.normalizePhrase(routed.command)
        Log.i(TAG, "early voice pass triggered (${latestScheduledPauseMs}ms): \"${routed.command}\"")
        val uttId = LifecycleFlightRecorder.recordHeard(
          source = "VOICE_EARLY",
          candidates = partials,
          chosenRaw = routed.command,
          wakeMatched = routed.viaWakeWord,
          wakeScorePct = routed.wakeScorePct,
          chainOpen = true,
          chainRemainingMs = CommandChainRunner.chainRemainingMs(),
          pauseMs = latestScheduledPauseMs,
          routeOutcome = "ACCEPTED",
          routeReason = "fast reflex early dispatch",
        )
        CommandChainRunner.submit(
          this@VoiceService,
          routed.command,
          fromVoice = true,
          capturedEpoch = ep,
          utteranceId = uttId,
        )
      }
      else -> {}
    }
  }

  private val listener = object : RecognitionListener {
    override fun onReadyForSpeech(params: Bundle?) = markAlive()
    override fun onBeginningOfSpeech() = markAlive()
    override fun onRmsChanged(rmsdB: Float) {
      markAlive()
      inputBuffer.pushRms(rmsdB)
      CompanionStatus.reportRms(rmsdB)
    }
    override fun onBufferReceived(buffer: ByteArray?) = markAlive()
    override fun onEndOfSpeech() {
      markAlive()
      inputBuffer.pushRms(0f)
      CompanionStatus.reportRms(0f)
    }
    override fun onEvent(eventType: Int, params: Bundle?) = markAlive()

    override fun onPartialResults(partialResults: Bundle?) {
      CoreScheduler.boostCurrentThreadRealtime()
      markAlive()
      val partials = partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
        ?.map { it.trim() }?.filter { it.isNotEmpty() }.orEmpty()
      if (partials.isEmpty()) return
      val ep = CommandChainRunner.currentStopEpoch
      val update = inputBuffer.pushPartial(partials, ep)
      if (CommandChainRunner.isChainWindowOpen() ||
        update.candidates.any { WakeWord.match(this@VoiceService, it) != null }
      ) {
        UiEngram.prefetchAsync()
        ControlService.instance?.prefetchSpeculativeAsync()
      }
      if (earlyDispatchedNorm.isEmpty() && update.candidates.isNotEmpty()) {
        val previewCmd = CommandChainRunner.previewSpokenCommand(this@VoiceService, update.candidates)
        val warmSnap = SpeculativeTreeCache.peekLatestFresh()
        val basePauseMs = if (previewCmd != null) {
          CommandChainRunner.computePartialPauseMs(previewCmd, warmSnap)
        } else {
          EARLY_PAUSE_MS
        }
        val isFast = basePauseMs <= FAST_EARLY_PAUSE_MS
        val targetPauseMs = inputBuffer.recommendedPauseMs(basePauseMs, isFast)
        // Jitter-free countdown: only reschedule when text genuinely changed or pause tightened!
        if (update.textChanged || targetPauseMs < latestScheduledPauseMs) {
          latestScheduledPauseMs = targetPauseMs
          earlyHandler.removeCallbacks(earlyPauseCheck)
          earlyHandler.postDelayed(earlyPauseCheck, targetPauseMs)
        }
      }
    }

    override fun onResults(results: Bundle?) {
      markAlive()
      earlyHandler.removeCallbacks(earlyPauseCheck)
      sessionActive = false
      if (!wanted()) {
        stopRecognizer()
        setState(VoiceState.OFF)
        return
      }
      if (!modelReady()) {
        stopRecognizer()
        setState(VoiceState.WAITING_MODEL)
        return
      }
      val buffered = inputBuffer.latestCandidates()
      val candidates = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)
        ?.filter { it.isNotBlank() }
        ?.ifEmpty { buffered }
        .orEmpty()
      val earlyNorm = earlyDispatchedNorm
      inputBuffer.reset()
      latestScheduledPauseMs = EARLY_PAUSE_MS
      earlyDispatchedNorm = ""
      errStreak = 0

      // Immediately schedule continuous listening BEFORE/WHILE the task runs on IO!
      scheduleRestart(40L, reuse = true)

      if (candidates.isNotEmpty()) {
        dispatchAmbient(candidates, earlyNorm)
      }
    }

    override fun onError(error: Int) {
      markAlive()
      earlyHandler.removeCallbacks(earlyPauseCheck)
      sessionActive = false
      if (!wanted()) {
        stopRecognizer()
        setState(VoiceState.OFF)
        return
      }
      if (!modelReady()) {
        stopRecognizer()
        setState(VoiceState.WAITING_MODEL)
        return
      }
      if (error == SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS) {
        Log.w(TAG, "mic permission lost — voice disabled")
        setEnabled(this@VoiceService, false)
        cancelRestart()
        stopRecognizer()
        setState(VoiceState.OFF)
        return
      }

      // Rescue recent partial speech if Android recognizer ended with NO_MATCH/TIMEOUT blip.
      val rescued = inputBuffer.latestCandidates()
      val partialAge = SystemClock.elapsedRealtime() - inputBuffer.latestAtMs()
      val earlyNorm = earlyDispatchedNorm
      inputBuffer.reset()
      latestScheduledPauseMs = EARLY_PAUSE_MS
      earlyDispatchedNorm = ""
      if (earlyNorm.isEmpty() && rescued.isNotEmpty() && partialAge in 0..2_500L) {
        Log.i(TAG, "rescuing partial transcript on error=$error: ${rescued.first()}")
        dispatchAmbient(rescued, "", sourceTag = "VOICE_RESCUED")
      }

      val elapsed = SystemClock.elapsedRealtime() - startedAt
      val quietEnd = error == SpeechRecognizer.ERROR_NO_MATCH ||
        error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT
      val rapid = elapsed in 0 until 650L
      errStreak = if (rapid) errStreak + 1 else 0
      val wait = when {
        quietEnd -> if (rapid) 220L else 60L
        error == SpeechRecognizer.ERROR_CLIENT ||
          error == SpeechRecognizer.ERROR_RECOGNIZER_BUSY ||
          error == SpeechRecognizer.ERROR_SERVER_DISCONNECTED -> if (rapid) 650L else 280L
        else -> 380L
      }
      val delay = if (errStreak >= 3) maxOf(wait, 900L) else wait
      if (!quietEnd || errStreak <= 2) {
        Log.i(TAG, "recognizer error: $error after ${elapsed}ms, retry ${delay}ms (busy=${VoiceBus.busy})")
      }
      scheduleRestart(delay, reuse = quietEnd)
    }
  }

  private fun modelReady(): Boolean =
    ModelStore.engine != null && ModelStore.loadedModel?.key == ModelStore.selectedModel(this).key

  private fun handleModelReadiness(ready: Boolean) {
    if (destroying) return
    if (!wanted()) {
      cancelRestart()
      stopRecognizer()
      setState(VoiceState.OFF)
      return
    }
    if (!ready) {
      cancelRestart()
      stopRecognizer()
      setState(VoiceState.WAITING_MODEL)
      return
    }
    startListening()
  }

  private fun handleBusyChange(busy: Boolean) {
    main.post {
      if (destroying) return@post
      if (!wanted()) {
        if (!busy) {
          cancelRestart()
          stopRecognizer()
          setState(VoiceState.OFF)
          stopSelf()
        }
        return@post
      }
      if (!modelReady()) {
        setState(VoiceState.WAITING_MODEL)
        return@post
      }
      // Keep mic OPEN when busy becomes true; just update state & notification!
      setState(if (busy) VoiceState.WORKING else VoiceState.LISTENING)
      updateNotification()
      if (!sessionActive && !restartPending) {
        startListening()
      }
    }
  }

  private fun dispatchAmbient(
    candidates: List<String>,
    supersedeEarlyNorm: String,
    sourceTag: String = "VOICE_FINAL",
  ) {
    if (!modelReady()) {
      Log.i(TAG, "ignored ambient speech (model not ready)")
      return
    }
    val chainWasOpen = CommandChainRunner.isChainWindowOpen()
    val chainRemBefore = CommandChainRunner.chainRemainingMs()
    when (val routed = CommandChainRunner.routeSpokenCandidates(this, candidates)) {
      is SpokenRoute.Ignored -> {
        val top = candidates.firstOrNull().orEmpty()
        val needsWake = routed.reason.contains("no wake word")
        LifecycleFlightRecorder.recordHeard(
          source = sourceTag,
          candidates = candidates,
          chosenRaw = top,
          wakeMatched = false,
          chainOpen = chainWasOpen,
          chainRemainingMs = chainRemBefore,
          routeOutcome = if (needsWake) "IGNORED_NO_WAKE_WORD" else "IGNORED_NON_COMMAND",
          routeReason = routed.reason,
        )
        if (needsWake && CommandChainRunner.isLikelyChainedCommand(top, justWoke = false)) {
          val wakePhrase = WakeWord.phrase(this)
          CompanionStatus.reportAction("Say \"$wakePhrase\" to wake", "Asleep")
          notifyLine("asleep \u2014 say \"$wakePhrase $top\"")
        }
        Log.i(
          TAG,
          "ignored speech (${routed.reason}): " +
            candidates.joinToString(" | ") { "\"$it\"" },
        )
      }
      is SpokenRoute.WokeOnly -> {
        LifecycleFlightRecorder.recordHeard(
          source = sourceTag,
          candidates = candidates,
          chosenRaw = candidates.firstOrNull().orEmpty(),
          wakeMatched = true,
          wakeScorePct = 100,
          chainOpen = true,
          chainRemainingMs = CommandChainRunner.chainRemainingMs(),
          routeOutcome = "WOKE_ONLY",
          routeReason = "chain window opened",
        )
        notifyLine("awake \u2014 go ahead with chained commands\u2026")
      }
      SpokenRoute.SessionClosed -> {
        LifecycleFlightRecorder.recordHeard(
          source = sourceTag,
          candidates = candidates,
          chosenRaw = candidates.firstOrNull().orEmpty(),
          wakeMatched = false,
          chainOpen = false,
          chainRemainingMs = 0L,
          routeOutcome = "SESSION_CLOSED",
          routeReason = "sleep phrase spoken",
        )
        notifyLine("chain paused \u2014 say \"${WakeWord.phrase(this)}\" next time")
      }
      is SpokenRoute.Accepted -> {
        val normCmd = CommandChainRunner.normalizePhrase(routed.command)
        if (supersedeEarlyNorm.isNotEmpty()) {
          val tailAfterEarly = if (normCmd == supersedeEarlyNorm) {
            ""
          } else if (normCmd.startsWith("$supersedeEarlyNorm ")) {
            normCmd.removePrefix(supersedeEarlyNorm).trim()
              .replace(Regex("^(?:and|then|aur|phir|karke)\\s+"), "").trim()
          } else null
          if (tailAfterEarly != null && tailAfterEarly.isEmpty() &&
            LifecycleFlightRecorder.confirmEarlyUtterance(supersedeEarlyNorm, candidates)
          ) {
            return
          }
        }
        val uttId = LifecycleFlightRecorder.recordHeard(
          source = sourceTag,
          candidates = candidates,
          chosenRaw = routed.command,
          wakeMatched = routed.viaWakeWord,
          wakeScorePct = routed.wakeScorePct,
          chainOpen = true,
          chainRemainingMs = CommandChainRunner.chainRemainingMs(),
          routeOutcome = "ACCEPTED",
          routeReason = if (routed.viaWakeWord) "wake word matched" else "active chain follow-up",
        )
        CommandChainRunner.submit(
          context = this,
          rawText = routed.command,
          fromVoice = true,
          supersedeEarlyNorm = supersedeEarlyNorm,
          utteranceId = uttId,
        )
      }
    }
  }

  private fun notifyLine(line: String) {
    Log.i(TAG, line)
    lastLine = line
    updateNotification()
  }

  private fun wanted(): Boolean =
    applicationContext.getSharedPreferences(PREFS, 0).getBoolean(KEY_VOICE, false)

  companion object {
    const val ACTION_VOICE_COMMAND = "com.gemmadive.app.VOICE_COMMAND"
    const val ACTION_TURING_SWEEP = "com.gemmadive.app.TURING_SWEEP"
    const val ACTION_TOGGLE = "com.gemmadive.app.TOGGLE_LISTENING"
    const val ACTION_QUICK_WAKE = "com.gemmadive.app.QUICK_WAKE"
    const val ACTION_REFRESH = "com.gemmadive.app.REFRESH"
    const val EXTRA_TEXT = "text"
    private const val CHANNEL = "voice"
    private const val NOTIF_ID = 2
    const val PREFS = "gemmadive"
    const val KEY_VOICE = "voice_on"
    @Volatile var alive: Boolean = false

    fun setEnabled(context: Context, on: Boolean) {
      context.getSharedPreferences(PREFS, 0).edit().putBoolean(KEY_VOICE, on).apply()
    }
  }
}
