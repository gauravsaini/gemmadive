package com.gemmadive.app

import android.app.StatusBarManager
import android.content.ActivityNotFoundException
import android.content.ComponentName
import android.content.Intent
import android.graphics.drawable.Animatable2
import android.graphics.drawable.AnimatedVectorDrawable
import android.graphics.drawable.Drawable
import android.graphics.drawable.Icon
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.SystemClock
import android.provider.Settings
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {

  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

  private lateinit var statusText: TextView
  private lateinit var modelInfoText: TextView
  private lateinit var logText: TextView
  private lateinit var debugInspectorText: TextView
  private lateinit var debugToggleButton: Button
  private lateinit var progress: ProgressBar
  private lateinit var instructionInput: EditText
  private lateinit var runButton: Button
  private lateinit var stopButton: Button
  private lateinit var voiceToggle: Button
  private lateinit var micButton: Button
  private lateinit var riskSoundButton: Button
  private lateinit var floatingPillButton: Button
  private lateinit var modelE2bButton: Button
  private lateinit var modelE4bButton: Button
  private lateinit var wakeWordInput: EditText

  private var engine: GemmaEngine? = null
  private var modelJob: Job? = null
  private var modelReady = false
  private var statusPoll: Job? = null
  private var lastVoiceEnsureAt = 0L
  private var permissionRequestPending = false
  private var askedStorageAccessThisSession = false
  private var storageAccessWaiter: CompletableDeferred<Unit>? = null
  private val controlsWait = ControlsWait()
  private var pendingQuickWake = false

  private val storageAccessLauncher = registerForActivityResult(
    ActivityResultContracts.StartActivityForResult()
  ) {
    storageAccessWaiter?.complete(Unit)
    storageAccessWaiter = null
  }

  private val voiceLauncher = registerForActivityResult(
    ActivityResultContracts.StartActivityForResult()
  ) { res ->
    if (res.resultCode == RESULT_OK) {
      val heard = res.data?.getStringArrayListExtra(RecognizerIntent.EXTRA_RESULTS)
        ?.firstOrNull { it.isNotBlank() }.orEmpty()
      if (heard.isNotEmpty()) submitInstruction(heard)
      else appendLog("nothing heard — try again")
    } else {
      appendLog("voice cancelled")
    }
  }

  private val modelFolderLauncher = registerForActivityResult(
    ActivityResultContracts.OpenDocumentTree()
  ) { uri ->
    if (uri == null) return@registerForActivityResult
    try {
      contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
    } catch (e: SecurityException) {
      appendLog("folder access may not persist: ${e.message}")
    }
    scope.launch {
      val found = withContext(Dispatchers.IO) { ExternalModels.scanTree(this@MainActivity, uri) }
      if (found.isEmpty()) {
        appendLog("no E2B/E4B .litertlm files found in that folder")
        return@launch
      }
      found.forEach { (model, ref) ->
        ModelStore.saveExternal(
          this@MainActivity,
          model,
          ref.uri,
          ref.name,
          ref.size,
          "External folder",
        )
      }
      val selected = ModelStore.selectedModel(this@MainActivity)
      val target = if (found.containsKey(selected)) selected else found.keys.first()
      appendLog("external models: " + found.entries.joinToString { "${it.key.shortName}=${it.value.name}" })
      switchModel(target, reload = true)
    }
  }

  private val modelFileLauncher = registerForActivityResult(
    ActivityResultContracts.OpenDocument()
  ) { uri ->
    if (uri == null) return@registerForActivityResult
    try {
      contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
    } catch (e: SecurityException) {
      appendLog("file access may not persist: ${e.message}")
    }
    scope.launch {
      val ref = withContext(Dispatchers.IO) { ExternalModels.queryFile(this@MainActivity, uri) }
      val name = ref?.name ?: "external-model.litertlm"
      val current = ModelStore.selectedModel(this@MainActivity)
      val detected = ModelCatalog.detectFromName(name) ?: current
      ModelStore.saveExternal(
        this@MainActivity,
        detected,
        uri,
        name,
        ref?.size ?: 0L,
        "External file",
      )
      appendLog("external ${detected.shortName}: $name")
      switchModel(detected, reload = true)
    }
  }

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    PerfAnalytics.init(this)
    LifecycleFlightRecorder.init(this)
    UiEngram.init(this)
    setContentView(R.layout.activity_main)
    val liveVer = try {
      packageManager.getPackageInfo(packageName, 0).versionName?.takeIf { it.isNotBlank() }
    } catch (_: Exception) {
      null
    } ?: "1.6.2"
    findViewById<TextView>(R.id.versionBadge)?.text = if (liveVer.startsWith("v")) liveVer else "v$liveVer"
    statusText = findViewById(R.id.statusText)
    modelInfoText = findViewById(R.id.modelInfoText)
    logText = findViewById(R.id.logText)
    debugInspectorText = findViewById(R.id.debugInspectorText)
    debugToggleButton = findViewById(R.id.debugToggleButton)
    debugToggleButton.setOnClickListener {
      val next = !LifecycleFlightRecorder.isInspectorVisible(this)
      LifecycleFlightRecorder.setInspectorVisible(this, next)
      refreshDebugInspector()
    }
    findViewById<Button>(R.id.debugCopyButton).setOnClickListener {
      val dump = LifecycleFlightRecorder.formatInspectorReport(maxUtterances = 16)
      val cm = getSystemService(android.content.ClipboardManager::class.java)
      cm?.setPrimaryClip(android.content.ClipData.newPlainText("GemmaDive Flight Recorder", dump))
      Toast.makeText(this, "Copied debug lifecycle dump", Toast.LENGTH_SHORT).show()
    }
    findViewById<Button>(R.id.debugClearButton).setOnClickListener {
      LifecycleFlightRecorder.clearInMemory()
      refreshDebugInspector()
    }
    refreshDebugInspector()
    progress = findViewById(R.id.downloadProgress)
    instructionInput = findViewById(R.id.instructionInput)
    runButton = findViewById(R.id.runButton)
    stopButton = findViewById(R.id.stopButton)

    val buffered = CommandChainRunner.drainBufferedLogs()
    if (buffered.isNotEmpty()) {
      logText.text = buffered.joinToString("\n", postfix = "\n")
    }
    CommandChainRunner.uiLogger = ::appendLog

    modelE2bButton = findViewById(R.id.modelE2bButton)
    modelE4bButton = findViewById(R.id.modelE4bButton)
    modelE2bButton.setOnClickListener { switchModel(ModelCatalog.E2B) }
    modelE4bButton.setOnClickListener { switchModel(ModelCatalog.E4B) }
    findViewById<Button>(R.id.pickModelDirButton).setOnClickListener {
      modelFolderLauncher.launch(null)
    }
    findViewById<Button>(R.id.pickModelFileButton).setOnClickListener {
      modelFileLauncher.launch(arrayOf("*/*"))
    }

    findViewById<Button>(R.id.enableAccessButton).setOnClickListener {
      controlsWait.begin(SystemClock.uptimeMillis())
      startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
    }
    findViewById<Button>(R.id.appInfoButton).setOnClickListener {
      openAppInfoForRestrictedSettings()
    }
    findViewById<Button>(R.id.addQuickTileButton).setOnClickListener {
      requestQuickSettingsTile()
    }
    findViewById<Button>(R.id.pinWidgetButton).setOnClickListener {
      requestHomeWidget()
    }
    runButton.setOnClickListener { submitInstruction(instructionInput.text.toString()) }
    voiceToggle = findViewById(R.id.voiceToggleButton)
    voiceToggle.setOnClickListener { toggleVoice() }
    micButton = findViewById(R.id.micButton)
    micButton.setOnClickListener { startVoiceInput() }
    stopButton.setOnClickListener {
      CommandChainRunner.stopAll("stopped")
    }
    riskSoundButton = findViewById(R.id.riskSoundButton)
    riskSoundButton.setOnClickListener { toggleRiskSound() }
    floatingPillButton = findViewById(R.id.floatingPillButton)
    floatingPillButton.setOnClickListener { toggleFloatingPill() }

    wakeWordInput = findViewById(R.id.wakeWordInput)
    wakeWordInput.setText(WakeWord.phrase(this))
    findViewById<Button>(R.id.saveWakeWordButton).setOnClickListener { saveWakeWord() }

    pendingQuickWake = isWidgetWakeIntent(intent)
    updateRiskSound()
    updateFloatingPillButton()
    updateVoiceToggle()
    updateModelButtons(ModelStore.selectedModel(this))
    modelJob = scope.launch { prepareModel() }
    maybeEnsureVoiceService()
  }

  override fun onNewIntent(intent: Intent) {
    super.onNewIntent(intent)
    setIntent(intent)
    if (isWidgetWakeIntent(intent)) {
      pendingQuickWake = true
      maybeTriggerPendingQuickWake()
    }
  }

  private fun isWidgetWakeIntent(source: Intent?): Boolean =
    source?.action == ACTION_WIDGET_WAKE &&
      (source.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) == 0

  private fun openAppInfoForRestrictedSettings() {
    controlsWait.begin(SystemClock.uptimeMillis())
    appendLog("App Info: tap ⋮ (top-right) → Allow restricted settings, then enable Accessibility")
    try {
      startActivity(
        Intent(
          Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
          Uri.parse("package:$packageName"),
        )
      )
    } catch (e: Exception) {
      appendLog("could not open App Info: ${e.message}")
    }
  }

  private fun requestQuickSettingsTile() {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
      Toast.makeText(this, "Add GemmaDive manually from Quick Settings edit", Toast.LENGTH_LONG).show()
      appendLog("Quick Settings: swipe down notification shade → Edit → drag GemmaDive tile")
      return
    }
    val manager = getSystemService(StatusBarManager::class.java)
    if (manager == null) {
      appendLog("StatusBarManager unavailable — add GemmaDive manually in Quick Settings")
      return
    }
    manager.requestAddTileService(
      ComponentName(this, DiveTileService::class.java),
      getString(R.string.app_name),
      Icon.createWithResource(this, R.drawable.ic_qs_gemmadive),
      mainExecutor,
    ) { result ->
      when (result) {
        StatusBarManager.TILE_ADD_REQUEST_RESULT_TILE_ADDED ->
          appendLog("Quick Settings tile added")
        StatusBarManager.TILE_ADD_REQUEST_RESULT_TILE_ALREADY_ADDED -> {
          Toast.makeText(this, "GemmaDive tile is already in Quick Settings", Toast.LENGTH_SHORT).show()
          appendLog("Quick Settings tile already added")
        }
        StatusBarManager.TILE_ADD_REQUEST_RESULT_TILE_NOT_ADDED -> Unit
        else -> appendLog("Add GemmaDive tile manually from Quick Settings")
      }
    }
  }

  private fun requestHomeWidget() {
    val pinned = DiveWidgetProvider.requestPin(this)
    if (pinned) {
      appendLog("Home Screen widget pin requested")
      DiveWidgetProvider.refresh(this)
    } else {
      Toast.makeText(this, "Long-press Home Screen → Widgets → GemmaDive", Toast.LENGTH_LONG).show()
      appendLog("launcher does not support direct pin — add GemmaDive from Widgets tray")
    }
  }

  private fun maybeTriggerPendingQuickWake() {
    if (!pendingQuickWake) return
    if (!isModelReady() || ControlService.instance == null) return
    pendingQuickWake = false
    ensureVoiceService()
    if (VoiceService.alive) {
      CommandChainRunner.openChainWindow(justWoke = true)
      appendLog("quick wake active — speak commands back-to-back")
      DiveWidgetProvider.refresh(this)
      updateVoiceToggle()
    }
  }

  private fun saveWakeWord() {
    val raw = wakeWordInput.text.toString()
    if (raw.isNotBlank() && WakeWord.candidate(raw) == null) {
      appendLog("wake word needs ${WakeWord.MIN_LENGTH}-${WakeWord.MAX_LENGTH} letters or digits")
      return
    }
    val updated = WakeWord.setPhrase(this, raw)
    wakeWordInput.setText(updated)
    appendLog("wake word: \"$updated\"")
    refreshVoiceNotification()
  }

  private fun refreshVoiceNotification() {
    val voiceOn = getSharedPreferences(VoiceService.PREFS, 0)
      .getBoolean(VoiceService.KEY_VOICE, false)
    if (!voiceOn) return
    val svc = Intent(this, VoiceService::class.java).setAction(VoiceService.ACTION_REFRESH)
    try {
      if (Build.VERSION.SDK_INT >= 26) startForegroundService(svc) else startService(svc)
    } catch (e: Exception) {
      appendLog("voice refresh skipped: ${e.message}")
    }
  }

  private fun toggleRiskSound() {
    if (!isModelReady()) {
      appendLog("model loading — risk sound disabled until ready")
      return
    }
    RiskSound.setEnabled(this, !RiskSound.isEnabled(this))
    updateRiskSound()
  }

  private fun toggleFloatingPill() {
    val next = !CompanionStatus.isEnabled(this)
    CompanionStatus.setEnabled(this, next)
    updateFloatingPillButton()
    appendLog(if (next) "floating status pill on" else "floating status pill off")
  }

  private fun updateFloatingPillButton() {
    if (!::floatingPillButton.isInitialized) return
    val on = CompanionStatus.isEnabled(this)
    floatingPillButton.setBackgroundResource(if (on) R.drawable.bg_segment_on else R.drawable.bg_segment_off)
    floatingPillButton.setTextColor(getColor(if (on) R.color.gd_text_primary else R.color.gd_text_secondary))
    floatingPillButton.text = if (on) "Status pill: on" else "Status pill: off"
  }

  private fun updateRiskSound() {
    runOnUiThread {
      val ready = isModelReady()
      val on = RiskSound.isEnabled(this)
      riskSoundButton.isEnabled = ready
      riskSoundButton.alpha = if (ready) 1f else 0.55f
      riskSoundButton.setBackgroundResource(if (on && ready) R.drawable.bg_segment_on else R.drawable.bg_segment_off)
      riskSoundButton.setTextColor(getColor(if (on && ready) R.color.gd_text_primary else R.color.gd_text_secondary))
      riskSoundButton.text = if (on) "Risk sound: on" else "Risk sound: off"
    }
  }

  private fun isModelReady(): Boolean =
    ModelStore.engine != null && ModelStore.loadedModel?.key == ModelStore.selectedModel(this).key

  private fun ensureVoiceService() {
    if (!isModelReady()) return
    if (!getSharedPreferences(VoiceService.PREFS, 0).getBoolean(VoiceService.KEY_VOICE, false)) return
    if (VoiceService.alive || permissionRequestPending) return
    val need = mutableListOf<String>()
    if (checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) !=
      android.content.pm.PackageManager.PERMISSION_GRANTED
    ) need.add(android.Manifest.permission.RECORD_AUDIO)
    if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(
        android.Manifest.permission.POST_NOTIFICATIONS
      ) != android.content.pm.PackageManager.PERMISSION_GRANTED
    ) need.add(android.Manifest.permission.POST_NOTIFICATIONS)
    if (need.isNotEmpty()) {
      permissionRequestPending = true
      requestPermissions(need.toTypedArray(), 2002)
      return
    }
    startVoiceService()
  }

  private fun maybeEnsureVoiceService() {
    if (!isModelReady()) return
    val wanted = getSharedPreferences(VoiceService.PREFS, 0)
      .getBoolean(VoiceService.KEY_VOICE, false)
    if (!wanted || VoiceService.alive) return
    val now = SystemClock.elapsedRealtime()
    if (now - lastVoiceEnsureAt < 2_500L) return
    lastVoiceEnsureAt = now
    ensureVoiceService()
  }

  private fun startVoiceInput() {
    if (!isModelReady()) {
      appendLog("model loading — mic disabled until ready")
      return
    }
    if (ControlService.instance == null) {
      appendLog("control off — enable accessibility first")
      return
    }
    val voiceOn = getSharedPreferences(VoiceService.PREFS, 0)
      .getBoolean(VoiceService.KEY_VOICE, false)
    if (voiceOn && VoiceService.alive) {
      CommandChainRunner.openChainWindow(justWoke = true)
      appendLog("persistent voice awake — speak commands continuously now")
      updateVoiceToggle()
      return
    }
    if (!SpeechRecognizer.isRecognitionAvailable(this)) {
      appendLog("voice input not available on this device")
      return
    }
    val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
      putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
      putExtra(RecognizerIntent.EXTRA_PROMPT, "Tell GemmaDive what to do\u2026")
    }
    try {
      voiceLauncher.launch(intent)
    } catch (e: ActivityNotFoundException) {
      appendLog("no voice recognizer found")
    } catch (e: Exception) {
      appendLog("mic failed: ${e.message}")
    }
  }

  /** Unified entry for typed and mic instructions -> feeds CommandChainRunner FIFO queue. */
  private fun submitInstruction(text: String) {
    val instruction = text.trim()
    if (instruction.isEmpty()) return
    if (!isModelReady()) {
      appendLog("model loading — wait until ready")
      updateStatus()
      return
    }
    instructionInput.setText(instruction)
    CommandChainRunner.submit(this, instruction, fromVoice = false)
  }

  private fun toggleVoice() {
    if (!isModelReady()) {
      appendLog("model loading — voice disabled until ready")
      return
    }
    val wanted = getSharedPreferences(VoiceService.PREFS, 0)
      .getBoolean(VoiceService.KEY_VOICE, false)
    if (wanted) {
      VoiceService.setEnabled(this, false)
      CommandChainRunner.closeChainWindow()
      stopService(Intent(this, VoiceService::class.java))
      updateVoiceToggle()
      appendLog("background voice off")
      return
    }
    val need = mutableListOf<String>()
    if (checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) !=
      android.content.pm.PackageManager.PERMISSION_GRANTED
    ) need.add(android.Manifest.permission.RECORD_AUDIO)
    if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(
        android.Manifest.permission.POST_NOTIFICATIONS
      ) != android.content.pm.PackageManager.PERMISSION_GRANTED
    ) need.add(android.Manifest.permission.POST_NOTIFICATIONS)
    if (need.isNotEmpty()) {
      permissionRequestPending = true
      requestPermissions(need.toTypedArray(), 2002)
      return
    }
    startVoiceService()
  }

  private fun startVoiceService() {
    if (!isModelReady()) {
      VoiceService.setEnabled(this, false)
      updateVoiceToggle()
      appendLog("model loading — voice disabled until ready")
      return
    }
    VoiceService.setEnabled(this, true)
    val svc = Intent(this, VoiceService::class.java)
    if (Build.VERSION.SDK_INT >= 26) startForegroundService(svc) else startService(svc)
    appendLog("persistent voice on — say \"${WakeWord.phrase(this)}\" once, then keep talking")
    updateVoiceToggle()
  }

  private fun updateVoiceToggle() {
    runOnUiThread {
      if (!::voiceToggle.isInitialized) return@runOnUiThread
      val ready = isModelReady()
      val wanted = getSharedPreferences(VoiceService.PREFS, 0)
        .getBoolean(VoiceService.KEY_VOICE, false)
      val queued = CommandChainRunner.queuedCount()
      val awake = CommandChainRunner.isChainWindowOpen()
      voiceToggle.isEnabled = ready
      voiceToggle.alpha = if (ready) 1f else 0.55f
      val active = ready && wanted && (VoiceBus.busy || awake || VoiceBus.state == VoiceState.LISTENING || VoiceBus.state == VoiceState.RESTARTING)
      voiceToggle.setBackgroundResource(if (active) R.drawable.bg_segment_on else R.drawable.bg_btn_secondary)
      voiceToggle.setTextColor(getColor(if (active) R.color.gd_accent else R.color.gd_text_primary))
      voiceToggle.text = when {
        !ready -> "Voice: disabled (model loading)"
        !wanted -> "Voice: off"
        VoiceBus.busy || VoiceBus.state == VoiceState.WORKING ->
          if (queued > 0) "Voice: chaining (+$queued)\u2026" else "Voice: working + listening"
        awake -> "Voice: on (chain awake)"
        VoiceBus.state == VoiceState.LISTENING ||
          VoiceBus.state == VoiceState.RESTARTING -> "Voice: on"
        else -> "Voice: starting\u2026"
      }
    }
  }

  override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<String>, grantResults: IntArray) {
    super.onRequestPermissionsResult(requestCode, permissions, grantResults)
    if (requestCode != 2002) return
    permissionRequestPending = false
    if (grantResults.all { it == android.content.pm.PackageManager.PERMISSION_GRANTED }) {
      startVoiceService()
    } else {
      VoiceService.setEnabled(this, false)
      updateVoiceToggle()
      appendLog("mic permission denied — voice stays off")
    }
  }

  override fun onResume() {
    super.onResume()
    if (ControlService.isEnabled(this) && ControlService.instance == null) {
      controlsWait.begin(SystemClock.uptimeMillis())
    }
    updateModelButtons(ModelStore.selectedModel(this))
    updateStatus()
    updateVoiceToggle()
    DiveWidgetProvider.refresh(this)
  }

  private var logoAnimatable: AnimatedVectorDrawable? = null
  private val logoLoopCallback = object : Animatable2.AnimationCallback() {
    override fun onAnimationEnd(drawable: Drawable?) {
      logoAnimatable?.let { avd ->
        findViewById<ImageView>(R.id.headerLogoImage)?.post {
          if (logoAnimatable === avd) avd.start()
        }
      }
    }
  }

  private fun startHeaderLogoAnimation() {
    val logo = findViewById<ImageView>(R.id.headerLogoImage) ?: return
    val avd = logo.drawable as? AnimatedVectorDrawable ?: return
    logoAnimatable = avd
    avd.unregisterAnimationCallback(logoLoopCallback)
    avd.registerAnimationCallback(logoLoopCallback)
    if (!avd.isRunning) avd.start()
  }

  private fun stopHeaderLogoAnimation() {
    logoAnimatable?.let { avd ->
      avd.unregisterAnimationCallback(logoLoopCallback)
      avd.stop()
    }
    logoAnimatable = null
  }

  override fun onStart() {
    super.onStart()
    startHeaderLogoAnimation()
    VoiceBus.onStateChanged = { runOnUiThread { updateVoiceToggle() } }
    LifecycleFlightRecorder.onUpdated = { runOnUiThread { refreshDebugInspector() } }
    refreshDebugInspector()
    updateVoiceToggle()
    statusPoll?.cancel()
    statusPoll = scope.launch {
      while (true) {
        updateStatus()
        kotlinx.coroutines.delay(1000)
      }
    }
  }

  override fun onStop() {
    stopHeaderLogoAnimation()
    statusPoll?.cancel()
    statusPoll = null
    VoiceBus.onStateChanged = null
    LifecycleFlightRecorder.onUpdated = null
    super.onStop()
  }

  override fun onDestroy() {
    if (CommandChainRunner.uiLogger != null) {
      CommandChainRunner.uiLogger = null
    }
    scope.cancel()
    super.onDestroy()
  }

  private fun refreshDebugInspector() {
    if (!::debugInspectorText.isInitialized || !::debugToggleButton.isInitialized) return
    val visible = LifecycleFlightRecorder.isInspectorVisible(this)
    debugToggleButton.text = if (visible) "Hide" else "Show"
    debugInspectorText.visibility = if (visible) View.VISIBLE else View.GONE
    if (visible) {
      debugInspectorText.text = LifecycleFlightRecorder.formatInspectorReport(maxUtterances = 8)
    }
  }

  private fun appendLog(s: String) {
    runOnUiThread {
      logText.append(s + "\n")
    }
  }

  private fun switchModel(model: DiveModel, reload: Boolean = false) {
    val changed = ModelStore.setSelected(this, model)
    updateModelButtons(model)
    if (!reload && !changed) {
      modelJob?.cancel()
      modelJob = scope.launch { prepareModel() }
      return
    }
    CommandChainRunner.stopAll("model switch")
    appendLog("model selected: ${model.shortName}")
    ModelStore.reload(this)
    updateStatus()
    modelJob?.cancel()
    modelJob = scope.launch { prepareModel() }
  }

  private fun updateModelButtons(selected: DiveModel) {
    if (!::modelE2bButton.isInitialized || !::modelE4bButton.isInitialized) return
    val e2b = selected.key == ModelCatalog.E2B.key
    modelE2bButton.isSelected = e2b
    modelE2bButton.alpha = 1f
    modelE2bButton.setBackgroundResource(if (e2b) R.drawable.bg_segment_on else R.drawable.bg_segment_off)
    modelE2bButton.setTextColor(getColor(if (e2b) R.color.gd_text_primary else R.color.gd_text_secondary))
    modelE2bButton.text = if (e2b) "E2B · active" else "E2B"
    modelE4bButton.isSelected = !e2b
    modelE4bButton.alpha = 1f
    modelE4bButton.setBackgroundResource(if (!e2b) R.drawable.bg_segment_on else R.drawable.bg_segment_off)
    modelE4bButton.setTextColor(getColor(if (!e2b) R.color.gd_text_primary else R.color.gd_text_secondary))
    modelE4bButton.text = if (!e2b) "E4B · active" else "E4B"
  }

  private fun updateStatus() {
    val selected = ModelStore.selectedModel(this)
    val live = ModelStore.engine
    val ready = live != null && ModelStore.loadedModel?.key == selected.key
    engine = if (ready) live else null
    modelReady = ready
    val svcOn = ControlService.instance != null
    val svcEnabled = ControlService.isEnabled(this)
    val downloading = ModelStore.dlActive && ModelStore.dlModelKey == selected.key
    val done = ModelStore.dlDone
    val total = ModelStore.dlTotal
    val external = ModelStore.externalSource(this, selected)
    val source = when {
      downloading -> "Downloading to Download/GemmaDive"
      ready && ModelStore.activeSource.isNotBlank() -> ModelStore.activeSource
      external != null -> "${external.origin}: ${external.displayName}"
      else -> ""
    }
    runOnUiThread {
      if (downloading) {
        progress.visibility = View.VISIBLE
        progress.progress = if (total > 0) ((done * 100) / total).toInt().coerceIn(0, 100) else 0
        modelInfoText.text = "${selected.shortName}: downloading ${done / 1_000_000}MB" +
          if (total > 0) " / ${total / 1_000_000}MB" else ""
      } else {
        progress.visibility = View.GONE
        val state = when {
          ready -> "ready"
          ModelStore.switching || ModelStore.loading -> "loading\u2026"
          ModelStore.lastError != null -> "error: ${ModelStore.lastError}"
          else -> "not loaded"
        }
        modelInfoText.text = "${selected.shortName}: $state" +
          if (source.isNotBlank() && ready) " \u00B7 $source" else ""
      }
      val waitState = controlsWait.advance(SystemClock.uptimeMillis(), svcOn, svcEnabled)
      val control = when {
        svcOn -> "on"
        waitState == ControlsWait.Result.WAIT || svcEnabled -> "reconnecting\u2026"
        waitState == ControlsWait.Result.TIMEOUT -> "rebind timed out — toggle Accessibility"
        else -> "OFF \u2014 enable accessibility"
      }
      statusText.text = "Model: ${selected.shortName} ${if (ready) "ready" else "not ready"} | " +
        "Control: $control"
      runButton.isEnabled = ready && svcOn
      micButton.isEnabled = ready && svcOn
      voiceToggle.isEnabled = ready
      riskSoundButton.isEnabled = ready
      updateRiskSound()
      updateVoiceToggle()
      updateModelButtons(selected)
    }
    if (ready) {
      maybeEnsureVoiceService()
      if (svcOn) maybeTriggerPendingQuickWake()
    }
  }

  private suspend fun prepareModel() {
    val model = ModelStore.selectedModel(this)
    updateModelButtons(model)
    if (ModelStore.engine != null && ModelStore.loadedModel?.key == model.key) {
      engine = ModelStore.engine
      modelReady = true
      progress.visibility = View.GONE
      updateStatus()
      return
    }

    appendLog("checking Downloads for ${model.shortName}\u2026")
    var hasLocalModel = ModelStore.hasSource(this, model)
    if (!hasLocalModel &&
      Build.VERSION.SDK_INT >= Build.VERSION_CODES.R &&
      !Environment.isExternalStorageManager() &&
      !askedStorageAccessThisSession
    ) {
      askedStorageAccessThisSession = true
      appendLog("grant Downloads file access to check existing ${model.shortName} model\u2026")
      val waiter = CompletableDeferred<Unit>()
      storageAccessWaiter = waiter
      val launched = try {
        storageAccessLauncher.launch(
          Intent(
            Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
            Uri.parse("package:$packageName"),
          )
        )
        true
      } catch (_: Exception) {
        try {
          storageAccessLauncher.launch(Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION))
          true
        } catch (_: Exception) {
          storageAccessWaiter = null
          false
        }
      }
      if (launched) waiter.await()
      hasLocalModel = ModelStore.hasSource(this, model)
    }

    if (hasLocalModel) {
      appendLog("found ${model.shortName} in Downloads \u2014 skipping download")
    } else {
      val dl = ModelDownloader(this)
      if (!dl.isDownloaded(model)) {
        ModelStore.ensureDownload(this, model)
        appendLog("not in Downloads \u2014 downloading ${model.shortName} to Download/GemmaDive\u2026")
        while (ModelStore.selectedModel(this).key == model.key) {
          if (ModelStore.engine != null && ModelStore.loadedModel?.key == model.key) break
          if (!ModelStore.dlActive) {
            if (ModelStore.dlError != null) {
              appendLog("download failed: ${ModelStore.dlError}")
              progress.visibility = View.GONE
              updateStatus()
              return
            }
            if (dl.isDownloaded(model)) break
          }
          updateStatus()
          kotlinx.coroutines.delay(300)
        }
        progress.visibility = View.GONE
        if (ModelStore.selectedModel(this).key != model.key) return
      }
    }

    if (ModelStore.selectedModel(this).key != model.key) return
    if (ModelStore.engine == null && !ModelStore.loading && !ModelStore.switching) {
      ModelStore.ensure(this)
    }
    appendLog("loading ${model.shortName}\u2026")
    var missingTicks = 0
    while (ModelStore.selectedModel(this).key == model.key) {
      val live = ModelStore.engine
      if (live != null && ModelStore.loadedModel?.key == model.key) {
        engine = live
        modelReady = true
        appendLog("model ready: ${model.shortName} (${ModelStore.activeSource})")
        break
      }
      if (ModelStore.lastError != null && !ModelStore.loading && !ModelStore.switching) {
        appendLog("engine failed: ${ModelStore.lastError}")
        break
      }
      if (!ModelStore.loading && !ModelStore.switching && ModelStore.engine == null) {
        if (!ModelStore.hasSource(this, model)) {
          missingTicks++
          if (missingTicks >= 2) {
            appendLog("model file missing for ${model.shortName}")
            break
          }
        } else {
          ModelStore.ensure(this)
        }
      }
      kotlinx.coroutines.delay(300)
    }
    updateStatus()
  }

  companion object {
    const val ACTION_WIDGET_WAKE = "com.gemmadive.app.WIDGET_WAKE"
  }
}
