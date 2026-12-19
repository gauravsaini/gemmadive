package com.gemmadive.app

import android.content.Context
import android.net.Uri
import android.os.SystemClock
import android.util.Log
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

private const val TAG = "ModelStore"
private const val MODEL_PREFS = "gemmadive_model"
private const val KEY_SELECTED = "selected_model"
private const val KEY_EXT_URI = "external_uri_"
private const val KEY_EXT_NAME = "external_name_"
private const val KEY_EXT_SIZE = "external_size_"
private const val KEY_EXT_ORIGIN = "external_origin_"

/** Process-scoped model ownership for both E2B and E4B. The engine can load
    from public Download/GemmaDive, an external SAF folder/file, or a legacy
    app-files copy. Switching models closes the old engine before allocating the
    new one, and downloads remain owned by the process scope across UI death. */
object ModelStore {
  @Volatile var onReadinessChanged: ((Boolean) -> Unit)? = null
  @Volatile var engine: GemmaEngine? = null
    private set
  @Volatile var loadedModel: DiveModel? = null
    private set
  @Volatile var activeSource: String = ""
    private set
  @Volatile var loading = false
    private set
  @Volatile var switching = false
    private set
  @Volatile var lastError: String? = null
    private set

  @Volatile var dlActive = false
    private set
  @Volatile var dlModelKey: String? = null
    private set
  @Volatile var dlDone = 0L
    private set
  @Volatile var dlTotal = 0L
    private set
  @Volatile var dlError: String? = null
    private set

  private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
  private val engineMutex = Mutex()
  private var loadGeneration = 0L
  private var currentPrepared: PreparedModel? = null
  private var dlJob: Job? = null

  private fun prefs(ctx: Context) =
    ctx.applicationContext.getSharedPreferences(MODEL_PREFS, 0)

  fun selectedModel(ctx: Context): DiveModel =
    ModelCatalog.byKey(prefs(ctx).getString(KEY_SELECTED, ModelCatalog.DEFAULT.key))

  /** Persist selection without reloading; returns true when the selection changed. */
  fun setSelected(ctx: Context, model: DiveModel): Boolean {
    val app = ctx.applicationContext
    val changed = selectedModel(app).key != model.key
    prefs(app).edit().putString(KEY_SELECTED, model.key).apply()
    return changed
  }

  fun saveExternal(
    ctx: Context,
    model: DiveModel,
    uri: Uri,
    name: String,
    size: Long = 0L,
    origin: String = "External folder",
  ) {
    prefs(ctx).edit()
      .putString(KEY_EXT_URI + model.key, uri.toString())
      .putString(KEY_EXT_NAME + model.key, name)
      .putLong(KEY_EXT_SIZE + model.key, size)
      .putString(KEY_EXT_ORIGIN + model.key, origin)
      .apply()
    Log.i(TAG, "external ${model.shortName} set: $name ($origin)")
  }

  fun clearExternal(ctx: Context, model: DiveModel) {
    prefs(ctx).edit()
      .remove(KEY_EXT_URI + model.key)
      .remove(KEY_EXT_NAME + model.key)
      .remove(KEY_EXT_SIZE + model.key)
      .remove(KEY_EXT_ORIGIN + model.key)
      .apply()
  }

  fun externalSource(ctx: Context, model: DiveModel): ModelSource.Document? {
    val p = prefs(ctx)
    val uri = p.getString(KEY_EXT_URI + model.key, null)?.takeIf { it.isNotBlank() }
      ?.let(Uri::parse) ?: return null
    val name = p.getString(KEY_EXT_NAME + model.key, null)?.takeIf { it.isNotBlank() } ?: model.file
    val size = p.getLong(KEY_EXT_SIZE + model.key, 0L)
    val origin = p.getString(KEY_EXT_ORIGIN + model.key, null)?.takeIf { it.isNotBlank() }
      ?: "External folder"
    return ModelSource.Document(uri, name, origin, size)
  }

  private fun resolveSource(
    ctx: Context,
    model: DiveModel,
    allowExternal: Boolean = true,
  ): ModelSource? {
    if (allowExternal) externalSource(ctx, model)?.let { return it }
    return ModelDownloader(ctx).source(model)
  }

  suspend fun hasSource(ctx: Context, model: DiveModel = selectedModel(ctx)): Boolean =
    withContext(Dispatchers.IO) { resolveSource(ctx, model) != null }

  /** Fire-and-forget warm-up. Safe from any lifecycle or background service. */
  fun ensure(ctx: Context) {
    val app = ctx.applicationContext
    val model = selectedModel(app)
    val generation: Long
    synchronized(this) {
      if (engine != null || loading || switching) return
      if (loadedModel != null && loadedModel?.key != model.key) return
      loading = true
      lastError = null
      generation = ++loadGeneration
      scope.launch(Dispatchers.IO) {
        engineMutex.withLock {
          try {
            if (generation != loadGeneration) return@withLock
            loadLocked(app, model, generation)
          } finally {
            if (generation == loadGeneration) {
              loading = false
              val ready = engine != null && loadedModel?.key == selectedModel(app).key
              onReadinessChanged?.invoke(ready)
            }
          }
        }
      }
    }
  }

  private suspend fun loadLocked(app: Context, model: DiveModel, generation: Long) {
    val started = SystemClock.elapsedRealtime()
    var source = resolveSource(app, model)
    if (source == null) {
      lastError = "no model file for ${model.shortName}"
      return
    }

    var prepared: PreparedModel? = null
    var loaded: GemmaEngine? = null
    try {
      prepared = try {
        ModelPathResolver.prepare(app, source, model.key)
      } catch (e: Exception) {
        if (source.origin.startsWith("External")) {
          Log.w(TAG, "external ${model.shortName} unavailable (${e.message}); falling back")
          clearExternal(app, model)
          val fallback = resolveSource(app, model, allowExternal = false) ?: throw e
          source = fallback
          ModelPathResolver.prepare(app, fallback, model.key)
        } else {
          throw e
        }
      }

      loaded = GemmaEngine(app, prepared.path).also { it.load() }
      if (generation != loadGeneration) {
        try { loaded.close() } catch (_: Exception) {}
        prepared.close()
        return
      }

      currentPrepared = prepared
      engine = loaded
      loadedModel = model
      activeSource = prepared.origin
      EngineHolder.engine = loaded
      lastError = null
      val loadMs = SystemClock.elapsedRealtime() - started
      Log.i(TAG, "active ${model.shortName} from ${prepared.origin} in ${loadMs}ms (${prepared.path.absolutePath})")

      if (prepared.origin.contains("legacy", ignoreCase = true)) {
        scope.launch(Dispatchers.IO) {
          try {
            val downloader = ModelDownloader(app)
            val dest = downloader.download(model) { _, _ -> }
            downloader.cleanupLegacy(model)
            Log.i(TAG, "legacy ${model.shortName} migrated to ${dest.origin}")
          } catch (e: CancellationException) {
            throw e
          } catch (e: Exception) {
            Log.w(TAG, "legacy migration failed: ${e.message}")
          }
        }
      } else if (prepared.origin.startsWith("Downloads")) {
        ModelDownloader(app).cleanupLegacy(model)
      }

      try {
        loaded.prewarm(SYSTEM)
        loaded.prewarm(SYSTEM_TEXT_LANE)
      } catch (e: Exception) {
        Log.w(TAG, "prewarm failed: ${e.message}")
      }
    } catch (e: Exception) {
      Log.e(TAG, "load ${model.shortName} failed: ${e.message}", e)
      try { loaded?.close() } catch (_: Exception) {}
      try { prepared?.close() } catch (_: Exception) {}
      if (generation == loadGeneration) lastError = e.message ?: "model load failed"
    }
  }

  /** Close the current model, wait for it to release memory, then load selection. */
  fun reload(ctx: Context) {
    val app = ctx.applicationContext
    val generation: Long
    val oldEngine: GemmaEngine?
    val oldPrepared: PreparedModel?
    synchronized(this) {
      generation = ++loadGeneration
      switching = true
      loading = false
      lastError = null
      oldEngine = engine
      oldPrepared = currentPrepared
      engine = null
      currentPrepared = null
      loadedModel = null
      activeSource = ""
      EngineHolder.engine = null
      onReadinessChanged?.invoke(false)
      scope.launch(Dispatchers.IO) {
        engineMutex.withLock {
          try { oldEngine?.closeSafely() } catch (e: Exception) {
            Log.w(TAG, "old engine close failed: ${e.message}")
          }
          try { oldPrepared?.close() } catch (_: Exception) {}
        }
        if (generation == loadGeneration) {
          switching = false
          ensure(app)
        }
      }
    }
  }

  fun selectModel(ctx: Context, model: DiveModel) {
    val app = ctx.applicationContext
    val changed = setSelected(app, model)
    if (changed || loadedModel?.key != model.key) reload(app)
  }

  /** Wait until the process-scoped engine for the selected model is ready. */
  suspend fun awaitEngine(ctx: Context, maxMs: Long = 60_000): GemmaEngine? {
    val app = ctx.applicationContext
    val wanted = selectedModel(app)
    engine?.takeIf { loadedModel?.key == wanted.key }?.let { return it }
    if (!loading && !switching) ensure(app)

    val deadline = System.currentTimeMillis() + maxMs
    while (System.currentTimeMillis() < deadline) {
      val currentWanted = selectedModel(app)
      val current = engine
      if (current != null && loadedModel?.key == currentWanted.key) return current
      if (!loading && !switching) {
        if (lastError != null) return null
        if (engine == null) return null
      }
      delay(120)
    }
    return engine?.takeIf { loadedModel?.key == selectedModel(app).key }
  }

  /** Single-flight download owned by the process scope. Switching to a different
      model cancels the active transfer; the partial public-Downloads file is resumed
      by HTTP Range on the next request. */
  fun ensureDownload(ctx: Context, model: DiveModel = selectedModel(ctx)) {
    val app = ctx.applicationContext
    synchronized(this) {
      if (dlActive) {
        if (dlModelKey == model.key) return
        dlJob?.cancel()
        dlActive = false
      }
      val downloader = ModelDownloader(app)
      if (downloader.isDownloaded(model)) {
        if (selectedModel(app).key == model.key && engine == null) ensure(app)
        return
      }
      dlActive = true
      dlModelKey = model.key
      dlError = null
      dlDone = 0L
      dlTotal = downloader.knownTotal(model).takeIf { it > 0 } ?: model.approxBytes
      dlJob = scope.launch(Dispatchers.IO) {
        try {
          val result = downloader.download(model) { done, total ->
            if (dlModelKey == model.key) {
              dlDone = done
              if (total > 0) dlTotal = total
            }
          }
          if (dlModelKey == model.key) {
            val size = result.size()
            if (size > 0) {
              dlDone = size
              dlTotal = size
            }
          }
          if (selectedModel(app).key == model.key && engine == null) ensure(app)
        } catch (e: CancellationException) {
          throw e
        } catch (e: Exception) {
          if (dlModelKey == model.key) dlError = e.message ?: "download failed"
          Log.e(TAG, "download ${model.file} failed: ${e.message}", e)
        } finally {
          if (dlModelKey == model.key) dlActive = false
        }
      }
    }
  }

  fun state(): String = when {
    engine != null -> "ready"
    switching || loading -> "loading"
    lastError != null -> "failed: $lastError"
    else -> "not ready"
  }
}
