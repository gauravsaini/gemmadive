package com.gemmadive.app

import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.media.MediaScannerConnection
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import android.util.Log
import java.io.File
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import kotlin.coroutines.coroutineContext
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

private const val TAG = "ModelDownloader"

data class PublicDocument(
  val uri: Uri,
  val size: Long,
  val displayName: String,
  val origin: String = "Downloads",
)

/** Checks initial public Downloads (Download/ and Download/GemmaDive/) before
    attempting any network download. Resumable downloads go to Download/GemmaDive
    in-place without spawning duplicate "(1)" files. */
class ModelDownloader(private val context: Context) {

  private val resolver = context.contentResolver
  private val prefs get() = context.getSharedPreferences(PREFS, 0)

  fun legacyFile(model: DiveModel): File =
    File(context.getExternalFilesDir("models") ?: context.filesDir, model.file)

  fun downloadsRootDir(): File =
    Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)

  fun publicSubDir(): File =
    File(downloadsRootDir(), DIR_NAME)

  fun publicFile(model: DiveModel): File =
    File(publicSubDir(), model.file)

  fun rootDownloadsFile(model: DiveModel): File =
    File(downloadsRootDir(), model.file)

  fun knownTotal(model: DiveModel): Long {
    val saved = prefs.getLong(KEY_TOTAL + model.file, 0L)
    val minSane = (model.approxBytes * 7) / 10
    val maxSane = (model.approxBytes * 13) / 10
    return if (saved in minSane..maxSane) saved else 0L
  }

  private fun saveTotal(model: DiveModel, total: Long) {
    if (total > 0) prefs.edit().putLong(KEY_TOTAL + model.file, total).apply()
  }

  fun expectedBytes(model: DiveModel): Long =
    knownTotal(model).takeIf { it > 0 } ?: (model.approxBytes * 9 / 10)

  private fun isCompleteBytes(model: DiveModel, size: Long): Boolean =
    size >= expectedBytes(model)

  fun isLegacyComplete(model: DiveModel): Boolean {
    val f = legacyFile(model)
    return f.isFile && isCompleteBytes(model, f.length())
  }

  private fun canManageStorage(): Boolean =
    Build.VERSION.SDK_INT < Build.VERSION_CODES.R || Environment.isExternalStorageManager()

  private fun matchesModelName(model: DiveModel, fileName: String): Boolean {
    if (fileName.equals(model.file, ignoreCase = true)) return true
    if (!fileName.lowercase().endsWith(".litertlm")) return false
    return ModelCatalog.detectFromName(fileName)?.key == model.key
  }

  private fun isDuplicateSuffix(model: DiveModel, fileName: String): Boolean {
    val stem = model.file.removeSuffix(".litertlm")
    return !fileName.equals(model.file, ignoreCase = true) &&
      fileName.startsWith(stem, ignoreCase = true) &&
      fileName.contains('(')
  }

  /** Scan initial Downloads/ root and Downloads/GemmaDive/ directly on disk first. */
  fun findLocalDownloadsFile(
    model: DiveModel,
    allowPartial: Boolean = false,
  ): Pair<File, String>? {
    val dirs = listOf(
      downloadsRootDir() to "Downloads",
      publicSubDir() to "Downloads/$DIR_NAME",
    )
    var best: Pair<File, String>? = null
    var bestScore = Long.MIN_VALUE
    val partials = mutableListOf<File>()

    for ((dir, origin) in dirs) {
      val candidates = LinkedHashSet<File>()
      candidates.add(File(dir, model.file))
      try {
        dir.listFiles()?.forEach { candidates.add(it) }
      } catch (_: Exception) {}

      for (f in candidates) {
        val readable = try { f.isFile && f.canRead() } catch (_: Exception) { false }
        if (!readable) continue
        val name = f.name
        if (!matchesModelName(model, name)) continue
        val len = try { f.length() } catch (_: Exception) { 0L }
        val complete = isCompleteBytes(model, len)
        if (!complete && isDuplicateSuffix(model, name)) {
          partials.add(f)
        }
        if (!allowPartial && !complete) continue
        val exactBonus = if (name.equals(model.file, ignoreCase = true)) 10_000_000_000L else 0L
        val rootBonus = if (origin == "Downloads") 1_000_000_000L else 0L
        val score = exactBonus + rootBonus + len
        if (score > bestScore) {
          bestScore = score
          best = f to origin
        }
      }
    }

    // Clean up orphaned partial "(1)" duplicates once a complete copy is confirmed.
    if (best != null && isCompleteBytes(model, best.first.length())) {
      for (dup in partials) {
        if (dup.absolutePath != best.first.absolutePath) {
          try {
            if (dup.delete()) Log.i(TAG, "removed stale duplicate ${dup.name}")
          } catch (_: Exception) {}
        }
      }
    }
    return best
  }

  /** Query MediaStore across both initial Download/ and Download/GemmaDive/. */
  fun findPublicDocument(model: DiveModel, allowPartial: Boolean = false): PublicDocument? {
    val saved = prefs.getString(KEY_URI + model.file, null)?.let(Uri::parse)
    val savedDoc = saved?.let(::queryUri)
    if (saved != null && savedDoc == null) {
      prefs.edit().remove(KEY_URI + model.file).apply()
    }
    if (savedDoc != null &&
      savedDoc.displayName.equals(model.file, ignoreCase = true) &&
      isCompleteBytes(model, savedDoc.size)
    ) {
      return savedDoc
    }

    val collection = MediaStore.Downloads.EXTERNAL_CONTENT_URI
    val projection = arrayOf(
      MediaStore.Downloads._ID,
      MediaStore.Downloads.DISPLAY_NAME,
      MediaStore.Downloads.SIZE,
      MediaStore.Downloads.RELATIVE_PATH,
    )
    val partials = mutableListOf<Uri>()
    val scanned = try {
      resolver.query(
        collection,
        projection,
        "${MediaStore.Downloads.DISPLAY_NAME} LIKE ?",
        arrayOf("%.litertlm"),
        null,
      )?.use { cursor ->
        var best: PublicDocument? = null
        var bestScore = Long.MIN_VALUE
        while (cursor.moveToNext()) {
          val id = cursor.getLong(0)
          val name = cursor.getString(1) ?: continue
          if (!matchesModelName(model, name)) continue
          val size = if (!cursor.isNull(2)) cursor.getLong(2) else 0L
          val relative = cursor.getString(3).orEmpty()
          if (!isDownloadsTree(relative)) continue
          val uri = ContentUris.withAppendedId(collection, id)
          val complete = isCompleteBytes(model, size)
          if (!complete && isDuplicateSuffix(model, name)) {
            partials.add(uri)
          }
          if (!allowPartial && !complete) continue
          val origin = originLabel(relative)
          val exactBonus = if (name.equals(model.file, ignoreCase = true)) 10_000_000_000L else 0L
          val rootBonus = if (origin == "Downloads") 1_000_000_000L else 0L
          val score = exactBonus + rootBonus + size
          if (score > bestScore) {
            bestScore = score
            best = PublicDocument(
              uri = uri,
              size = size,
              displayName = name,
              origin = origin,
            )
          }
        }
        best
      }
    } catch (e: Exception) {
      Log.w(TAG, "MediaStore query failed: ${e.message}")
      null
    }

    if (scanned != null && isCompleteBytes(model, scanned.size)) {
      for (dup in partials) {
        if (dup != scanned.uri) {
          try { resolver.delete(dup, null, null) } catch (_: Exception) {}
        }
      }
    }

    if (scanned != null && (savedDoc == null || scanned.size >= savedDoc.size)) {
      if (savedDoc != null && savedDoc.uri != scanned.uri && savedDoc.size == 0L) {
        try { resolver.delete(savedDoc.uri, null, null) } catch (_: Exception) {}
      }
      saveUri(model, scanned.uri)
      return scanned
    }
    if (savedDoc != null && (allowPartial || isCompleteBytes(model, savedDoc.size))) {
      return savedDoc
    }
    return null
  }

  fun isDownloaded(model: DiveModel): Boolean =
    findLocalDownloadsFile(model, allowPartial = false) != null ||
      findPublicDocument(model, allowPartial = false) != null ||
      isLegacyComplete(model)

  fun source(model: DiveModel): ModelSource? {
    findLocalDownloadsFile(model, allowPartial = false)?.let { (file, origin) ->
      Log.i(TAG, "resolved ${model.shortName} from $origin: ${file.absolutePath} (${file.length()}B)")
      return ModelSource.Local(file, origin)
    }
    findPublicDocument(model, allowPartial = false)?.let {
      Log.i(TAG, "resolved ${model.shortName} from MediaStore ${it.origin}: ${it.displayName} (${it.size}B)")
      return ModelSource.Document(it.uri, it.displayName, it.origin, it.size)
    }
    if (isLegacyComplete(model)) {
      return ModelSource.Local(legacyFile(model), "App files (legacy)")
    }
    return null
  }

  private fun queryUri(uri: Uri): PublicDocument? {
    val projection = arrayOf(
      MediaStore.Downloads.DISPLAY_NAME,
      MediaStore.Downloads.SIZE,
      MediaStore.Downloads.RELATIVE_PATH,
    )
    return try {
      resolver.query(uri, projection, null, null, null)?.use { cursor ->
        if (!cursor.moveToFirst()) return@use null
        PublicDocument(
          uri = uri,
          size = if (!cursor.isNull(1)) cursor.getLong(1) else 0L,
          displayName = cursor.getString(0).orEmpty(),
          origin = originLabel(if (!cursor.isNull(2)) cursor.getString(2).orEmpty() else ""),
        )
      }
    } catch (e: Exception) {
      Log.w(TAG, "saved document lookup failed: ${e.message}")
      null
    }
  }

  private fun saveUri(model: DiveModel, uri: Uri) {
    prefs.edit().putString(KEY_URI + model.file, uri.toString()).apply()
  }

  /** Accept both initial Download/ root and Download/GemmaDive/ (plus any subfolder under Download/). */
  private fun isDownloadsTree(relativePath: String): Boolean {
    val normalized = relativePath.trim('/').replace('\\', '/')
    if (normalized.isEmpty()) return true
    val dl = Environment.DIRECTORY_DOWNLOADS
    return normalized.equals(dl, ignoreCase = true) ||
      normalized.startsWith("$dl/", ignoreCase = true)
  }

  private fun originLabel(relativePath: String): String {
    val normalized = relativePath.trim('/').replace('\\', '/')
    val dl = Environment.DIRECTORY_DOWNLOADS
    return when {
      normalized.isEmpty() || normalized.equals(dl, ignoreCase = true) -> "Downloads"
      normalized.equals("$dl/$DIR_NAME", ignoreCase = true) -> "Downloads/$DIR_NAME"
      else -> normalized.replaceFirst(Regex("^$dl", RegexOption.IGNORE_CASE), "Downloads")
    }
  }

  private fun createPublicDocument(model: DiveModel): Uri {
    val values = ContentValues().apply {
      put(MediaStore.Downloads.DISPLAY_NAME, model.file)
      put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
      put(MediaStore.Downloads.RELATIVE_PATH, "${Environment.DIRECTORY_DOWNLOADS}/$DIR_NAME/")
      put(MediaStore.Downloads.IS_PENDING, 1)
    }
    val uri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
      ?: throw IllegalStateException("could not create Download/$DIR_NAME/${model.file}")
    saveUri(model, uri)
    return uri
  }

  private fun finalizePending(uri: Uri) {
    try {
      resolver.update(
        uri,
        ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) },
        null,
        null,
      )
    } catch (e: Exception) {
      Log.w(TAG, "finalize pending failed: ${e.message}")
    }
  }

  /** Checks Downloads/ and Downloads/GemmaDive/ first; only downloads when absent. */
  suspend fun download(
    model: DiveModel,
    onProgress: (done: Long, total: Long) -> Unit,
  ): ModelSource = withContext(Dispatchers.IO) {
    findLocalDownloadsFile(model, allowPartial = false)?.let { (file, origin) ->
      return@withContext ModelSource.Local(file, origin)
    }
    findPublicDocument(model, allowPartial = false)?.let {
      return@withContext ModelSource.Document(it.uri, it.displayName, it.origin, it.size)
    }

    if (canManageStorage()) {
      return@withContext downloadDirectFile(model, onProgress)
    }
    downloadViaMediaStore(model, onProgress)
  }

  private suspend fun downloadDirectFile(
    model: DiveModel,
    onProgress: (done: Long, total: Long) -> Unit,
  ): ModelSource {
    val dir = publicSubDir().apply { mkdirs() }
    val dest = File(dir, model.file)
    RandomAccessFile(dest, "rw").use { raf ->
      var done = raf.length().coerceAtLeast(0L)
      var total = knownTotal(model).takeIf { it > 0 } ?: model.approxBytes

      val legacy = legacyFile(model)
      if (isLegacyComplete(model)) {
        val legacySize = legacy.length()
        if (done > legacySize) {
          raf.setLength(0L)
          done = 0L
        }
        RandomAccessFile(legacy, "r").use { src ->
          src.seek(done)
          raf.seek(done)
          val buf = ByteArray(1024 * 1024)
          while (true) {
            coroutineContext.ensureActive()
            val read = src.read(buf)
            if (read <= 0) break
            raf.write(buf, 0, read)
            done += read
            onProgress(done, legacySize)
          }
        }
        total = legacySize
        saveTotal(model, total)
        Log.i(TAG, "migrated ${model.file} to ${dest.absolutePath} ($done bytes)")
      }

      if (total <= 0 || done < total) {
        var stalls = 0
        while (true) {
          coroutineContext.ensureActive()
          val before = done
          val segment = segmentFor(model, done)
          val conn = (URL(segment.url).openConnection() as HttpURLConnection).apply {
            connectTimeout = 30_000
            readTimeout = 30_000
            setRequestProperty("User-Agent", "GemmaDive/0.5")
            if (segment.offsetInSegment > 0) {
              setRequestProperty("Range", "bytes=${segment.offsetInSegment}-")
            }
            instanceFollowRedirects = true
          }
          try {
            val code = conn.responseCode
            if (code == 416 && done > 0) {
              val totalFromRange = parseContentRangeTotal(conn.getHeaderField("Content-Range"))
              if (model.partUrls.isNotEmpty() && done < model.approxBytes) {
                // Offset sits exactly on a part boundary; next loop picks the next part.
                if (done == segment.segmentEnd) continue
                throw IllegalStateException("part resume rejected at $done for ${model.file}")
              }
              if (totalFromRange > 0 && done >= totalFromRange) {
                total = totalFromRange
                break
              }
              raf.setLength(0L)
              done = 0L
              stalls++
              if (stalls >= 3) throw IllegalStateException("server would not resume ${model.file}")
              continue
            }
            if (code != HttpURLConnection.HTTP_OK && code != HttpURLConnection.HTTP_PARTIAL) {
              throw IllegalStateException("download failed: HTTP $code for ${model.url}")
            }
            val contentLength = conn.getHeaderFieldLong("Content-Length", -1L)
            if (model.partUrls.isNotEmpty()) {
              if (code == HttpURLConnection.HTTP_OK && segment.offsetInSegment > 0) {
                throw IllegalStateException("server ignored Range for part of ${model.file}")
              }
              total = model.approxBytes
            } else if (code == HttpURLConnection.HTTP_PARTIAL) {
              val rangeTotal = parseContentRangeTotal(conn.getHeaderField("Content-Range"))
              total = when {
                rangeTotal > 0 -> rangeTotal
                contentLength > 0 -> done + contentLength
                else -> knownTotal(model).takeIf { it > 0 } ?: model.approxBytes
              }
            } else {
              raf.setLength(0L)
              done = 0L
              total = contentLength.takeIf { it > 0 }
                ?: knownTotal(model).takeIf { it > 0 }
                ?: 0L
            }
            if (total > 0) saveTotal(model, total)
            if (total <= 0) total = knownTotal(model).takeIf { it > 0 } ?: model.approxBytes

            raf.seek(done)
            conn.inputStream.use { input ->
              val buf = ByteArray(256 * 1024)
              while (true) {
                coroutineContext.ensureActive()
                val remaining = segment.segmentEnd - done
                if (model.partUrls.isNotEmpty() && remaining <= 0) break
                val want = if (model.partUrls.isNotEmpty()) {
                  minOf(buf.size.toLong(), remaining).toInt()
                } else buf.size
                val read = input.read(buf, 0, want)
                if (read < 0) break
                raf.write(buf, 0, read)
                done += read
                onProgress(done, total)
              }
            }
            if (total <= 0 || done >= total) break
            if (done > before) {
              stalls = 0
            } else {
              stalls++
              if (stalls >= 3) throw IllegalStateException("download stalled at $done/$total")
            }
          } finally {
            conn.disconnect()
          }
        }
      }

      val need = expectedBytes(model)
      if (done < need) {
        throw IllegalStateException("incomplete model: $done / $need bytes")
      }
      onProgress(done, total.takeIf { it > 0 } ?: done)
      Log.i(TAG, "downloaded ${model.file} to ${dest.absolutePath} ($done bytes)")
    }
    try {
      MediaScannerConnection.scanFile(context, arrayOf(dest.absolutePath), null, null)
    } catch (_: Exception) {}
    return ModelSource.Local(dest, "Downloads/$DIR_NAME")
  }

  private suspend fun downloadViaMediaStore(
    model: DiveModel,
    onProgress: (done: Long, total: Long) -> Unit,
  ): ModelSource {
    val existing = findPublicDocument(model, allowPartial = true)
    val docUri = existing?.uri ?: createPublicDocument(model)
    val pfd = resolver.openFileDescriptor(docUri, "rw")
      ?: throw IllegalStateException("could not open ${model.file} in Downloads")
    var finished = false
    return try {
      ParcelFileDescriptor.AutoCloseOutputStream(pfd).use { out ->
        val channel = out.channel
        var done = try { channel.size().coerceAtLeast(0L) } catch (_: Exception) { 0L }
        var total = knownTotal(model).takeIf { it > 0 } ?: model.approxBytes

        val legacy = legacyFile(model)
        if (isLegacyComplete(model)) {
          val legacySize = legacy.length()
          if (done > legacySize) {
            channel.truncate(0)
            channel.position(0)
            done = 0L
          }
          RandomAccessFile(legacy, "r").use { src ->
            src.seek(done)
            channel.position(done)
            val buf = ByteArray(1024 * 1024)
            while (true) {
              coroutineContext.ensureActive()
              val read = src.read(buf)
              if (read <= 0) break
              out.write(buf, 0, read)
              done += read
              onProgress(done, legacySize)
            }
          }
          total = legacySize
          saveTotal(model, total)
          Log.i(TAG, "migrated ${model.file} to Downloads ($done bytes)")
        }

        if (total <= 0 || done < total) {
          var stalls = 0
          while (true) {
            coroutineContext.ensureActive()
            val before = done
            val segment = segmentFor(model, done)
            val conn = (URL(segment.url).openConnection() as HttpURLConnection).apply {
              connectTimeout = 30_000
              readTimeout = 30_000
              setRequestProperty("User-Agent", "GemmaDive/0.5")
              if (segment.offsetInSegment > 0) {
                setRequestProperty("Range", "bytes=${segment.offsetInSegment}-")
              }
              instanceFollowRedirects = true
            }
            try {
              val code = conn.responseCode
              if (code == 416 && done > 0) {
                val totalFromRange = parseContentRangeTotal(conn.getHeaderField("Content-Range"))
                if (model.partUrls.isNotEmpty() && done < model.approxBytes) {
                  if (done == segment.segmentEnd) continue
                  throw IllegalStateException("part resume rejected at $done for ${model.file}")
                }
                if (totalFromRange > 0 && done >= totalFromRange) {
                  total = totalFromRange
                  break
                }
                channel.truncate(0)
                channel.position(0)
                done = 0L
                stalls++
                if (stalls >= 3) throw IllegalStateException("server would not resume ${model.file}")
                continue
              }
              if (code != HttpURLConnection.HTTP_OK && code != HttpURLConnection.HTTP_PARTIAL) {
                throw IllegalStateException("download failed: HTTP $code for ${model.url}")
              }

              val contentLength = conn.getHeaderFieldLong("Content-Length", -1L)
              if (model.partUrls.isNotEmpty()) {
                if (code == HttpURLConnection.HTTP_OK && segment.offsetInSegment > 0) {
                  throw IllegalStateException("server ignored Range for part of ${model.file}")
                }
                total = model.approxBytes
              } else if (code == HttpURLConnection.HTTP_PARTIAL) {
                val rangeTotal = parseContentRangeTotal(conn.getHeaderField("Content-Range"))
                total = when {
                  rangeTotal > 0 -> rangeTotal
                  contentLength > 0 -> done + contentLength
                  else -> knownTotal(model).takeIf { it > 0 } ?: model.approxBytes
                }
              } else {
                channel.truncate(0)
                channel.position(0)
                done = 0L
                total = contentLength.takeIf { it > 0 }
                  ?: knownTotal(model).takeIf { it > 0 }
                  ?: 0L
              }
              if (total > 0) saveTotal(model, total)
              if (total <= 0) total = knownTotal(model).takeIf { it > 0 } ?: model.approxBytes

              channel.position(done)
              conn.inputStream.use { input ->
                val buf = ByteArray(256 * 1024)
                while (true) {
                  coroutineContext.ensureActive()
                  val remaining = segment.segmentEnd - done
                  if (model.partUrls.isNotEmpty() && remaining <= 0) break
                  val want = if (model.partUrls.isNotEmpty()) {
                    minOf(buf.size.toLong(), remaining).toInt()
                  } else buf.size
                  val read = input.read(buf, 0, want)
                  if (read < 0) break
                  out.write(buf, 0, read)
                  done += read
                  onProgress(done, total)
                }
              }
              if (total <= 0 || done >= total) break
              if (done > before) {
                stalls = 0
                Log.w(TAG, "short read $done/$total, resuming")
              } else {
                stalls++
                if (stalls >= 3) throw IllegalStateException("download stalled at $done/$total")
              }
            } finally {
              conn.disconnect()
            }
          }
        }

        val need = expectedBytes(model)
        if (done < need) {
          throw IllegalStateException("incomplete model: $done / $need bytes")
        }
        onProgress(done, total.takeIf { it > 0 } ?: done)
        Log.i(TAG, "downloaded ${model.file} to Downloads ($done bytes)")
        finished = true
      }

      finalizePending(docUri)
      val finalTotal = try {
        resolver.openFileDescriptor(docUri, "r")?.use { it.statSize }?.takeIf { it > 0 }
      } catch (_: Exception) { null } ?: knownTotal(model)
      ModelSource.Document(
        uri = docUri,
        displayName = model.file,
        origin = "Downloads/$DIR_NAME",
        fallbackSize = finalTotal,
      )
    } catch (e: Exception) {
      if (!finished) finalizePending(docUri)
      throw e
    }
  }

  /** Delete the old app-files copy only after the public Downloads copy has loaded. */
  fun cleanupLegacy(model: DiveModel) {
    if (!isLegacyComplete(model)) return
    val dir = legacyFile(model).parentFile ?: return
    try {
      legacyFile(model).delete()
      dir.listFiles()
        ?.filter { it.name != model.file && it.name.startsWith(model.file) }
        ?.forEach { it.delete() }
      Log.i(TAG, "cleaned legacy model copy for ${model.file}")
    } catch (e: Exception) {
      Log.w(TAG, "legacy cleanup failed: ${e.message}")
    }
  }

  companion object {
    private const val PREFS = "gemmadive_dl"
    private const val KEY_TOTAL = "total_"
    private const val KEY_URI = "uri_"
    private const val DIR_NAME = "GemmaDive"

    /** One downloadable segment of a model file. Split models (GitHub release
        parts) map a global byte offset to (part url, offset inside part);
        single-file models are one segment covering the whole file. */
    data class Segment(val url: String, val offsetInSegment: Long, val segmentEnd: Long)

    fun segmentFor(model: DiveModel, done: Long): Segment {
      if (model.partUrls.isEmpty()) return Segment(model.url, done, model.approxBytes)
      var start = 0L
      for (i in model.partUrls.indices) {
        val size = model.partSizes.getOrElse(i) { 0L }
        if (done < start + size) return Segment(model.partUrls[i], done - start, start + size)
        start += size
      }
      return Segment(model.partUrls.last(), model.partSizes.lastOrNull() ?: 0L, start)
    }

    /** Content-Range: bytes 100-999/2340 -> 2340. -1 when unknown. */
    fun parseContentRangeTotal(header: String?): Long {
      if (header.isNullOrBlank()) return -1
      val slash = header.lastIndexOf('/')
      if (slash < 0) return -1
      return header.substring(slash + 1).trim().toLongOrNull() ?: -1
    }
  }
}
