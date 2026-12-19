package com.gemmadive.app

import android.content.Context
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.system.Os
import android.util.Log
import java.io.Closeable
import java.io.File
import java.io.FileInputStream
import java.io.IOException

private const val TAG = "ModelSource"

sealed class ModelSource {
  abstract val displayName: String
  abstract val origin: String
  abstract fun size(): Long

  data class Local(
    val file: File,
    override val origin: String = "Local file",
  ) : ModelSource() {
    override val displayName: String get() = file.name
    override fun size(): Long = file.length()
  }

  data class Document(
    val uri: Uri,
    override val displayName: String,
    override val origin: String,
    private val fallbackSize: Long = 0L,
  ) : ModelSource() {
    override fun size(): Long = fallbackSize
  }
}

class PreparedModel(
  val path: File,
  val displayName: String,
  val origin: String,
  private val pfd: ParcelFileDescriptor? = null,
  private val link: File? = null,
) : Closeable {
  override fun close() {
    try { pfd?.close() } catch (_: Exception) {}
    try { link?.delete() } catch (_: Exception) {}
  }
}

object ModelPathResolver {
  /** LiteRT-LM needs a filesystem path, while SAF and MediaStore hand out content
      URIs. Keep the read fd open and expose it through a .litertlm symlink to
      /proc/self/fd/N for the lifetime of the engine, so external models load in
      place without copying multi-gigabyte files into app private storage. */
  fun prepare(context: Context, source: ModelSource, modelKey: String): PreparedModel {
    when (source) {
      is ModelSource.Local -> {
        val file = source.file
        if (!file.isFile) throw IOException("model file missing: ${file.absolutePath}")
        return PreparedModel(file, source.displayName, source.origin)
      }

      is ModelSource.Document -> {
        val pfd = context.contentResolver.openFileDescriptor(source.uri, "r")
          ?: throw IOException("cannot open ${source.displayName}")
        val linkDir = File(context.filesDir, "model-links").apply { mkdirs() }
        val safeName = source.displayName
          .replace(Regex("[^A-Za-z0-9._-]"), "_")
          .trim('_')
          .ifBlank { "model.litertlm" }
        val base = if (safeName.lowercase().endsWith(".litertlm")) safeName else "$safeName.litertlm"
        val link = File(linkDir, "$modelKey-$base")
        link.delete()
        try {
          Os.symlink("/proc/self/fd/${pfd.fd}", link.absolutePath)
          FileInputStream(link).use { it.read() }
        } catch (e: Exception) {
          try { pfd.close() } catch (_: Exception) {}
          link.delete()
          throw IOException("cannot expose ${source.displayName}: ${e.message}", e)
        }
        Log.i(TAG, "opened ${source.displayName} from ${source.origin} via fd=${pfd.fd}")
        return PreparedModel(link, source.displayName, source.origin, pfd, link)
      }
    }
  }
}
