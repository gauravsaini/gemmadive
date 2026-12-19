package com.gemmadive.app

import android.content.Context
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.OpenableColumns
import android.util.Log

private const val TAG = "ExternalModels"

data class ExternalModelRef(
  val uri: Uri,
  val name: String,
  val size: Long,
)

/** SAF helpers for picking a model file or scanning a folder for E2B/E4B models. */
object ExternalModels {
  fun queryFile(context: Context, uri: Uri): ExternalModelRef? {
    val projection = arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE)
    return try {
      context.contentResolver.query(uri, projection, null, null, null)?.use { cursor ->
        if (!cursor.moveToFirst()) return@use null
        val name = cursor.getString(0)?.takeIf { it.isNotBlank() }
          ?: uri.lastPathSegment?.substringAfterLast('/')
          ?: return@use null
        val size = if (!cursor.isNull(1)) cursor.getLong(1) else 0L
        ExternalModelRef(uri, name, size)
      }
    } catch (e: Exception) {
      Log.w(TAG, "query file failed: ${e.message}")
      null
    }
  }

  fun scanTree(context: Context, treeUri: Uri): Map<DiveModel, ExternalModelRef> {
    val found = linkedMapOf<DiveModel, ExternalModelRef>()
    try {
      val rootId = DocumentsContract.getTreeDocumentId(treeUri)
      walk(context, treeUri, rootId, depth = 0, found = found)
    } catch (e: Exception) {
      Log.w(TAG, "scan tree failed: ${e.message}")
    }
    return found
  }

  private fun walk(
    context: Context,
    treeUri: Uri,
    parentDocId: String,
    depth: Int,
    found: MutableMap<DiveModel, ExternalModelRef>,
  ) {
    val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentDocId)
    val projection = arrayOf(
      DocumentsContract.Document.COLUMN_DOCUMENT_ID,
      DocumentsContract.Document.COLUMN_DISPLAY_NAME,
      DocumentsContract.Document.COLUMN_MIME_TYPE,
      DocumentsContract.Document.COLUMN_SIZE,
    )
    context.contentResolver.query(childrenUri, projection, null, null, null)?.use { cursor ->
      while (cursor.moveToNext()) {
        val docId = cursor.getString(0) ?: continue
        val name = cursor.getString(1) ?: continue
        val mime = cursor.getString(2).orEmpty()
        val size = if (!cursor.isNull(3)) cursor.getLong(3) else 0L
        if (mime == DocumentsContract.Document.MIME_TYPE_DIR) {
          if (depth < 2) walk(context, treeUri, docId, depth + 1, found)
          continue
        }
        if (!name.lowercase().endsWith(".litertlm")) continue
        val model = ModelCatalog.detectFromName(name) ?: continue
        val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId)
        val previous = found[model]
        if (previous == null || size > previous.size) {
          found[model] = ExternalModelRef(docUri, name, size)
        }
      }
    }
  }
}
