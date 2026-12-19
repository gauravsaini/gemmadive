package com.gemmadive.app

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.InputMethod
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.text.InputType
import android.util.Log
import android.view.KeyEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.view.inputmethod.EditorInfo
import androidx.annotation.RequiresApi

private const val TAG = "DiveInputEditor"

/**
 * Direct Accessibility InputMethod editor & sensitive-field guard:
 * - Blocks reading, clearing, or typing into password / PIN / credential fields.
 * - On Android 13+ (API 33+), uses `AccessibilityService.getInputMethod().currentInputConnection`
 *   (`commitText`, `deleteSurroundingText`, & `performEditorAction`) so Compose, WebView, Flutter,
 *   and custom editors work cleanly in 1ms with ZERO handle dragging or Backspace loops.
 * - Falls back gracefully to `ACTION_SET_TEXT` on older or non-IME nodes.
 */
object DiveInputEditor {
  private const val MAX_TEXT_LEN = 8_192

  /** Detects text/number/web password variations (`0x81`, `0x91`, `0xe1`, `0x12`). */
  fun isSensitiveInputType(type: Int): Boolean =
    when (type and (InputType.TYPE_MASK_CLASS or InputType.TYPE_MASK_VARIATION)) {
      0x81, 0x91, 0xe1, 0x12 -> true
      else -> false
    }

  fun isSensitiveNode(node: AccessibilityNodeInfo?): Boolean {
    if (node == null) return false
    return node.isPassword || isSensitiveInputType(node.inputType)
  }

  /** Clear all existing text in 1ms via API 33+ InputConnection or ACTION_SET_TEXT(""). */
  fun clearText(
    service: AccessibilityService,
    target: AccessibilityNodeInfo?,
  ): Boolean {
    if (target != null && isSensitiveNode(target)) {
      Log.w(TAG, "blocked clearing sensitive/password field")
      return false
    }
    target?.performAction(AccessibilityNodeInfo.ACTION_FOCUS)

    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
      val expectedPkg = target?.packageName?.toString()
      if (Api33ImeBridge.clearViaIme(service, expectedPkg)) {
        Log.d(TAG, "cleared text via Accessibility InputConnection")
        return true
      }
    }

    if (target != null && target.isEnabled && target.isEditable && !isSensitiveNode(target)) {
      val args = Bundle().apply {
        putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, "")
      }
      if (target.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) {
        return true
      }
    }
    return false
  }

  /** Replace entire field contents atomically (clear + commitText in 1ms). */
  fun replaceAllText(
    service: AccessibilityService,
    target: AccessibilityNodeInfo?,
    newText: String,
  ): Boolean {
    if (newText.length > MAX_TEXT_LEN) return false
    if (target != null && isSensitiveNode(target)) return false
    if (newText.isEmpty()) return clearText(service, target)
    clearText(service, target)
    return commitText(service, target, newText)
  }

  /** Commit text cleanly without touching the user's clipboard unless every direct path fails. */
  fun commitText(
    service: AccessibilityService,
    target: AccessibilityNodeInfo?,
    text: String,
  ): Boolean {
    if (text.isEmpty() || text.length > MAX_TEXT_LEN) return false
    if (target != null && isSensitiveNode(target)) {
      Log.w(TAG, "blocked typing into sensitive/password field")
      return false
    }

    target?.performAction(AccessibilityNodeInfo.ACTION_FOCUS)

    // 1. Direct Accessibility InputMethod connection (API 33+, zero clipboard, works in WebView/Compose).
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
      val expectedPkg = target?.packageName?.toString()
      if (Api33ImeBridge.commitViaIme(service, expectedPkg, text)) {
        Log.d(TAG, "committed text via Accessibility InputConnection (${text.length} chars)")
        return true
      }
    }

    // 2. Selection-aware ACTION_SET_TEXT on AccessibilityNodeInfo.
    if (target != null) {
      if (!target.isEnabled || !target.isEditable || isSensitiveNode(target)) return false
      val existing = if (target.isShowingHintText) "" else target.text?.toString().orEmpty()
      val selStart = minOf(target.textSelectionStart, target.textSelectionEnd)
      val selEnd = maxOf(target.textSelectionStart, target.textSelectionEnd)
      val nextText = if (selStart >= 0 && selEnd <= existing.length && existing.isNotEmpty()) {
        existing.replaceRange(selStart, selEnd, text)
      } else {
        text
      }
      val args = Bundle().apply {
        putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, nextText)
      }
      if (target.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) {
        if (selStart >= 0 && selEnd < existing.length) {
          val cursor = selStart + text.length
          target.performAction(
            AccessibilityNodeInfo.ACTION_SET_SELECTION,
            Bundle().apply {
              putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, cursor)
              putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, cursor)
            },
          )
        }
        return true
      }
    }
    return false
  }

  /** Trigger context-menu paste via API 33+ InputConnection when Scratchpad is empty. */
  fun performImePaste(service: AccessibilityService, target: AccessibilityNodeInfo?): Boolean {
    if (target != null && isSensitiveNode(target)) return false
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
      val expectedPkg = target?.packageName?.toString()
      if (Api33ImeBridge.pasteViaIme(service, expectedPkg)) return true
    }
    return false
  }

  /** Trigger the active editor's IME action (Search/Send/Go/Done/Next) or Enter key via API 33+ IME. */
  fun performImeEnter(service: AccessibilityService, target: AccessibilityNodeInfo?): Boolean {
    if (target != null && isSensitiveNode(target)) return false
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
      val expectedPkg = target?.packageName?.toString()
      if (Api33ImeBridge.performEnterViaIme(service, expectedPkg)) {
        Log.d(TAG, "performed Enter/Action via Accessibility InputConnection")
        return true
      }
    }
    return false
  }
}

@RequiresApi(Build.VERSION_CODES.TIRAMISU)
object Api33ImeBridge {
  @Volatile var activePackage: String? = null
    private set

  fun createInputMethod(service: AccessibilityService): InputMethod =
    object : InputMethod(service) {
      override fun onStartInput(attribute: EditorInfo, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        activePackage = if (!DiveInputEditor.isSensitiveInputType(attribute.inputType)) {
          attribute.packageName
        } else {
          null
        }
      }

      override fun onFinishInput() {
        super.onFinishInput()
        activePackage = null
      }
    }

  fun clearViaIme(
    service: AccessibilityService,
    expectedPkg: String?,
  ): Boolean {
    return try {
      val ime = service.inputMethod ?: return false
      val info = ime.currentInputEditorInfo
      if (info != null) {
        if (DiveInputEditor.isSensitiveInputType(info.inputType)) return false
        if (!expectedPkg.isNullOrBlank() &&
          !info.packageName.isNullOrBlank() &&
          info.packageName != expectedPkg
        ) return false
      }
      if (!ime.currentInputStarted) return false
      val conn = ime.currentInputConnection ?: return false
      conn.performContextMenuAction(android.R.id.selectAll)
      conn.commitText("", 1, null)
      conn.deleteSurroundingText(4_096, 4_096)
      true
    } catch (e: Exception) {
      Log.w(TAG, "IME clear failed: ${e.message}")
      false
    }
  }

  fun pasteViaIme(
    service: AccessibilityService,
    expectedPkg: String?,
  ): Boolean {
    return try {
      val ime = service.inputMethod ?: return false
      val info = ime.currentInputEditorInfo
      if (info != null) {
        if (DiveInputEditor.isSensitiveInputType(info.inputType)) return false
        if (!expectedPkg.isNullOrBlank() &&
          !info.packageName.isNullOrBlank() &&
          info.packageName != expectedPkg
        ) return false
      }
      if (!ime.currentInputStarted) return false
      val conn = ime.currentInputConnection ?: return false
      conn.performContextMenuAction(android.R.id.paste)
      true
    } catch (_: Exception) {
      false
    }
  }

  fun commitViaIme(
    service: AccessibilityService,
    expectedPkg: String?,
    text: String,
  ): Boolean {
    return try {
      val ime = service.inputMethod ?: return false
      val info = ime.currentInputEditorInfo
      if (info != null) {
        if (DiveInputEditor.isSensitiveInputType(info.inputType)) return false
        if (!expectedPkg.isNullOrBlank() &&
          !info.packageName.isNullOrBlank() &&
          info.packageName != expectedPkg
        ) return false
      }
      if (!ime.currentInputStarted) return false
      val conn = ime.currentInputConnection ?: return false
      conn.performContextMenuAction(android.R.id.selectAll)
      conn.commitText(text, 1, null)
      true
    } catch (e: Exception) {
      Log.w(TAG, "IME commit failed: ${e.message}")
      false
    }
  }

  fun performEnterViaIme(
    service: AccessibilityService,
    expectedPkg: String?,
  ): Boolean {
    return try {
      val ime = service.inputMethod ?: return false
      if (!ime.currentInputStarted) return false
      val info = ime.currentInputEditorInfo ?: return false
      if (DiveInputEditor.isSensitiveInputType(info.inputType)) return false
      if (!expectedPkg.isNullOrBlank() &&
        !info.packageName.isNullOrBlank() &&
        info.packageName != expectedPkg
      ) return false
      val conn = ime.currentInputConnection ?: return false
      val action = info.imeOptions and EditorInfo.IME_MASK_ACTION
      val noEnterAction = (info.imeOptions and EditorInfo.IME_FLAG_NO_ENTER_ACTION) != 0
      if (!noEnterAction && action in EditorInfo.IME_ACTION_GO..EditorInfo.IME_ACTION_PREVIOUS) {
        conn.performEditorAction(action)
        return true
      }
      val now = SystemClock.uptimeMillis()
      conn.sendKeyEvent(KeyEvent(now, now, KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_ENTER, 0))
      conn.sendKeyEvent(KeyEvent(now, now, KeyEvent.ACTION_UP, KeyEvent.KEYCODE_ENTER, 0))
      true
    } catch (e: Exception) {
      Log.w(TAG, "IME enter failed: ${e.message}")
      false
    }
  }
}
