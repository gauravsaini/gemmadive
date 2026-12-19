package com.gemmadive.app

import android.content.Context

/** Ambient speech must start with the configured wake phrase; explicit intents bypass this. */
object WakeWord {
  const val DEFAULT = "GemmaDive"
  const val MIN_LENGTH = 3
  const val MAX_LENGTH = 40
  const val MIN_SCORE = 0.42f
  private const val PREFS = "gemmadive"
  private const val KEY = "wake_word"

  data class WakeMatch(val command: String, val score: Float, val matched: String)

  private val defaultPrefixes = listOf(
    listOf("hey", "gemma", "dive"),
    listOf("hey", "gemmadive"),
    listOf("hey", "gemma"),
    listOf("ok", "gemma", "dive"),
    listOf("ok", "gemmadive"),
    listOf("ok", "gemma"),
    listOf("gemma", "dive"),
    listOf("gemmadive"),
    listOf("gemma"),
  )

  private data class Token(val word: String, val end: Int)

  fun phrase(ctx: Context): String {
    val raw = ctx.getSharedPreferences(PREFS, 0).getString(KEY, null)
    return normalize(raw) ?: DEFAULT
  }

  /** Empty resets to default; too-short phrases are rejected to avoid false triggers. */
  fun setPhrase(ctx: Context, raw: String): String {
    val current = phrase(ctx)
    if (raw.isBlank()) {
      ctx.getSharedPreferences(PREFS, 0).edit().putString(KEY, DEFAULT).apply()
      return DEFAULT
    }
    val candidate = candidate(raw) ?: return current
    ctx.getSharedPreferences(PREFS, 0).edit().putString(KEY, candidate).apply()
    return candidate
  }

  fun candidate(raw: String?): String? =
    normalize(raw)?.takeIf { it.length in MIN_LENGTH..MAX_LENGTH }

  fun match(ctx: Context, utterance: String): WakeMatch? = match(utterance, phrase(ctx))

  fun match(utterance: String, configured: String): WakeMatch? {
    val text = utterance.trim()
    if (text.isEmpty()) return null
    val tokens = tokenize(text)
    if (tokens.isEmpty()) return null
    var best: WakeMatch? = null
    for (variant in prefixVariants(configured)) {
      val target = variant.joinToString("")
      val threshold = threshold(target)
      val minSpan = maxOf(1, variant.size - 1)
      val maxSpan = minOf(tokens.size, variant.size + 1)
      if (minSpan > maxSpan) continue
      for (span in minSpan..maxSpan) {
        val spoken = tokens.take(span).joinToString("") { it.word }
        val score = similarity(spoken, target)
        if (score < threshold) continue
        val command = text.substring(tokens[span - 1].end)
          .trimStart(' ', '\t', ',', '.', ':', ';', '!', '?', '-', '"', '\'')
          .trim()
        if (best == null || score > best.score) {
          best = WakeMatch(command, score, variant.joinToString(" "))
        }
      }
    }
    return best
  }

  fun extract(ctx: Context, utterance: String): String? = match(ctx, utterance)?.command

  fun extract(utterance: String, configured: String): String? =
    match(utterance, configured)?.command

  private fun threshold(target: String): Float = when {
    target.length <= 3 -> 0.68f
    target.length == 4 -> 0.45f
    else -> MIN_SCORE
  }

  private fun similarity(spoken: String, target: String): Float {
    if (spoken == target) return 1f
    val raw = 1f - editDistance(spoken, target).toFloat() / maxOf(spoken.length, target.length, 1)
    val spokenSkeleton = skeleton(spoken)
    val targetSkeleton = skeleton(target)
    if (targetSkeleton.isNotEmpty() && spokenSkeleton == targetSkeleton) {
      return maxOf(raw, 0.95f)
    }
    val sound = if (targetSkeleton.isEmpty()) 0f else {
      1f - editDistance(spokenSkeleton, targetSkeleton).toFloat() /
        maxOf(spokenSkeleton.length, targetSkeleton.length, 1)
    }
    return 0.55f * raw + 0.45f * sound
  }

  private fun editDistance(a: String, b: String): Int {
    if (a == b) return 0
    if (a.isEmpty()) return b.length
    if (b.isEmpty()) return a.length
    var prev = IntArray(b.length + 1) { it }
    var curr = IntArray(b.length + 1)
    for (i in 1..a.length) {
      curr[0] = i
      for (j in 1..b.length) {
        val cost = if (a[i - 1] == b[j - 1]) 0 else 1
        curr[j] = minOf(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
      }
      val swap = prev
      prev = curr
      curr = swap
    }
    return prev[b.length]
  }

  private fun tokenize(text: String): List<Token> =
    Regex("[\\p{L}\\p{N}]+").findAll(text.lowercase()).map { match ->
      Token(match.value, match.range.last + 1)
    }.toList()

  /** Coarse phonetic skeleton: tolerates STT variants such as "Hey Tony" -> "hitoni". */
  private fun skeleton(text: String): String =
    text.lowercase()
      .replace("ph", "f")
      .replace("ck", "k")
      .replace("c", "k")
      .replace("q", "k")
      .replace("x", "ks")
      .filter { it.isLetterOrDigit() && it !in "aeiouy" }

  private fun normalize(raw: String?): String? =
    raw?.replace(Regex("[^\\p{L}\\p{N}\\s]+"), " ")
      ?.replace(Regex("\\s+"), " ")
      ?.trim()
      ?.takeIf { it.isNotEmpty() }

  private fun prefixVariants(configured: String): List<List<String>> {
    val phrase = normalize(configured)?.lowercase() ?: DEFAULT.lowercase()
    if (phrase == DEFAULT.lowercase()) return defaultPrefixes
    val words = phrase.split(' ').filter { it.isNotBlank() }
    if (words.isEmpty()) return defaultPrefixes
    val variants = mutableListOf(words)
    val salutations = setOf("hey", "ok", "okay")
    if (words.first() in salutations && words.size > 1) {
      variants += words.drop(1)
    } else if (words.first() !in salutations) {
      variants += listOf("hey") + words
      variants += listOf("ok") + words
      variants += listOf("okay") + words
    }
    return variants
      .distinctBy { it.joinToString(" ") }
      .sortedByDescending { it.joinToString("").length }
  }
}
