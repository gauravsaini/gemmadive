package com.gemmadive.app

/** On-device model files, served from Hugging Face litert-community (same source as Gallery). */
data class DiveModel(
  val key: String,
  val shortName: String,
  val name: String,
  val repo: String,
  val file: String,
  val approxBytes: Long,
) {
  val url: String get() = "https://huggingface.co/$repo/resolve/main/$file"
}

object ModelCatalog {
  val E2B = DiveModel(
    key = "e2b",
    shortName = "E2B",
    name = "gemma-4-E2B-it (fast, small download)",
    repo = "litert-community/gemma-4-E2B-it-litert-lm",
    file = "gemma-4-E2B-it-gpu.litertlm",
    approxBytes = 2_340_000_000L,
  )
  val E4B = DiveModel(
    key = "e4b",
    shortName = "E4B",
    name = "gemma-4-E4B-it (smarter, bigger download)",
    repo = "litert-community/gemma-4-E4B-it-litert-lm",
    file = "gemma-4-E4B-it-gpu.litertlm",
    approxBytes = 3_310_000_000L,
  )
  val ALL = listOf(E2B, E4B)
  /** Default auto-downloaded on first launch. E2B fits far more phones. */
  val DEFAULT = E2B

  fun byKey(key: String?): DiveModel =
    ALL.firstOrNull { it.key.equals(key, ignoreCase = true) } ?: DEFAULT

  /** Generic filename detection for models copied or picked from outside the app. */
  fun detectFromName(name: String): DiveModel? {
    val lower = name.lowercase()
    return ALL.firstOrNull { lower.contains(it.key) }
  }
}
