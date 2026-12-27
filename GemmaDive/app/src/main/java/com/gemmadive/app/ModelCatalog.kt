package com.gemmadive.app

/** Model list for on-device LiteRT-LM files served from Hugging Face or local Downloads. */
data class DiveModel(
  val key: String,
  val shortName: String,
  val name: String,
  val repo: String,
  val file: String,
  val approxBytes: Long,
  /** Split-download parts (GitHub release assets are capped at 2 GiB per file).
      When non-empty the downloader fetches parts in order and rejoins them
      into [file]; [partSizes] are the exact part byte counts. */
  val partUrls: List<String> = emptyList(),
  val partSizes: List<Long> = emptyList(),
  /** Expected SHA256 of the reassembled [file], empty when unknown. */
  val sha256: String = "",
) {
  val url: String get() = partUrls.firstOrNull() ?: "https://huggingface.co/$repo/resolve/main/$file"
}

object ModelCatalog {
  val E2B_CUSTOM = DiveModel(
    key = "e2b-dive",
    shortName = "E2B-Dive",
    name = "gemma-4-E2B-dive step250 (custom Android UI tune, frozen700 66.0%)",
    repo = "gauravsaini/gemmadive-model",
    file = "gemma-4-E2B-dive-step250.litertlm",
    approxBytes = 2_481_831_936L,
    partUrls = (0..4).map {
      "https://github.com/gauravsaini/gemmadive-model/releases/download/" +
        "model-step250-2026-12-28/gemma-4-E2B-dive-step250.litertlm.part0$it"
    },
    partSizes = listOf(536_870_912L, 536_870_912L, 536_870_912L, 536_870_912L, 334_348_288L),
    sha256 = "1ec81da04eae39eb4807b5883e8ba8ee8c23cca264fe3f05b412cce6741b02e4",
  )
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
  val ALL = listOf(E2B, E2B_CUSTOM, E4B)
  /** Default model downloaded on first launch. */
  val DEFAULT = E2B

  fun byKey(key: String?): DiveModel =
    ALL.firstOrNull { it.key.equals(key, ignoreCase = true) } ?: DEFAULT

  /** Match external .litertlm files copied to Downloads or chosen with the file picker. */
  fun detectFromName(name: String): DiveModel? {
    val lower = name.lowercase()
    if (lower.contains("gemmadive") || lower.contains("e2b-dive")) return E2B_CUSTOM
    return ALL.firstOrNull { lower.contains(it.key) }
  }
}
