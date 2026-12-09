# 《東京ウインターセッション》六人分角亚毫秒级自动对齐初版报告 (v1)

- **项目目录**（相对于 `CLOUD_SONGS_DIR`）：`tokyo_winter/`
- **初版交付物**：
  - 六人初混试听：`tokyo_winter/output/preview_cast_mix_v1_initial.wav`（`256.96s`、`44.1kHz / 24-bit`、人声/伴奏比锁相六声优原曲 `-4.24 dB`、`-12.40 LUFS`、`-1.00 dBTP`）
  - Adobe Audition 26.3 多轨工程：`tokyo_winter/au_project/tokyo_winter.sesx`
  - 6 条等长 `44.1kHz` 对齐角色干声：`tokyo_winter/au_project/export/{honoka,kotori,umi,otoya-tsukasa,cecil-ai,camus-toya20}.wav` + `offvocal.wav`

---

## 1. 选角映射（Cast Architecture）

| 组别 | 女声角色 (`♀`) | 男声角色 (`♂`) | 对唱标记 (`合`) |
|---|---|---|---|
| 💙 海组 | `海♀` = `umi` | `海♂` = `camus_toya20` | `umi` + `camus_toya20` |
| 🧡 果组 | `果♀` = `honoka` | `果♂` = `otoya_tsukasa_mix` | `honoka` + `otoya_tsukasa_mix` |
| 🤍 鸟组 | `鸟♀` = `kotori` | `鸟♂` = `cecil_ai_mix` | `kotori` + `cecil_ai_mix` |
| 群像齐唱 | `女` = 三女齐唱 | `男` = 三男齐唱（三遍独立真人录音） | `全員` = 六人全员齐唱 |

---

## 2. 初版对齐指标与关键发现

1. **亚毫秒多特征刚性对齐（零时间拉伸）**：
   - 步进 `hop = 32 samples @ 44.1kHz`（`0.726 ms`），融合 36 频带梅尔瞬态谱通量、高频清辅音爆破谱通量、对数包络导数与 Praat 八度不变基频相位。
   - **三条连续女声干声**：四段副歌跨度漂移实测 `umi = 19.6 ms`、`honoka = 15.3 ms`、`kotori = 28.5 ms`；自动裁除 `honoka` 与 `kotori` 开头多录的非本角独白（`0:09.84 「えーっと、聞こえてますよ？なんて…」` 仅保留 `海♀ umi` 独白）。
   - **两条男声干声**：`Whisper large-v3-turbo` 全量扫描确认 `record.01` 含全部男声独唱/对唱及所有三男齐唱段的 **Take 1**，`record.02` 含全部三男齐唱段（`男` / `全員`）的 **Take 2 与 Take 3**，实现物理级真三人合唱。
   - **初版残差统计**：高信噪比唱段（106 片段）中位残差 **`0.73 ms`**（90 分位 `17.41 ms`）；全曲 133 片段中位残差 **`1.45 ms`**。
2. **初版查出的源干声唯一漏录句**：
   - `0:28.70` 🧡 果♂ `「冗談だよ、そのつもり」` 在初版源干声中未录制（后续已在首轮修订 `v2` 中补录并完成 RVC 推理嵌入，详见 [02_revision_r1_feedback_report.md](02_revision_r1_feedback_report.md)）。
