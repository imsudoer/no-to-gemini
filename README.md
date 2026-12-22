# Gemini 4 Research Report

**English report:** [REPORT.en.md](./REPORT.en.md) · **Отчёт на русском:** [REPORT.ru.md](./REPORT.ru.md)

> One new base model, five derivatives, ten weeks — and a measurable gap between leaderboard scores and real-world work.

![Gemini 4 model family lineage](assets/lineage.svg)

## What this is

An independent, source-based investigation of Google's Gemini 4 model family: **Argon, Carbon, Hydrogen, Neon, and Helium**.

The report covers where the models came from, how their benchmark scores are produced, what independent evaluations and public user reports say about coding and agentic work, and which practical limits follow from that. It separates official Google disclosures, independent measurements, press reporting, vendor-internal claims, and anecdotal reports.

**Независимое исследование семейства Gemini 4** по публичным источникам: происхождение моделей, природа лидербордных оценок, реальные проблемы в кодинге и агентной работе, ограничения контекста и практические выводы. В отчёте разделены официальные заявления Google, независимые замеры, публикации СМИ, внутренние вендорские цифры и сообщения пользователей.

## Reports / Отчёты

| File | Language | Contents |
|---|---|---|
| [REPORT.en.md](./REPORT.en.md) | English | Full report: lineage, benchmark analysis, failure modes, counter-evidence, guidance, sources |
| [REPORT.ru.md](./REPORT.ru.md) | Русский | Полный отчёт: происхождение, разбор бенчмарков, режимы отказа, контраргументы, рекомендации, источники |
| [assets/lineage.svg](assets/lineage.svg) | Diagram | Model family tree and release timeline |
| [assets/evidence.svg](assets/evidence.svg) | Infographic | Four selected data points from the report |

## TL;DR

- **One base, many derivatives.** Argon is the only declared new base model (sparse MoE, native multimodal). Carbon is "based on Argon"; Hydrogen and Neon are "adapted from Carbon"; Helium is "adapted from Hydrogen". All share the March 2026 knowledge cutoff. "Adapted from" is never defined and no parameter counts are published.
- **Leaderboard wins are narrow.** Argon leads 13 of 19 rows in Google's launch table but loses 5, including FrontierSWE v2 and Terminal-bench 4.0. Headline numbers use maximum thinking, mixed harnesses, and selected benchmarks; on Artificial Analysis Argon scored 53, not first.
- **Thinking and output share one budget.** Thinking tokens count against `max_output_tokens` and are billed as output. Hard or ambiguous prompts can burn the entire allowance and return an empty or `incomplete` answer.
- **Coding behavior trends toward overwork.** Independent traces show Carbon taking ~7x the steps of GPT-6 Astra on bug-fix tasks, spending about half its steps on work the ticket never asked for, and re-reading 39% of lines vs 7%. In a 50+ task test Carbon passed 63/76 coding tests while three rivals passed 76/76.
- **1M context is not 1M of working memory.** The window is shared across input, thinking, and output; long decode is a continuation protocol; Google's docs warn multi-fact recall degrades. Antigravity CLI hard-clamps auto-compaction to 256,000 tokens on 1M models, producing lossy summaries and post-compaction amnesia.
- **Release churn hurts reproducibility.** Argon was withdrawn and its API ID redirected to Carbon; Hydrogen was replaced by Helium after about a month; naming dropped version numbers. Replaying saved Argon requests through the redirect produced working code in 4/6 cases versus 6/6 in October.

## Коротко

- **Одна база, много производных.** Argon — единственная заявленная новая база (sparse MoE, native multimodal). Carbon «based on Argon»; Hydrogen и Neon «adapted from Carbon»; Helium «adapted from Hydrogen». У всех cutoff март 2026. «Adapted from» нигде не определено, число параметров не публикуется.
- **Победы в лидербордах узкие.** Argon лидирует в 13 из 19 строк стартовой таблицы Google, но проигрывает в 5, включая FrontierSWE v2 и Terminal-bench 4.0. Заголовочные цифры — это максимальный thinking, смешанные harness и выбранные тесты; на Artificial Analysis Argon получил 53, а не первое место.
- **Thinking и ответ делят один бюджет.** Thinking-токены входят в `max_output_tokens` и оплачиваются как output. Сложный или неоднозначный запрос может израсходовать весь лимит и вернуть пустой или `incomplete`-ответ.
- **Кодинг смещается в переработку.** Независимые трейсы показывают, что Carbon делает ~7x шагов по сравнению с GPT-6 Astra на багфиксах, тратит около половины шагов на работу, которой не требовало задание, и перечитывает 39% строк против 7%. В тесте на 50+ задач Carbon прошёл 63/76 coding-тестов, тогда как три конкурента — 76/76.
- **1M контекста — не 1M рабочей памяти.** Окно общее для входа, thinking и ответа; long decode — это протокол продолжения; документация Google предупреждает о деградации при нескольких фактах. Antigravity CLI жёстко сжимает контекст на 256 000 токенах у 1M-моделей, что даёт потери деталей и «амнезию» после компакции.
- **Частые релизы бьют по воспроизводимости.** Argon вывели, а его API-ID перенаправили в Carbon; Hydrogen заменили на Helium примерно через месяц; из названий убрали номера версий. Повтор сохранённых запросов Argon через редирект дал рабочий код в 4/6 случаев против 6/6 в октябре.

## Evidence snapshot

![Selected evidence behind the report](assets/evidence.svg)

## What the report covers

1. **Origins and lineage** — dates, prices, stated dependencies, what Google discloses and omits, naming changes, internal SKUs and redirects.
2. **Benchmarks and leaderboard reality** — selected launch rows, max-effort and mixed-harness caveats, Bloomberg's "benchmaxxing" report and Google's rebuttal, evaluation-hygiene issues in Google's internal GRB benchmark.
3. **Real-world failure modes** — thinking-budget exhaustion and empty outputs, coding overwork and quality findings, reasoning loops, long-horizon drift, context compaction and memory, CoT summarizer artifacts, release churn and reported bugs.
4. **Counter-evidence** — Google's position, internal deployments, Carbon and Helium improvements, strengths on isolated tasks, and limits of anecdotal reports.
5. **Practical guidance** — pinning model versions, thinking/output budgeting, external state vs. auto-compaction, measuring cost per completed task, verifying code and agent actions, and designing your own evaluation.
6. **Open questions and sources** — unverified claims, evidence-type caveats, and 70+ links to primary docs, independent evaluations, press, GitHub issues, and forum reports.

## Method and evidence types

- **Primary:** Google model cards, Gemini API documentation, launch posts, safety reports, and API lifecycle notes.
- **Independent:** Artificial Analysis, VALS AI, SonarSource, Quantslant, Kernel.dev, Plotly, Real Python, Ars Technica, press summaries of Bloomberg reporting, and public analyses.
- **Anecdotal / platform-specific:** GitHub issues and Google AI Developers Forum threads. These are labelled as user reports in the text and are not treated as population estimates.
- **Not used:** internal Google data or unpublished proprietary measurements. Every non-obvious number is linked to a public source with its caveats.

## Tags / темы

`gemini` · `gemini-4` · `google-deepmind` · `llm` · `ai-evaluation` · `benchmarks` · `ai-research` · `coding-agents` · `context-window` · `model-cards`

## Independence and corrections

This repository is independent research and is not affiliated with or endorsed by Google. The repository name reflects the author's stance; the report itself aims to be evidence-based and includes Google's position and contradictory evidence.

Corrections and source updates are welcome via issues or pull requests. If Google publishes newer model cards, API behavior, or independent replication, please include the date and link.

**Last updated:** 2026-12-22
