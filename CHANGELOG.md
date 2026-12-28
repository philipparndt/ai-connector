# Changelog

Notable changes. Release notes of each version are on GitHub (generated from the pull requests); this file says
what an application using the API needs to know.

## Unreleased

## v0.13.0

### Added

- **OpenRouter's chat models** as `openrouter/<model>`, on a worker with a key made for it
  (`~/.config/mlxlab/openrouter-key` or `MLXLAB_OPENROUTER_KEY`): the free ones unless `MLXLAB_OPENROUTER_MODELS` says
  otherwise. `GET /v1/models` lists them with `"location": "cloud"`; they take no private jobs and are never the
  default chat model, so an application gets one only when it names it.
- **Fish Audio S2 Pro** (`fish-s2-pro`, speech): speaks with a cloned voice of the library, 44.1 kHz, no presets and no
  word timings. Non-commercial (`nonCommercial: true`).
- `mlxlab voices import <voices.yaml>` adds a set of voices to the library; `mlxlab run` takes `--voice`, `--language`,
  `--instruct` and `--speed`.
- `MLXLAB_BUILTIN=none`: a worker without the built-in models. The Dockerfile's target `worker` is such a worker.

### Fixed

- The Linux workers a server hands out start on glibc systems (Debian, Raspberry Pi OS) whatever machine built them.

## v0.12.0

### Added

- **Private sessions** (docs/api.md "Private sessions"): a client opens one with `POST /v1/private-sessions` and
  names it on every private chat request of a conversation (`"private_session": "<id>"` or the header
  `X-AI-Connector-Private-Session`). Its rounds go to one worker, which keeps the conversation's prompt cache in
  memory only — the session's own, never on disk, never read by another session, client or plain chat — so that a
  round of a chat with tools reads only what is new instead of the whole conversation. The cache goes when the
  client ends the session (`DELETE /v1/private-sessions/{id}`), after its idle time (default 10 minutes,
  `MLXLAB_PRIVATE_SESSION_IDLE`), when the server or the worker restarts, and when the worker needs the room. A
  session belongs to the token that opened it (another's → 403); an unknown id runs in a new session the answer
  names; a session whose worker is gone runs on another without a cache, never fails. The answer keeps the
  private-job confirmation and adds `private_session` (`id`, `renewed`, `cache`: `warm`/`cold`) and
  `usage.prompt_tokens_details.cached_tokens`. `GET /api/capabilities` says `"privateSessions": true`.

### Changed

- A private job without a session no longer reads or writes the prompt cache plain chats share (before, it read it
  and then dropped it, so a plain chat after a private one started cold).

## v0.11.0

- Private jobs (`"private": true`): a chat whose content goes to its caller only and is never kept
  (docs/api.md "Private jobs").
