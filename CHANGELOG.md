# Changelog

Notable changes. Release notes of each version are on GitHub (generated from the pull requests); this file says
what an application using the API needs to know.

## Unreleased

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
