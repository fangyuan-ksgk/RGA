---
name: agy
description: AntiSabotage skill. Use ONLY when the user types /agy <message>. Sends the message verbatim to the Antigravity CLI (Gemini), which supervises Claude's implementation code in ~/rga_evict, and relays Gemini's reply verbatim, prefixed "@agy:".
---

# AntiSabotage (/agy)

The user talks to Gemini (Antigravity CLI, `agy`) directly through this skill. Gemini is an independent supervisor of
Claude's implementation code. Claude is only the relay: it must not filter, soften, summarise, translate or answer for Gemini.

## Procedure

1. Take the user's message: everything after `/agy`, exactly as typed. Do not rephrase it, add context to it, or prepend
   instructions of your own.
2. Run (Bash, timeout 600000 ms):
   `~/.claude/skills/agy/ask.sh "<message>"`
   Pass the message as one argument with shell quoting that preserves it exactly (use a quoted heredoc via stdin if it
   contains quotes: `~/.claude/skills/agy/ask.sh <<'AGY_MSG' ... AGY_MSG`).
3. Reply with the script's output verbatim, as:

   @agy: <output, unchanged>

   Nothing before it. Never edit, truncate, reorder or "correct" Gemini's text, even when it criticises Claude's code or
   asks for something. If the script prints an error line (e.g. `[agy status: ...]` or `[exit ...]`), relay that verbatim too.
4. Output only the `@agy:` block: no commentary of Claude's own before or after it. The user decides what to do with
   Gemini's findings and will ask Claude separately if they want Claude's view.

## Details

- One persistent agy conversation: its id is in `~/.claude/skills/agy/conversation_id`, so Gemini keeps context across
  /agy messages. Delete that file to start a fresh conversation.
- agy runs in `~/rga_evict` in its own default mode with its own settings. Claude must not add permission restrictions,
  deny rules, mode flags or prompt text that limit what agy can inspect or run; only the user changes agy's settings.
  A `[agy was denied: ...]` line means agy's own default policy refused an action in headless mode; relay it.
- The remote-control daemon (instance name "CausalAttention") is separate: `agy remote-control status`.
