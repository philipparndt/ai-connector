import type { Model } from "../api/types";

/**
 * The chat model for helpers: the chosen one while it is there, else a downloaded one, else any. OpenRouter's only when
 * chosen: what is written goes to a cloud.
 */
export function pickHelper(models: Pick<Model, "id" | "kind" | "backend" | "here">[], chosen?: string): string | undefined {
  const chats = models.filter((m) => m.kind === "chat");
  const own = chats.filter((m) => m.backend !== "openrouter");
  return (chats.find((m) => m.id === chosen) ?? own.find((m) => m.here) ?? own[0])?.id;
}
