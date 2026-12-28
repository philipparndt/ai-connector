import assert from "node:assert/strict";
import { test } from "node:test";
import { pickHelper } from "./helperModel.ts";

const cloud = { id: "openrouter/z-ai/glm-5.3:free", kind: "chat" as const, backend: "openrouter", here: true };
const away = { id: "qwen-big", kind: "chat" as const, backend: "mlx-go", here: false };
const here = { id: "qwen", kind: "chat" as const, backend: "mlx-go", here: true };

test("pickHelper: the chosen one, else a downloaded one, else any", () => {
  assert.equal(pickHelper([away, here]), "qwen");
  assert.equal(pickHelper([away, here], "qwen-big"), "qwen-big");
  assert.equal(pickHelper([away, here], "gone"), "qwen");
  assert.equal(pickHelper([away]), "qwen-big");
});

test("pickHelper: OpenRouter's only when chosen", () => {
  assert.equal(pickHelper([cloud]), undefined);
  assert.equal(pickHelper([cloud, away]), "qwen-big");
  assert.equal(pickHelper([cloud, here], cloud.id), cloud.id);
});
