import { describe, expect, it } from "vitest";
import { tokens } from "./tokens";

describe("tokens", () => {
  it("rounds characters / 4 up", () => {
    expect(tokens("")).toBe(0);
    expect(tokens("abcd")).toBe(1);
    expect(tokens("abcde")).toBe(2);
  });
});
