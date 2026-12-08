/** The programme's token estimator: characters divided by four, rounded up (same as Python). */
export function tokens(text: string): number {
  return Math.ceil(text.length / 4);
}
