export type Detection = { label: string; score: number; strong?: boolean };

/** Confirm sliding-window estimates without printing the same held sign twice. */
export class RollingConsensus {
  private previous: { label: string; at: number; strong: boolean } | null = null;
  private latest: { label: string; at: number } | null = null;
  private latestStrong: { label: string; at: number } | null = null;
  private committed: string | null = null;

  update(result: Detection | null, at: number): boolean {
    if (!result) { this.previous = null; return false; }
    const previous = this.previous;
    this.previous = { label: result.label, at, strong: result.strong !== false };
    this.latest = this.previous;
    if (this.previous.strong) this.latestStrong = { label: result.label, at };
    if (this.committed === result.label || previous?.label !== result.label || at - previous.at > 850
      || (!this.previous.strong && !previous.strong)) return false;
    return this.confirm(result.label);
  }

  confirm(label: string): boolean {
    if (this.committed === label) return false;
    this.committed = label;
    return true;
  }

  confirmSegment(label: string, onset: number): boolean {
    if (!this.latest || this.latest.at < onset || this.latest.label !== label) return false;
    if (this.latestStrong && this.latestStrong.at >= onset && this.latestStrong.label !== label) return false;
    return this.confirm(label);
  }

  release() {
    this.previous = null;
    this.latest = null;
    this.latestStrong = null;
    this.committed = null;
  }
}

export function englishDraft(words: string[], finished = false): string {
  const text = words.map(word => word.trim().toLowerCase()).filter(Boolean).join(" ");
  if (!text) return "";
  const capitalized = text[0].toUpperCase() + text.slice(1).replace(/\bi\b/g, "I");
  return finished && !/[.!?]$/.test(capitalized) ? `${capitalized}.` : capitalized;
}

/** Collapse confident repeats across overlapping CTC windows. Blank re-arms a label. */
export class CtcPrefix {
  private lastFrame = -Infinity;
  private previousClass = 0;
  private runLength = 0;
  private emitted = false;

  consume(classes: { index: number; score: number }[], firstTime: number, interval: number, labels: string[]): Detection[] {
    const result: Detection[] = [];
    classes.forEach(({ index, score }, step) => {
      const at = firstTime + step * interval;
      if (at <= this.lastFrame + interval / 2) return;
      this.lastFrame = at;
      if (score < 0.65) return;
      if (index !== this.previousClass) {
        this.previousClass = index;
        this.runLength = 0;
        this.emitted = false;
      }
      this.runLength++;
      if (index !== 0 && this.runLength >= 2 && !this.emitted) {
        result.push({ label: labels[index], score });
        this.emitted = true;
      }
    });
    return result;
  }

  release() {
    this.previousClass = 0;
    this.runLength = 0;
    this.emitted = false;
  }
}
