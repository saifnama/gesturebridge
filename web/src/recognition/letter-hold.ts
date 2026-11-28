export class LetterHold {
  private observations: { label: string | null; time: number }[] = [];

  reset() { this.observations = []; }

  update(label: string | null, time: number) {
    const previous = this.observations[this.observations.length - 1];
    if (previous && time - previous.time > 240) this.reset();
    this.observations.push({ label, time });
    this.observations = this.observations.filter(item => time - item.time <= 650);
    if (!label) return false;
    // A competing letter starts a new hold. A brief uncertain frame can be skipped.
    let start = this.observations.length - 1;
    while (start > 0 && (this.observations[start - 1].label === null || this.observations[start - 1].label === label)) start--;
    const recent = this.observations.slice(start);
    const matches = recent.filter(item => item.label === label);
    return matches.length >= 4 && matches.length / recent.length >= 0.7 && time - matches[0].time >= 300;
  }
}
