const normalLight = 72;
const dimLight = 57;
const maximumGain = 3;
const meterIntervalMs = 240;

/** Return the exposure gain with hysteresis around the low-light threshold. */
export function exposureGain(luminance: number, currentGain: number): number {
  if (luminance >= (currentGain > 1 ? normalLight : dimLight)) return 1;
  return Math.min(maximumGain, Math.max(1.15, 108 / Math.max(luminance, 1)));
}

/** Preserve camera aspect ratio and limit pixel work on the processed frame. */
export function trackingSize(width: number, height: number): [number, number] {
  const scale = Math.min(1, 640 / Math.max(width, height));
  return [Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale))];
}

/** Meter a small central crop and reuse one full-frame canvas when gain is needed. */
export class CameraInput {
  private readonly meter = document.createElement("canvas");
  private readonly pixels = this.meter.getContext("2d", { willReadFrequently: true });
  private readonly frame = document.createElement("canvas");
  private readonly context = this.frame.getContext("2d", { alpha: false });
  private nextMeterAt = -Infinity;
  private gain = 1;
  private luma: number | null = null;
  private enabled = true;

  constructor() {
    this.meter.width = 32;
    this.meter.height = 24;
  }

  get lightingHint() {
    if (!this.enabled || this.gain === 1 || this.luma === null) return "";
    if (this.luma < 18) return "Very dark. Add light in front of your hands.";
    return "Low-light assist active";
  }

  setEnabled(enabled: boolean) {
    this.enabled = enabled;
    this.reset();
  }

  reset() {
    this.nextMeterAt = -Infinity;
    this.gain = 1;
    this.luma = null;
  }

  source(video: HTMLVideoElement, now: number): HTMLVideoElement | HTMLCanvasElement {
    const { videoWidth: width, videoHeight: height } = video;
    if (this.enabled && this.pixels && this.context && now >= this.nextMeterAt) {
      this.nextMeterAt = now + meterIntervalMs;
      const sample = this.pixels;
      sample.drawImage(video, width * 0.22, height * 0.1, width * 0.56, height * 0.72,
        0, 0, this.meter.width, this.meter.height);
      const rgb = sample.getImageData(0, 0, this.meter.width, this.meter.height).data;
      let total = 0;
      for (let i = 0; i < rgb.length; i += 4) total += rgb[i] * 0.2126 + rgb[i + 1] * 0.7152 + rgb[i + 2] * 0.0722;
      const measured = total / (rgb.length / 4);
      // Respond promptly as lights change while smoothing small exposure fluctuations.
      this.luma = this.luma === null || Math.abs(measured - this.luma) >= 22
        ? measured : 0.6 * measured + 0.4 * this.luma;
      const gain = exposureGain(this.luma, this.gain);
      this.gain = gain === 1 || this.gain === 1 ? gain : 0.6 * gain + 0.4 * this.gain;
    }

    const [targetWidth, targetHeight] = trackingSize(width, height);
    const context = this.context;
    if (!context || this.gain === 1 && targetWidth === width && targetHeight === height) return video;
    if (this.frame.width !== targetWidth || this.frame.height !== targetHeight) {
      this.frame.width = targetWidth;
      this.frame.height = targetHeight;
    }
    if ("filter" in context && this.gain > 1) {
      context.filter = `brightness(${this.gain})`;
      context.drawImage(video, 0, 0, targetWidth, targetHeight);
      context.filter = "none";
    } else {
      context.drawImage(video, 0, 0, targetWidth, targetHeight);
      if (this.gain > 1) {
        // Software fallback for browsers without Canvas 2D filters.
        context.globalCompositeOperation = "lighter";
        for (let gainLeft = this.gain - 1; gainLeft > 0; gainLeft--) {
          context.globalAlpha = Math.min(1, gainLeft);
          context.drawImage(video, 0, 0, targetWidth, targetHeight);
        }
        context.globalAlpha = 1;
        context.globalCompositeOperation = "source-over";
      }
    }
    return this.frame;
  }
}

/** Schedule one analysis per camera frame and limit main-thread occupancy. */
export class FrameBudget {
  private next = -Infinity;
  private cost = 0;

  ready(now: number): boolean {
    if (now + 2 < this.next) return false;
    const interval = Math.max(1000 / 24, Math.min(125, this.cost / 0.7));
    const next = this.next + interval;
    this.next = next > now ? next : now + interval;
    return true;
  }

  measure(duration: number) {
    this.cost = 0.2 * duration + 0.8 * this.cost;
  }

  reset() {
    this.next = -Infinity;
    this.cost = 0;
  }
}
